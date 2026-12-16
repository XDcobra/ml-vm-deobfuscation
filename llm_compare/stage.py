"""Run the external E12 runner with neutral input paths and record provenance."""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CORPUS_FILE = Path(__file__).resolve().parents[1] / "minivm" / "corpus" / "corpus.go"
DEFAULT_STAGE = Path(tempfile.gettempdir()) / "e12-stage"
INPUTS = ("traces.txt", "prompt.md")


def corpus_names() -> set[str]:
    source = CORPUS_FILE.read_text(encoding="utf-8")
    names = set(re.findall(r'^\s*\{"([a-z0-9_]+)",\s*"[A-Za-z0-9_]+",\s*PkgPath,', source, re.M))
    if len(names) != 24:
        raise ValueError(f"expected 24 programs in {CORPUS_FILE}, found {len(names)}")
    return names


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def staging_directory(root: Path, trace_hash: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", trace_hash):
        raise ValueError("invalid trace SHA-256 in pack.json")
    return (root / f"b{trace_hash[:12]}").resolve()


def stage_inputs(pack_dir: Path, root: Path, pack: dict) -> Path:
    directory = staging_directory(root, pack["sha256"])
    traces = (pack_dir / "traces.txt").read_bytes()
    prompt = (pack_dir / "prompt.md").read_bytes()
    if hashlib.sha256(traces).hexdigest() != pack["sha256"]:
        raise ValueError("traces.txt does not match pack.json")
    forbidden = corpus_names() | {pack["program"].lower(), pack["config"].lower(), "fib"}
    visible = f"{directory}\n{prompt.decode('utf-8')}".lower()
    if any(name in visible for name in forbidden):
        raise ValueError("staging path or prompt contains a corpus or configuration identifier")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "traces.txt").write_bytes(traces)
    (directory / "prompt.md").write_bytes(prompt)
    return directory


def write_metadata(path: Path, metadata: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def portable(text: str, stage_root: Path, savant: Path) -> str:
    """Replace machine-local absolute paths in stored provenance and logs."""
    text = text.replace(str(savant.resolve()), savant.name)
    return text.replace(str(stage_root.resolve()), "$E12_STAGE")


def run_savant(pack_dir: Path, stage_root: Path, savant: Path) -> int:
    pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    directory = staging_directory(stage_root, pack["sha256"])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage_inputs(pack_dir, stage_root, pack)
        answer = directory / "answer.md"
        answer.unlink(missing_ok=True)
        args = [str(savant.resolve()), "--prompt", str(directory / "prompt.md"),
                "--context", str(directory / "traces.txt"), "--out", str(answer),
                "--effort", "high", "--max-tokens", "128000", "--max-input-tokens", "3500000"]
        meta_path = pack_dir / "answer.meta.json"
        provenance = {"sha256": {name: sha256_file(directory / name) for name in INPUTS},
                      "savant_args": [portable(arg, stage_root, savant) for arg in args], "started_at": datetime.now(timezone.utc).isoformat(),
                      "finished_at": None, "exit_code": None}
        write_metadata(meta_path, provenance)
        status = 1
        with (pack_dir / "savant.log").open("w", encoding="utf-8") as log:
            try:
                invocation = subprocess.run([sys.executable, *args], stdout=log, stderr=subprocess.STDOUT)
                provenance["exit_code"] = invocation.returncode
                if invocation.returncode == 0:
                    if not answer.is_file():
                        raise ValueError("Savant exited successfully but did not write answer.md")
                    local_answer = pack_dir / "answer.tmp"
                    shutil.copyfile(answer, local_answer)
                    local_answer.replace(pack_dir / "answer.md")
                    status = 0
            except (OSError, ValueError) as exc:
                provenance["error"] = str(exc)
                print(exc, file=log)
            finally:
                provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
                write_metadata(meta_path, provenance)
        log_path = pack_dir / "savant.log"
        log_path.write_text(portable(log_path.read_text(encoding="utf-8"), stage_root, savant),
                            encoding="utf-8")
        return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", dest="pack_dir", required=True, type=Path)
    parser.add_argument("--stage-root", default=DEFAULT_STAGE, type=Path)
    parser.add_argument("--savant", required=True, type=Path)
    raise SystemExit(run_savant(**vars(parser.parse_args())))
