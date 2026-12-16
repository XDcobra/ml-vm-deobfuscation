"""Pack the attacker-visible events of one minivm build."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ml.data.loader import VISIBLE_FIELDS, read_trace

# Calibrated on the packed format: 4.48 MB of traces.txt cost 2.86M prompt tokens (1.57 bytes/token).
BYTES_PER_TOKEN = 1.55
DEFAULT_BUDGET_TOKENS = 3_400_000
TRACE_HEADER = """\
# Each `# run <k>` starts an independent execution (k is the input index).
# One event per line, in execution order. Fields are space-separated.
# S fid depth ip op raw sp [stack] [locals]
# C fid depth [args]
# R fid depth [result]
# S is a pre-execution step, C a call, and R a return.
# fid is the numeric function ID, depth the call depth (entry = 0).
# ip is the function-relative byte offset and op is the physical opcode in decimal.
# raw contains hex operand bytes, or - if empty. sp is the pre-step stack depth.
# Lists use compact JSON with no spaces. Stack values are bottom first, locals start with parameters.
"""
EVENT_TAGS = {"step": "S", "call": "C", "return": "R"}


@dataclass
class Run:
    index: int
    marker: bytes
    lines: list[bytes]
    size: int
    steps: int
    opcode_bytes: set[int]


def encode_event(event: dict) -> bytes:
    kind = event["type"]
    columns = [EVENT_TAGS[kind]]
    for field in VISIBLE_FIELDS[kind]:
        value = event[field]
        if field == "raw":
            columns.append(value or "-")
        else:
            columns.append(json.dumps(value, separators=(",", ":")))
    return (" ".join(columns) + "\n").encode("utf-8")


def read_run(path: Path, index: int) -> Run:
    marker = f"# run {index}\n".encode("ascii")
    events = read_trace(path)
    lines = [encode_event(event) for event in events]
    step_opcodes = [event["op"] for event in events if event["type"] == "step"]
    return Run(index, marker, lines, len(marker) + sum(map(len, lines)), len(step_opcodes), set(step_opcodes))


def estimated_tokens(size: int) -> int:
    return math.ceil(size / BYTES_PER_TOKEN)


def build_traces(dataset: Path, program: str, config: str, seed: int) -> list[tuple[int, Path]]:
    build = dataset / "data" / program / config / f"seed={seed}"
    traces = []
    for directory in build.glob("input=*"):
        match = re.fullmatch(r"input=(0|[1-9][0-9]*)", directory.name)
        if directory.is_dir() and match:
            trace = directory / "trace.jsonl"
            if not trace.is_file():
                trace = directory / "trace.jsonl.gz"
            traces.append((int(match[1]), trace))
    if not traces:
        raise ValueError(f"no input runs found in {build}")
    return traces


def pack_traces(dataset: Path, program: str, config: str, seed: int,
                budget_tokens: int, out: Path) -> dict:
    runs = [read_run(trace, index) for index, trace in build_traces(dataset, program, config, seed)]
    runs.sort(key=lambda run: (run.size, run.index))

    packed = bytearray(TRACE_HEADER.encode("utf-8"))
    if estimated_tokens(len(packed) + len(runs[0].marker)) > budget_tokens:
        raise ValueError("token budget is too small for the trace header and first run marker")

    stats = []
    opcode_bytes = set()
    for run in runs:
        fits = estimated_tokens(len(packed) + run.size) <= budget_tokens
        # A run that no longer fits whole contributes a prefix that fills the remaining budget;
        # packing stops after it. A later run is only started if at least its first event fits.
        if not fits and stats and (not run.lines or estimated_tokens(
                len(packed) + len(run.marker) + len(run.lines[0])) > budget_tokens):
            break
        packed.extend(run.marker)
        events = steps = 0
        for line in run.lines:
            if not fits and estimated_tokens(len(packed) + len(line)) > budget_tokens:
                break
            packed.extend(line)
            events += 1
            if line.startswith(b"S "):
                steps += 1
                opcode_bytes.add(int(line.split(maxsplit=5)[4]))
        stats.append({"input": run.index, "events_used": events, "events_total": len(run.lines),
                      "steps_used": steps, "steps_total": run.steps, "truncated": not fits})
        if not fits:
            break

    steps_used = sum(run["steps_used"] for run in stats)
    steps_selected = sum(run["steps_total"] for run in stats)
    steps_all = sum(run.steps for run in runs)
    metadata = {
        "program": program, "config": config, "seed": seed,
        "inputs_used": [run["input"] for run in stats], "runs_total": len(runs), "runs": stats,
        "steps_used": steps_used, "steps_total_selected": steps_selected, "steps_total_all": steps_all,
        "coverage_selected": steps_used / steps_selected if steps_selected else None,
        "coverage_all": steps_used / steps_all if steps_all else None,
        "truncated": any(run["truncated"] for run in stats),
        "bytes": len(packed), "estimated_tokens": estimated_tokens(len(packed)),
        "budget_tokens": budget_tokens, "bytes_per_token": BYTES_PER_TOKEN,
        "opcode_bytes": sorted(opcode_bytes),
        "opcode_bytes_all": sorted(set().union(*(run.opcode_bytes for run in runs))),
        "sha256": hashlib.sha256(packed).hexdigest(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces.txt").write_bytes(packed)
    (out / "pack.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--program", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--budget-tokens", type=int, default=DEFAULT_BUDGET_TOKENS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    pack = pack_traces(**vars(args))
    print(f"{args.program}/{args.config} packed {len(pack['inputs_used'])}/{pack['runs_total']} runs, "
          f"{pack['bytes']:,} bytes, ~{pack['estimated_tokens']:,} tokens")


if __name__ == "__main__":
    main()
