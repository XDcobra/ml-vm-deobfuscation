"""Score an E12 answer against a single build's labels."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from ml.data.loader import read_trace
from ml.eval.metrics import classification_metrics

from llm_compare.make_prompt import parse_isa
from llm_compare.pack_traces import build_traces
from llm_compare.stage import sha256_file

CONFIDENCE_LEVELS = ("high", "medium", "low")
UNKNOWN = "UNKNOWN"
DECIMAL = re.compile(r"[0-9]+")
HEX = re.compile(r"0x[0-9a-f]+", re.I)
JSON_STRING_OR_TRAILING_COMMA = re.compile(r'("(?:[^"\\]|\\.)*")|,(?=\s*[}\]])', re.S)


def parse_answer(text: str) -> dict:
    openings = list(re.finditer(r"^ {0,3}```json(?:[ \t][^\r\n]*)?\r?$", text, re.I | re.M))
    if not openings:
        raise ValueError("no fenced json block found")
    tail = text[openings[-1].end():]
    closing = re.search(r"^ {0,3}```[ \t]*\r?$", tail, re.M)
    if closing is None:
        raise ValueError("the last fenced json block is unclosed")
    payload = JSON_STRING_OR_TRAILING_COMMA.sub(lambda token: token[1] or "", tail[:closing.start()])
    answer = json.loads(payload)
    if not isinstance(answer, dict) or not isinstance(answer.get("opcodes"), dict):
        raise ValueError("expected a JSON object with an opcodes object")
    opcodes = {}
    for key, item in answer["opcodes"].items():
        if DECIMAL.fullmatch(key):
            byte = int(key)
        elif HEX.fullmatch(key):
            byte = int(key, 16)
        else:
            raise ValueError(f"invalid opcode byte {key!r}")
        if byte > 255 or byte in opcodes:
            raise ValueError(f"out-of-range or duplicate opcode byte {key!r}")
        opcodes[byte] = item
    answer["opcodes"] = opcodes
    return answer


def parse_inserted_sites(groups: object) -> set[tuple[int, int]]:
    if not isinstance(groups, dict):
        raise ValueError("expected inserted_ips to be an object")
    sites = set()
    for fid, ips in groups.items():
        if not DECIMAL.fullmatch(fid) or not isinstance(ips, list):
            raise ValueError(f"invalid inserted_ips entry for function {fid!r}")
        for ip in ips:
            if isinstance(ip, str) and DECIMAL.fullmatch(ip):
                ip = int(ip)
            if type(ip) is not int or ip < 0:
                raise ValueError(f"invalid offset {ip!r} in inserted_ips for function {fid!r}")
            sites.add((int(fid), ip))
    return sites


def label_path(dataset: Path, pack: dict) -> Path:
    build = dataset / "data" / pack["program"] / pack["config"] / f"seed={pack['seed']}"
    for index in pack["inputs_used"]:
        sidecar = build / f"input={index}" / "labels.json"
        if sidecar.is_file():
            return sidecar
    return build / "labels.json"


def site_metrics(true_positive: int, predicted: int, actual: int) -> dict:
    return {"precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / actual if actual else 0.0,
            "f1": 2 * true_positive / (predicted + actual) if predicted + actual else 0.0}


def inserted_metrics(trace: Path, labels: dict, reported: set[tuple[int, int]]) -> dict:
    """Score the same unique executed sites against the dummy and non-original targets."""
    executed = set()
    with trace.open("rb") as fh:
        for line in fh:
            if line.startswith(b"S "):
                _, fid, _, ip, _ = line.split(maxsplit=4)
                executed.add((int(fid), int(ip)))

    instructions = {}
    for function in labels["functions"]:
        fid = function["func_id"]
        for instruction in function["instructions"]:
            if "origin" in instruction and type(instruction.get("is_dummy")) is bool:
                instructions[fid, instruction["byte_offset"]] = instruction
    missing = executed - instructions.keys()
    if missing:
        raise ValueError(f"missing origin or is_dummy label for executed (fid, ip) {min(missing)}")

    predicted = reported & executed
    origins = Counter(instructions[site]["origin"] for site in predicted)
    metrics = {"executed": len(executed), "predicted": len(predicted),
               "ignored_unexecuted": len(reported - executed), "predicted_by_origin": dict(sorted(origins.items()))}
    targets = {"dummy": {site for site in executed if instructions[site]["is_dummy"]},
               "non_orig": {site for site in executed if instructions[site]["origin"] != "orig"}}
    for target, truth in targets.items():
        true_positive = len(predicted & truth)
        metrics[target] = {**site_metrics(true_positive, len(predicted), len(truth)),
                           "prevalence": len(truth) / len(executed) if executed else 0.0,
                           "actual": len(truth), "true_positive": true_positive,
                           "all_sites_baseline": site_metrics(len(truth), len(executed), len(truth))}
    return metrics


def executed_opcodes(dataset: Path, pack: dict) -> set[int]:
    if "opcode_bytes_all" in pack:
        return set(pack["opcode_bytes_all"])
    # Packs produced before opcode coverage was added have no full-build count.
    paths = build_traces(dataset, pack["program"], pack["config"], pack["seed"])
    return {event["op"] for _, path in paths for event in read_trace(path) if event["type"] == "step"}


def score_answer(pack_dir: Path, answer_path: Path, dataset: Path) -> dict:
    pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    score = {key: pack[key] for key in ("program", "config", "seed")}
    score["trace_sha256"] = pack["sha256"]
    traces = pack_dir / "traces.txt"
    prompt = pack_dir / "prompt.md"
    try:
        if sha256_file(traces) != pack["sha256"]:
            return {**score, "stale_answer": "traces.txt does not match pack.json"}
        score["prompt_sha256"] = sha256_file(prompt) if prompt.is_file() else None
        metadata = answer_path.with_suffix(".meta.json")
        if metadata.is_file():
            provenance = json.loads(metadata.read_text(encoding="utf-8"))
            hashes = {"traces.txt": score["trace_sha256"], "prompt.md": score["prompt_sha256"]}
            if not isinstance(provenance, dict) or provenance.get("sha256") != hashes or None in hashes.values():
                return {**score, "stale_answer": "traces.txt or prompt.md differs from answer metadata"}
            if provenance.get("exit_code") != 0 or provenance.get("error"):
                return {**score, "parse_error": "Savant did not complete successfully for this answer"}
        answer = parse_answer(answer_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {**score, "parse_error": str(exc)}

    labels = json.loads(label_path(dataset, pack).read_text(encoding="utf-8"))
    permutation = labels["opcode_permutation"]
    opcodes = {name for name, *_ in parse_isa()}
    rows = []
    wrong = []
    invalid_entries = invalid_ops = invalid_confidence = 0
    confidence = {level: {"correct": 0, "total": 0} for level in CONFIDENCE_LEVELS}
    packed_bytes = set(pack["opcode_bytes"])
    for byte in sorted(packed_bytes):
        true_op = permutation.get(str(byte))
        if true_op not in opcodes:
            raise ValueError(f"missing semantic ground truth for packed opcode byte {byte}")
        predicted_op, level = UNKNOWN, None
        if byte in answer["opcodes"]:
            item = answer["opcodes"][byte]
            if isinstance(item, dict):
                op = item.get("op")
                predicted_op = op.upper() if isinstance(op, str) else "INVALID_OP"
                invalid_ops += int(predicted_op != UNKNOWN and predicted_op not in opcodes)
                reported_confidence = item.get("confidence")
                level = reported_confidence.lower() if isinstance(reported_confidence, str) else None
                if level not in CONFIDENCE_LEVELS:
                    level = "low"
                    invalid_confidence += 1
            else:
                invalid_entries += 1
        correct = predicted_op == true_op
        row = {"byte": byte, "true_op": true_op, "predicted_op": predicted_op, "confidence": level}
        rows.append(row)
        if level is not None:
            confidence[level]["total"] += 1
            confidence[level]["correct"] += int(correct)
        if not correct:
            wrong.append(row)
    for counts in confidence.values():
        counts["accuracy"] = counts["correct"] / counts["total"] if counts["total"] else None

    predictions = [row["predicted_op"] for row in rows]
    metrics = classification_metrics([row["true_op"] for row in rows], predictions)
    all_bytes = executed_opcodes(dataset, pack)
    if not packed_bytes <= all_bytes:
        raise ValueError("packed opcode bytes are missing from the full build's executed-byte set")
    score.update(accuracy=metrics["accuracy"] if rows else None,
                 macro_f1=metrics["macro_f1"] if rows else None, total=len(rows),
                 correct=len(rows) - len(wrong), unknown=predictions.count(UNKNOWN),
                 wrong_bytes=wrong, opcode_rows=rows, confidence=confidence,
                 invalid_entries=invalid_entries, invalid_ops=invalid_ops, invalid_confidence=invalid_confidence,
                 opcode_coverage={"packed": len(packed_bytes), "full": len(all_bytes),
                                  "missing_bytes": sorted(all_bytes - packed_bytes)})
    if "inserted_ips" in answer:
        try:
            sites = parse_inserted_sites(answer["inserted_ips"])
        except ValueError as exc:
            score["inserted_ips_error"] = str(exc)
        else:
            score["inserted_ips"] = inserted_metrics(traces, labels, sites)
    return score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--answer", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    score = score_answer(args.pack, args.answer, args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    build = f"{score['program']}/{score['config']}"
    if "parse_error" in score:
        print(f"{build} parse error ({score['parse_error']})")
        return 1
    if "stale_answer" in score:
        print(f"{build} stale answer ({score['stale_answer']})")
        return 1
    accuracy = f"{score['accuracy']:.3f}" if score["accuracy"] is not None else "n/a"
    macro_f1 = f"{score['macro_f1']:.3f}" if score["macro_f1"] is not None else "n/a"
    print(f"{build} accuracy {accuracy}, macro-F1 {macro_f1}, "
          f"{score['correct']}/{score['total']} correct, {score['unknown']} unknown")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
