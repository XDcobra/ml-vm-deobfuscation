"""Full E6 (docs/11_e6_native_stack.md, "Full E6"): native L2/L3 recovery on all 16 pilot builds x
12 inputs x two binaries, streamed so that disk use stays bounded.

Per binary (``leak``, ``hard``) the layout and value decoding are learned ONCE (``calibrate``, on
the four ``full`` builds at input 0, from trace files that are deleted afterwards) and then
applied unchanged to every run. Per run the plugin writes into a pipe that the one-pass recovery
(``native_stack.analyse_stream``) reads, so no trace reaches the disk; QEMU and the analysis are
the only two busy processes. Runs of configs that exist in ``dataset_ladder`` also
write their recovered events into a dataset-shaped directory (``<work>/native_dataset/<binary>``:
``manifest.json``, ``splits/`` and every input's ``labels.json`` copied from the dataset, the
recovered events as ``trace.jsonl.gz``) for the model check of ``ml.analysis.native_e2e``.

Prerequisites: ``native_pilot/run_pilot.sh`` (builds, binaries) and
``BUILD_ONLY=1 native_pilot/e6_trace.sh`` (the ``hard`` binary); Docker image ``minivm-qemu-plugin``.

    PYTHONPATH=. python -m ml.analysis.native_stack_full
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.analysis.native_stack import analyse_stream, calibrate
from ml.utils.logging import write_json

PROGRAMS = ("bit_reverse8", "crc8_arith", "fib_rec", "mulmod_peasant")
CONFIGS = ("plain", "permute", "full", "full_extended")
BINARIES = {"leak": "bin/nativerun_stripped", "hard": "e6/bin/hard"}   # relative to the pilot out
CONTAINER = "minivm-e6-full"
METRICS = ("depth_acc", "stack_exact_acc", "top_acc", "slot_acc", "locals_exact_acc",
           "call_depth_acc", "visible_step_match")


class Tracer:
    """One long-lived container (1 CPU) that runs qemu-aarch64 with the vmtrace plugin."""

    def __init__(self, out: Path):
        self.out = out
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", CONTAINER, "--cpus", "1", "-e",
                        "GOMAXPROCS=1", "-v", f"{out}:/work", "minivm-qemu-plugin", "sleep",
                        "infinity"], check=True, capture_output=True)

    def trace(self, binary: str, rel: str, inp: int, dest: Path) -> Path:
        inside = "/work/" + str(dest.relative_to(self.out))
        subprocess.run(["docker", "exec", CONTAINER, "qemu-aarch64", "-plugin",
                        f"/opt/qemu/libvmtrace.so,out={inside},stores=1,wide=1",
                        f"/work/{BINARIES[binary]}", "-build", f"/work/builds/{rel}", "-input",
                        str(inp)], check=True, capture_output=True)
        return dest

    def stream(self, binary: str, rel: str, inp: int) -> subprocess.Popen:
        """Run the trace with the plugin writing into the pipe of ``docker exec`` (fd 3; the
        program's own output goes to /dev/null): no trace file is written."""
        cmd = (f"qemu-aarch64 -plugin /opt/qemu/libvmtrace.so,out=/proc/self/fd/3,stores=1,wide=1 "
               f"/work/{BINARIES[binary]} -build /work/builds/{rel} -input {inp} 3>&1 1>/dev/null")
        return subprocess.Popen(["docker", "exec", CONTAINER, "sh", "-c", cmd],
                                stdout=subprocess.PIPE, bufsize=1 << 22)

    def close(self):
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def est_gb(binary: str, steps: int) -> float:
    """Upper estimate of a trace's size: records per step as measured in the feasibility study
    (<= 1,113 leak, <= 473 hard; 27 bytes each) plus start-up."""
    return 27 * ((1200 if binary == "leak" else 520) * steps + 700_000) / 1e9


def vm_traces(out: Path, work: Path, runs: list[tuple]) -> None:
    """VM-level ground truth of every run (host build of the same runtime, as in the pilot)."""
    host = out / "bin" / "nativerun_host"
    for prog, cfg, inp in runs:
        rel = f"{prog}/{cfg}/seed=0"
        dest = work / "vm" / rel / f"vm_input={inp}.jsonl"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(host), "-build", str(out / "builds" / rel), "-input", str(inp),
                        "-vmtrace", str(dest)], check=True, capture_output=True)


def aggregate(rows: list[dict]) -> dict:
    """Step-weighted means and minima per (binary, config), and errors per semantic operation."""
    out: dict = {"per_config": {}, "per_op": {}}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["binary"], r["config"])].append(r)
        groups[(r["binary"], "all")].append(r)
    for (b, c), rs in sorted(groups.items()):
        w = np.array([r["vm_steps"] for r in rs], dtype=float)
        agg = {"runs": len(rs), "vm_steps": int(w.sum()),
               "segmentation_exact": sum(bool(r.get("segmentation_exact")) for r in rs),
               "callret_events_match": sum(bool(r.get("callret_events_match")) for r in rs),
               "calls": sum(r.get("calls_recovered", 0) for r in rs),
               "vm_calls": sum(r.get("vm_calls") or 0 for r in rs),
               "fallback_cells": sum(r.get("fallback_cells", 0) for r in rs),
               "records": sum(r["native_records"] for r in rs)}
        for m in METRICS:
            v = [(r.get(m), r["vm_steps"]) for r in rs if r.get(m) is not None]
            agg[m] = {"weighted_mean": float(sum(a * n for a, n in v) / max(sum(n for _, n in v), 1)),
                      "min": float(min(a for a, _ in v)) if v else None}
        out["per_config"][f"{b}/{c}"] = agg
    for b in sorted({r["binary"] for r in rows}):
        ops: dict = defaultdict(lambda: defaultdict(int))
        for r in rows:
            if r["binary"] == b:
                for o, v in r.get("by_op", {}).items():
                    for k, n in v.items():
                        ops[o][k] += n
        out["per_op"][b] = {o: dict(v) for o, v in sorted(ops.items())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", default="native_pilot/out", help="pilot output (builds, binaries)")
    ap.add_argument("--work", default="native_pilot/out/e6/full")
    ap.add_argument("--ladder", default="dataset_ladder")
    ap.add_argument("--binaries", default="leak,hard")
    ap.add_argument("--inputs", default=",".join(map(str, range(12))))
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    ap.add_argument("--out", default="ml/results/analysis/native_stack_e6_full.json")
    args = ap.parse_args()
    out, work, ladder = Path(args.pilot).resolve(), Path(args.work).resolve(), Path(args.ladder)
    inputs = [int(i) for i in args.inputs.split(",")]
    runs = [(p, c, i) for p in PROGRAMS for c in CONFIGS for i in inputs]
    ladder_cfgs = {d.name for d in (ladder / "data" / PROGRAMS[0]).iterdir() if d.is_dir()}
    vm_traces(out, work, runs)
    steps = {}
    for p, c, i in runs:
        with open(work / "vm" / f"{p}/{c}/seed=0" / f"vm_input={i}.jsonl", encoding="utf-8") as fh:
            steps[(p, c, i)] = sum('"type":"step"' in line for line in fh)
    tmp = work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for stale in tmp.glob("*.bin"):                  # left over from an interrupted run
        stale.unlink()
    partial = work / "rows.jsonl"                    # resumable: finished runs are skipped
    done = {}
    if partial.exists():
        for line in open(partial, encoding="utf-8"):
            r = json.loads(line)
            done[(r["binary"], r["program"], r["config"], r["input"])] = r
    layouts_path = work / "layouts.json"
    layouts = json.loads(layouts_path.read_text()) if layouts_path.exists() else {}
    tracer = Tracer(out)
    try:
        binaries = args.binaries.split(",")
        for b in binaries:                           # calibration: once per binary
            if b in layouts:
                continue
            cal = [tracer.trace(b, f"{p}/full/seed=0", 0, tmp / f"cal_{b}_{p}.bin") for p in PROGRAMS]
            layouts[b] = calibrate(cal)
            for c in cal:
                c.unlink()
            layouts_path.write_text(json.dumps(layouts, indent=1))
            print(f"[calibrate] {b}: " + json.dumps({k: v for k, v in layouts[b].items()
                                                    if k != "calibration_runs"}), flush=True)
        # hard before leak, small before large; the run is resumable
        todo = sorted(((b, p, c, i) for b in binaries for p, c, i in runs
                       if (b, p, c, i) not in done),
                      key=lambda j: (j[0] != "hard", est_gb(j[0], steps[j[1:]])))
        with open(partial, "a", encoding="utf-8") as fh:
            for n, job in enumerate(todo):
                b, p, c, i = job
                while free_gb(work) < args.min_free_gb:  # only events are written; shared disk
                    time.sleep(30)
                rel = f"{p}/{c}/seed=0"
                labels = json.loads((out / "builds" / rel / "labels.json").read_text())
                entry = json.loads((out / "builds" / rel / "build.json").read_text())["inputs"][i]
                ev_out = None
                if c in ladder_cfgs:
                    d = work / "native_dataset" / b / "data" / rel / f"input={i}"
                    d.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ladder / "data" / rel / f"input={i}" / "labels.json",
                                    d / "labels.json")
                    ev_out = d / "trace.jsonl.gz"
                proc = tracer.stream(b, rel, i)
                res = analyse_stream(proc.stdout, layouts[b], labels,
                                     work / "vm" / rel / f"vm_input={i}.jsonl", ev_out, entry)
                if proc.wait() != 0:
                    raise SystemExit(f"qemu failed on {b} {rel} input={i}")
                row = {"binary": b, "program": p, "config": c, "input": i,
                       "trace_bytes": 27 * res["native_records"], **res}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                done[(b, p, c, i)] = row
                print(f"[{n + 1}/{len(todo)}] {b} {rel} input={i}: steps={row['vm_steps']} "
                      + " ".join(f"{m}={row.get(m)}" for m in ("depth_acc", "stack_exact_acc",
                                                              "locals_exact_acc", "visible_step_match",
                                                              "callret_events_match")), flush=True)
    finally:
        tracer.close()
    for b in args.binaries.split(","):               # dataset skeleton of the native datasets
        root = work / "native_dataset" / b
        if root.exists():
            shutil.copyfile(ladder / "manifest.json", root / "manifest.json")
            shutil.copytree(ladder / "splits", root / "splits", dirs_exist_ok=True)
    rows = sorted(done.values(), key=lambda r: (r["binary"], r["program"], r["config"], r["input"]))
    write_json(Path(args.out), {"layouts": layouts, **aggregate(rows), "runs": rows})


if __name__ == "__main__":
    main()
