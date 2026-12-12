"""Native-trace pilot (ADR-033): how much of the VM-level view does an analyst recover from a
native execution trace of the stripped binary, without symbols?

Input (``native_pilot/run_pilot.sh``): per build and input a QEMU plugin trace of executed
translation blocks and of all loads of 1, 2 or 4 bytes (``native_input=<i>.bin``), and the VM-level
JSONL trace of the same run as ground truth (``vm_input=<i>.jsonl``). The analyst side uses only
the native trace; the VM trace and the labels are used for scoring.

Analyst procedure (no symbols, no knowledge of the VM):

S1  *Fetch discovery and step segmentation.* A bytecode interpreter reads an opcode byte and
    immediately uses it as an index into a table. Among consecutive one-byte loads (A, B) the pair
    of load sites for which ``addr(B) - value(A)`` is constant and that occurs most often is taken
    as (opcode fetch, decode lookup). Every execution of A starts a VM step.
S2  *Handler identification.* The translation blocks of a step, minus those executed in nearly
    every step (fetch and dispatch), form the step's handler signature; equal signatures form one
    handler class. Scored against the semantic operation (homogeneity, ARI) and against the opcode
    byte.
S3  *VM state.* L0: the opcode byte is the value of A, the instruction address is ``addr(A)``.
    L1: the bytecode image is assembled from every recorded load inside the code region, the
    operand length of an opcode byte is its most frequent fall-through address delta, and the
    operand bytes are read from the image.

    PYTHONPATH=. python -m ml.analysis.native_pilot --root native_pilot/out
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

from ml.utils.logging import write_json

DT = np.dtype([("tag", "u1"), ("vcpu", "u1"), ("size", "u1"), ("pc", "<u8"), ("addr", "<u8"),
               ("val", "<u8")])
TAG_B, TAG_L = ord("B"), ord("L")
COMMON = 0.9          # a block executed in at least this share of steps is fetch/dispatch code


def read_native(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=DT)


def read_vm(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [e for e in map(json.loads, fh) if e["type"] == "step"]


# ----------------------------------------------------------------------------------------- S1

def find_fetch(rec: np.ndarray, window: int = 3) -> tuple[int, int, int, int] | None:
    """(fetch site, decode site, decode base, executions) from one-byte loads, or None.

    A pair of load sites (A, B), B among the next ``window`` one-byte loads after A, qualifies if
    ``addr(B) - value(A)`` is the same for (nearly) every co-occurrence -- the loaded byte indexes a
    table -- and if A reads like an instruction stream: it touches many distinct addresses and
    mostly advances by a few bytes. The most frequent qualifying pair wins."""
    loads = rec[(rec["tag"] == TAG_L) & (rec["size"] == 1)]
    pc, addr, val = (loads[f].astype(np.int64) for f in ("pc", "addr", "val"))
    best = None
    for k in range(1, window + 1):
        if len(loads) <= k:
            break
        off = addr[k:] - val[:-k]
        pairs = Counter(zip(pc[:-k].tolist(), pc[k:].tolist(), off.tolist()))
        site_pairs = Counter(zip(pc[:-k].tolist(), pc[k:].tolist()))
        for (pa, pb, o), n in pairs.items():
            if n < 0.99 * site_pairs[(pa, pb)] or (best is not None and n <= best[3]):
                continue
            a_addr = addr[pc == pa]
            d = np.diff(a_addr)
            if len(np.unique(a_addr)) >= 16 and np.mean((d > 0) & (d <= 8)) >= 0.5:
                best = (pa, pb, o, n)
    return best


def segment(rec: np.ndarray, fetch_pc: int) -> np.ndarray:
    """Record indices at which a VM step starts (executions of the fetch load)."""
    return np.nonzero((rec["tag"] == TAG_L) & (rec["pc"] == fetch_pc))[0]


# ----------------------------------------------------------------------------------------- S2

def handler_classes(runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                    core_share: float = 0.95) -> dict[int, int]:
    """Handler class per opcode byte. The *core* of a byte is the set of blocks executed in at
    least ``core_share`` of its steps; blocks in the core of more than half of the bytes are
    shared machinery (fetch, tracer call, stack helpers) and are dropped. Bytes with the same
    remaining core execute the same handler. ``runs`` holds (records, step starts, opcode bytes)
    of several runs of one build; the analyst pools them."""
    count: dict[int, Counter] = defaultdict(Counter)
    n_steps: Counter = Counter()
    for rec, starts, ops in runs:
        bounds = np.append(starts, len(rec))
        is_b = rec["tag"] == TAG_B
        for (s, e), o in zip(zip(bounds[:-1], bounds[1:]), ops.tolist()):
            count[o].update(set(rec["pc"][s:e][is_b[s:e]].tolist()))
            n_steps[o] += 1
    core = {o: {pc for pc, n in c.items() if n >= core_share * n_steps[o]} for o, c in count.items()}
    shared = Counter(pc for c in core.values() for pc in c)
    core = {o: frozenset(pc for pc in c if shared[pc] <= len(core) / 2) for o, c in core.items()}
    ids = {c: i for i, c in enumerate(dict.fromkeys(core[o] for o in sorted(core)))}
    return {o: ids[core[o]] for o in core}


# ----------------------------------------------------------------------------------------- S3

def bytecode_image(rec: np.ndarray, lo: int, hi: int) -> dict[int, int]:
    """Bytes of [lo, hi) as observed in recorded loads (little-endian memory)."""
    img: dict[int, int] = {}
    m = (rec["tag"] == TAG_L) & (rec["addr"] >= lo) & (rec["addr"] < hi)
    for addr, size, val in zip(rec["addr"][m].tolist(), rec["size"][m].tolist(), rec["val"][m].tolist()):
        for k in range(size):
            img[addr + k] = (val >> (8 * k)) & 0xFF
    return img


def operand_lengths(rec: np.ndarray, starts: np.ndarray, addrs: np.ndarray, ops: np.ndarray,
                    max_len: int = 8) -> dict[int, int]:
    """Instruction length per opcode byte: the interpreter reads the operand bytes behind the
    opcode, so the furthest byte loaded from ``[a + 1, a + max_len)`` within the step gives the
    length; the most frequent value over the byte's steps is taken."""
    bounds = np.append(starts, len(rec))
    is_l = rec["tag"] == TAG_L
    lens: dict[int, Counter] = defaultdict(Counter)
    for (s, e), a, o in zip(zip(bounds[:-1], bounds[1:]), addrs.tolist(), ops.tolist()):
        m = is_l[s:e]
        ad = rec["addr"][s:e][m].astype(np.int64)
        top = ad + rec["size"][s:e][m].astype(np.int64) - 1
        inside = (ad > a) & (ad < a + max_len)
        lens[o][int(top[inside].max()) - a + 1 if inside.any() else 1] += 1
    return {o: c.most_common(1)[0][0] for o, c in lens.items()}


# ----------------------------------------------------------------------------------------- run

def analyse_build(native_paths: list[Path], labels: dict) -> tuple[dict, list[dict]]:
    """Build-level and per-run scores for all traced runs of one build.

    The fetch site is a property of the binary, so the analyst determines it on the run where it
    is most evident (the most executions) and applies it to every run; handler cores are pooled
    over the runs (attacker assumption A3: the analyst chooses and repeats inputs)."""
    recs = [read_native(p) for p in native_paths]
    vms = [read_vm(p.parent / p.name.replace("native_", "vm_").replace(".bin", ".jsonl")) for p in native_paths]
    found = [f for f in map(find_fetch, recs) if f is not None]
    build = {"runs": len(recs), "fetch_found": bool(found)}
    rows = [{"input": int(p.stem.split("=")[1]), "vm_steps": len(v), "native_records": int(len(r)),
             "native_blocks_per_step": float((r["tag"] == TAG_B).sum() / max(len(v), 1))}
            for p, r, v in zip(native_paths, recs, vms)]
    if not found:
        return build, rows
    fetch_pc, decode_pc, decode_base, _ = max(found, key=lambda f: f[3])
    offset = {f["func_id"]: f["offset"] for f in labels["functions"]}
    sem = {int(k): v for k, v in labels["opcode_permutation"].items()}
    pooled, t_sem_all, t_op_all = [], [], []
    for rec, steps, row in zip(recs, vms, rows):
        starts = segment(rec, fetch_pc)
        row.update(steps_recovered=int(len(starts)), segmentation_exact=bool(len(starts) == len(steps)))
        if len(starts) != len(steps):
            continue
        addrs, ops = rec["addr"][starts], rec["val"][starts].astype(np.int64)
        # native cost of one VM step: blocks from the first fetch on (program start-up excluded)
        row["vm_blocks_per_step"] = float((rec["tag"][starts[0]:] == TAG_B).sum() / len(steps))
        t_mod_ip = np.array([offset[s["fid"]] + s["ip"] for s in steps], dtype=np.int64)
        t_op = np.array([s["op"] for s in steps], dtype=np.int64)
        base = int(addrs[0]) - int(t_mod_ip[0])
        row["l0_opcode_acc"] = float(np.mean(ops == t_op))
        row["l0_ip_acc"] = float(np.mean(addrs.astype(np.int64) - base == t_mod_ip))
        lens = operand_lengths(rec, starts, addrs, ops)
        img = bytecode_image(rec, int(addrs.min()), int(addrs.max()) + 8)
        ok = []
        for s, a, o in zip(steps, addrs.tolist(), ops.tolist()):
            raw = "".join(f"{img[a + 1 + k]:02x}" if a + 1 + k in img else "??"
                          for k in range(lens.get(o, 1) - 1))
            ok.append(raw == s["raw"])
        row["l1_operand_acc"] = float(np.mean(ok))
        pooled.append((rec, starts, ops))
        t_op_all += t_op.tolist()
        t_sem_all += [sem[o] for o in t_op.tolist()]
    if not pooled:
        return build, rows
    hcls = handler_classes(pooled)
    by_sem: dict[str, set] = defaultdict(set)
    for o in hcls:
        by_sem[sem[o]].add(o)
    dup = [b for b in by_sem.values() if len(b) > 1]
    bytes_ = sorted(hcls)
    h, c, _ = homogeneity_completeness_v_measure([sem[o] for o in bytes_], [hcls[o] for o in bytes_])
    hs, cs, _ = homogeneity_completeness_v_measure(t_sem_all, [hcls[o] for o in t_op_all])
    build.update(opcode_bytes=len(bytes_), semantic_ops=len(by_sem),
                 handler_classes=len(set(hcls.values())), duplicated_ops=len(dup),
                 dup_merged=float(np.mean([len({hcls[o] for o in b}) == 1 for b in dup])) if dup else None,
                 handler_homogeneity=float(h), handler_completeness=float(c),
                 handler_step_homogeneity=float(hs), handler_step_completeness=float(cs))
    return build, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="native_pilot/out")
    ap.add_argument("--results-dir", default="ml/results")
    args = ap.parse_args()
    root = Path(args.root)
    builds, runs = [], []
    for d in sorted(root.glob("traces/*/*/seed=*")):
        rel = d.relative_to(root / "traces")
        prog, cfg = rel.parts[0], rel.parts[1]
        with open(root / "builds" / rel / "labels.json", "r", encoding="utf-8") as fh:
            labels = json.load(fh)
        b, rows = analyse_build(sorted(d.glob("native_input=*.bin")), labels)
        builds.append({"program": prog, "config": cfg, **b})
        runs += [{"program": prog, "config": cfg, **r} for r in rows]
        fmt = lambda kv: ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in kv)
        print(f"[native] {prog}/{cfg}: " + fmt(b.items()), flush=True)
        for r in rows:
            print(f"    input={r['input']}: " + fmt((k, v) for k, v in r.items() if k != "input"), flush=True)
    write_json(Path(args.results_dir) / "analysis" / "native_pilot.json", {"builds": builds, "runs": runs})


if __name__ == "__main__":
    main()
