"""GNN task G2, deflattening: recover the original control-flow edges of flattened functions
from traces (ADR-031). Under flattening every original block still executes in its true order,
interrupted by the dispatcher, so an analyst who knows which trace blocks are original code
reads the original edges off the sequence of block entries ("dynamic succession").

Three role sources are compared on the attacker-realistic trace CFG of the test programs:
``oracle`` (true block roles: upper bound), ``<model>`` (roles predicted by a trained G1 model,
read from its saved test predictions), and ``frequency`` (non-ML analyst heuristic: blocks
entered at least half as often as the most frequently entered block are the dispatcher).

    python -m ml.analysis.deflatten --dataset dataset/ --models graphsage_trace

An edge is emitted between two consecutive original-code entries in the same frame only if a
dispatcher block was entered in between; consecutive pieces of one original block that an opaque
predicate split apart are otherwise taken for a self-loop. Predicted edges are mapped to original
blocks through the labels (evaluation only) and scored against ``cfg_true`` among executed blocks.
Writes ``<results-dir>/analysis/deflatten.json``.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml.data.behavior import build_behavior
from ml.data.graph_builder import ROLES, _function_stats, _role, _trace_blocks
from ml.tasks.common import Context, base_parser

BODY, DISPATCHER = ROLES.index("body"), ROLES.index("dispatcher")


def entry_sequences(bb, fid: int, block_start: dict[int, int]) -> list[list[int]]:
    """Per frame of function ``fid``: the trace blocks in the order they are entered."""
    seqs: list[list[int]] = []
    for r in bb.runs:
        cur: dict[int, list[int]] = {}
        prev = -1
        for f, ip, d in zip(r.fid.tolist(), r.ip.tolist(), r.depth.tolist()):
            if d > prev and d in cur:          # a new frame at this depth: the old one ended
                seqs.append(cur.pop(d))
            elif d < prev:                     # returned: deeper frames are finished
                for k in [k for k in cur if k > d]:
                    seqs.append(cur.pop(k))
            prev = d
            if f == fid:
                n = block_start.get(ip)
                if n is not None:
                    cur.setdefault(d, []).append(n)
        seqs.extend(cur.values())
    return seqs


def edges_from(seqs, roles: np.ndarray, use_roles: bool) -> set[tuple[int, int]]:
    """Node-level edges by dynamic succession (see module doc)."""
    out = set()
    for seq in seqs:
        last, via_disp = None, False
        for n in seq:
            if use_roles and roles[n] == DISPATCHER:
                via_disp = True
                continue
            if use_roles and roles[n] != BODY:
                continue
            if last is not None and (via_disp or not use_roles) and (use_roles or n != last):
                out.add((last, n))
            last, via_disp = n, False
    return out


def original_edges(fl, dead_uids: frozenset = frozenset()) -> set[tuple[int, int]]:
    """Edges of the original program's CFG between blocks of ``cfg_true``.

    ``cfg_true`` is the CFG when flattening runs, i.e. after opaque predicates were inserted, so it
    contains guard and bogus blocks. Those carry no original instruction; an edge b -> s is
    original if s is reachable from b through such inserted blocks only. The never-taken dead
    branches of opaque predicates (``dead_uids``) are not followed: they are not part of the
    original program, and after block transposition they can lead anywhere."""
    succ = {b["block_id"]: list(b["succ"]) for b in fl.cfg_true}
    # A block is original code if some instruction of the final code stems from one of its
    # instructions: this keeps constants that encoding replaced after flattening (their decode
    # sequence points back to them) and drops original jumps that flattening removed.
    # Substituted operations count as original too: their replacement instructions carry the
    # original's uid as origin_uid.
    present = {i["origin_uid"] for i in fl.instructions if i.get("origin_uid") is not None}

    def original(u):
        return u in present or fl.by_uid.get(u, {}).get("origin_uid") is not None

    is_orig = {b["block_id"]: any(original(u) for u in b["instr_uids"]) for b in fl.cfg_true}
    dead = {b["block_id"] for b in fl.cfg_true if dead_uids.intersection(b["instr_uids"])}
    out = set()
    for b in succ:
        if not is_orig[b]:
            continue
        stack, seen = list(succ[b]), set()
        while stack:
            s = stack.pop()
            if s in seen or s not in succ or s in dead:
                continue
            seen.add(s)
            if is_orig[s]:
                out.add((b, s))
            else:
                stack.extend(succ[s])
    return out


def function_case(build, bb, fl):
    sites, trans = _function_stats(bb, fl.func_id)
    blocks = _trace_blocks(sites, trans)
    if not blocks:
        return None
    uid_block = {u: b["block_id"] for b in fl.cfg_true for u in b["instr_uids"]}
    node_block, y = [], []
    for ips in blocks:
        ins = [fl.by_offset[a] for a in ips if a in fl.by_offset]
        # cfg_true lists an instruction by its own uid if it existed when flattening ran
        # (original or substituted), by its origin_uid if it was created later (encoding)
        orig = Counter(uid_block.get(i["uid"], uid_block.get(i["origin_uid"])) for i in ins
                       if i.get("origin_uid") is not None
                       and (i["uid"] in uid_block or i["origin_uid"] in uid_block))
        node_block.append(orig.most_common(1)[0][0] if orig else None)
        y.append(_role(ins))
    executed = {b for b in node_block if b is not None}
    raw = next((f for f in build.labels.raw.get("functions") or []
                if int(f.get("func_id", -1)) == fl.func_id), {})
    dead_uids = frozenset(u for p in raw.get("opaque_predicates") or []
                          for u in p.get("dead_block_uids") or [])
    true_edges = {e for e in original_edges(fl, dead_uids) if e[0] in executed and e[1] in executed}
    seqs = entry_sequences(bb, fl.func_id, {ips[0]: n for n, ips in enumerate(blocks)})
    # Non-ML analyst heuristic: the dispatcher runs on every transition, so blocks entered at
    # least half as often as the most frequently entered block are taken for dispatcher code.
    counts = np.bincount(np.concatenate([np.asarray(s, int) for s in seqs]) if seqs else
                         np.zeros(0, int), minlength=len(blocks))
    freq = np.where(counts >= 0.5 * counts.max(), DISPATCHER, BODY) if counts.max() > 0 \
        else np.full(len(blocks), BODY)
    return {"node_block": node_block, "y": np.array(y), "true": true_edges, "seqs": seqs,
            "freq_roles": freq}


def score(case, roles: np.ndarray, use_roles: bool) -> tuple[int, int, int, bool]:
    nb = case["node_block"]
    pred = set()
    invalid = 0
    for u, v in edges_from(case["seqs"], roles, use_roles):
        if nb[u] is None or nb[v] is None:
            invalid += 1
        else:
            pred.add((nb[u], nb[v]))
    tp = len(pred & case["true"])
    return tp, len(pred - case["true"]) + invalid, len(case["true"] - pred), \
        (invalid == 0 and pred == case["true"])


def load_predictions(results_dir: Path, model: str) -> dict[int, dict[tuple[str, int], np.ndarray]]:
    """seed -> (build, func_id) -> node predictions, from the GNN's saved test predictions."""
    out: dict[int, dict] = {}
    for p in sorted(results_dir.glob(f"gnn/gnn_cfg/{model}/all/seed=*/predictions.npz")):
        seed = int(p.parent.name.split("=")[1])
        z = np.load(p, allow_pickle=True)
        bounds = np.concatenate([[0], np.cumsum(z["graph_len"])])
        out[seed] = {(str(b), int(f)): z["pred"][bounds[i]:bounds[i + 1]]
                     for i, (b, f) in enumerate(zip(z["build"], z["func_id"]))}
    return out


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0], default_seeds="1")
    ap.add_argument("--models", default="graphsage_trace")
    args = ap.parse_args()
    ctx = Context(args)
    preds = {m: load_predictions(Path(args.results_dir), m) for m in args.models.split(",")}
    tally: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for config in ctx.configs("F"):
        for b in ctx.builds([config])["test"]:
            bb = build_behavior(b, ctx.cache_dir, ctx.hash)
            for fl in b.labels.functions:
                if not fl.flattened:
                    continue
                case = function_case(b, bb, fl)
                if case is None:
                    continue
                variants = {"oracle": (case["y"], True), "frequency": (case["freq_roles"], True)}
                for m, by_seed in preds.items():
                    for seed, table in by_seed.items():
                        r = table.get((b.key, fl.func_id))
                        if r is not None and len(r) == len(case["y"]):
                            variants[f"{m}/seed={seed}"] = (r, True)
                for name, (roles, use) in variants.items():
                    tp, fp, fn, exact = score(case, roles, use)
                    t = tally[(config, name)]
                    t[0] += tp; t[1] += fp; t[2] += fn; t[3] += exact; t[4] += 1
        print(f"[deflatten] {config}: " + ", ".join(
            f"{n}={2 * t[0] / max(2 * t[0] + t[1] + t[2], 1):.3f}"
            for (c, n), t in sorted(tally.items()) if c == config and "seed=" not in n), flush=True)
    out: dict[str, dict] = defaultdict(dict)
    for (config, name), (tp, fp, fn, exact, n) in sorted(tally.items()):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[config][name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                             "graph_accuracy": exact / n if n else float("nan"), "functions": n}
    path = Path(args.results_dir) / "analysis" / "deflatten.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
