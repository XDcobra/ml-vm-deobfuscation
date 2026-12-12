"""E4 (ADR-035): how far does an analyst get without machine learning?

New rule-based attacks, scored like the learned models on the test programs:

* H2 -- *signature + frequency rank* (T2). Each byte gets a signature from what the level shows:
  instruction length, whether jumps from it are never / sometimes / always taken, call-depth change
  (L0); plus the mean stack-depth change (L2). Within a signature the test build's bytes, ordered by
  execution count, are matched to the operations that carry this signature in the training programs,
  ordered by their total execution count (a frequency-rank attack refined by structure).
* H3 -- *emulation decision list* (T2, L3). Per byte, the share of executions that satisfy each
  hypothesis an analyst would test with visible values (pushes a local / an immediate, changes a
  local, result equals a+b, a-b, ..., a<b, ..., jumps, calls) decides the operation by a fixed list.
  Conditional branches are split into BRT/BRF in two ways: ``h3`` by execution count (the more
  frequent byte becomes the more frequent training branch op; the behaviour vector does not keep
  the popped condition), ``h3_cond`` by the popped condition itself (taken exactly when the top of
  the visible stack before the step is true -> BRT, when it is false -> BRF).
* H4 -- *constant-branch rule* (opaque predicates). Candidate conditional-branch bytes are, at L0,
  length-3 bytes that are taken at some executions and not at others (``varying``), optionally also
  length-3 bytes that are always taken and only ever jump forward (``varying+forward``: an
  unconditional forward jump is rare in compiled loops, an always-true opaque branch skips its dead
  block forward); at L2, length-3 bytes that pop a value (``pops``). A candidate site whose
  direction never changes over all 12 inputs is flagged as an opaque predicate. With L2 the guard is
  the maximal run of steps before the branch whose stack depth stays above the depth after the
  branch; these sites are flagged as opaque code. Ground truth (labels, scoring only): a branch site
  is ``opaque`` if it is the opaque predicate's branch or, under flattening, the flattening branch
  that replaced it (found through ``cfg_true``); ``dispatcher`` if it lies in a dispatcher block;
  ``original`` if it is (or replaced) an original branch. ``*_deflat`` repeats the scoring with
  dispatcher sites removed by the labels: the upper bound for an analyst who has already separated
  dispatcher from body code (G1).

* Op-identity audit (labels only): per inserting origin, which operations its instructions use
  although the function's pre-obfuscation code (``ir_true``) never uses them, in how many builds,
  and which share of its static instructions (all builds) and of its executed steps (all programs,
  seed 0) are marked by such an operation. ``bogus`` is split from ``junk`` by ``dummy_kind``.

Existing non-ML baselines (frequency rank, dataflow rule, dispatcher frequency) are read from their
result files; the random-forest predictions are re-scored with BRT/BRF merged (``rf_merged``) so the
comparison with H3 is fair. Nothing is retrained.

    PYTHONPATH=. python -m ml.analysis.heuristics

Writes ``<results-dir>/analysis/heuristics.json``.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from ml.data import behavior as bh
from ml.data import visibility
from ml.data.behavior import build_behavior
from ml.data.features import SEMANTIC_OPS
from ml.data.loader import Dataset, is_noise
from ml.eval.metrics import classification_metrics
from ml.utils.config import CACHE_DIR
from ml.utils.logging import write_json

OP = {o: i for i, o in enumerate(SEMANTIC_OPS)}
BRANCHES = (OP["VM_BRT"], OP["VM_BRF"])
PASS_UID_BASE = 1_000_000          # uids of instructions created by a pass start here (minivm)


def byte_stats(bb) -> dict[int, dict]:
    """Per physical byte: execution count and mean behaviour over all executions of the build."""
    X, ph = bb.concat("X"), bb.concat("phys_op")
    ln = bb.concat("length")
    out = {}
    for b in np.unique(ph):
        m = ph == b
        out[int(b)] = {"n": int(m.sum()), "x": X[m].mean(axis=0), "len": int(Counter(ln[m].tolist()).most_common(1)[0][0])}
    return out


def signature(s: dict, level: str) -> tuple:
    x = s["x"]
    taken = x[bh.IDX["taken"]]
    t = 0 if taken == 0 else (2 if taken == 1 else 1)
    call = int(np.sign(round(x[bh.IDX["depth_up"]] - x[bh.IDX["depth_down"]], 1)))
    sig = (s["len"], t, call)
    if level in ("L2", "L3"):
        sig += (int(round(float(x[bh.IDX["dsp"]]))),)
    return sig


def h2_fit(builds, level: str) -> dict:
    count: dict[tuple, Counter] = defaultdict(Counter)
    for b in builds:
        for byte, s in byte_stats(build_behavior(b, CACHE_DIR, _HASH)).items():
            op = b.labels.semantic_of_byte(byte)
            if op in OP:
                count[signature(s, level)][OP[op]] += s["n"]
    glob_ = Counter()
    for c in count.values():
        glob_.update(c)
    return {"by_sig": {k: [o for o, _ in c.most_common()] for k, c in count.items()},
            "global": glob_.most_common(1)[0][0]}


def h2_predict(model: dict, stats: dict[int, dict], level: str) -> dict[int, int]:
    groups: dict[tuple, list[int]] = defaultdict(list)
    for byte, s in stats.items():
        groups[signature(s, level)].append(byte)
    pred = {}
    for sig, bytes_ in groups.items():
        ops = model["by_sig"].get(sig, [model["global"]])
        for rank, byte in enumerate(sorted(bytes_, key=lambda b: -stats[b]["n"])):
            pred[byte] = ops[min(rank, len(ops) - 1)]
    return pred


_SPECIFIC = ["add", "sub", "mul", "div", "mod", "and", "or", "eq", "lt", "gt", "le", "ge", "ne"]


def h3_rule(s: dict, v1: bool = False) -> int:
    """``v1``: the first-run decision list (kept for the record, design revision 5): GOTO only if
    always taken, binary op only if the mean pop count exceeds 1.5, first maximal probe wins."""
    x, I = s["x"], bh.IDX
    probes = {p: x[I[f"probe_{p}"]] for p in bh.PROBES_BIN + bh.PROBES_UN}
    if x[I["depth_up"]] > 0.5:
        return OP["VM_INVK"]
    if x[I["depth_down"]] > 0.5 or (x[I["has_next"]] < 0.5 and x[I["n_pop"]] >= 1):
        return OP["VM_BACK"]
    if s["len"] == 3:
        if x[I["n_pop"]] < 0.5 and (not v1 or x[I["taken"]] > 0.999):
            return OP["VM_GOTO"]                    # a jump that pops nothing is unconditional
        return -1                                   # conditional branch: BRT or BRF, split later
    if x[I["loc_changed"]] > 0.5 or (x[I["n_pop"]] >= 0.5 and x[I["n_push"]] < 0.5 and s["len"] == 4):
        return OP["VM_STL"]
    if x[I["n_push"]] > 0.5 and x[I["n_pop"]] < 0.5:
        if x[I["opnd_eq_push_local"]] > 0.9:
            return OP["VM_LDL"]
        if s["len"] == 1:
            return OP["VM_COPY"]
        return OP["VM_IMM"]
    # binary op: depth -1 and a push at some execution (the stack diff of an execution whose result
    # equals the lower operand shows one pop and no push, like a DROP)
    binary = (x[I["n_pop"]] > 1.5 and x[I["n_push"]] > 0.5) if v1 else \
        (s["len"] == 1 and round(float(x[I["dsp"]])) == -1 and x[I["n_push"]] > 0)
    if binary:
        top = max(probes[p] for p in bh.PROBES_BIN)
        # among the hypotheses that hold equally often take the most specific one (a > b also
        # satisfies a != b and a >= b)
        name = next(p for p in (bh.PROBES_BIN if v1 else _SPECIFIC) if probes[p] == top)
        table = {"add": "VM_SUMI", "sub": "VM_DIFI", "mul": "VM_PRDI", "div": "VM_QUOI",
                 "mod": "VM_REMI", "eq": "VM_TEQ", "ne": "VM_TNE", "lt": "VM_TLT", "le": "VM_TLE",
                 "gt": "VM_TGT", "ge": "VM_TGE", "and": "VM_LAND", "or": "VM_LOR"}
        return OP[table[name]]
    if x[I["n_pop"]] > 0.5 and x[I["n_push"]] > 0.5:
        return OP["VM_NEGI"] if probes["neg"] >= probes["not"] else OP["VM_LNOT"]
    if x[I["n_pop"]] > 0.5:
        return OP["VM_DROP"]
    if x[I["has_next"]] < 0.5:
        return OP["VM_STOP"]
    return OP["VM_IDLE"]


def h3_predict(stats: dict[int, dict], branch_order: list[int], v1: bool = False) -> dict[int, int]:
    pred = {b: h3_rule(s, v1) for b, s in stats.items()}
    cond = sorted([b for b, p in pred.items() if p == -1], key=lambda b: -stats[b]["n"])
    for rank, b in enumerate(cond):
        pred[b] = branch_order[min(rank, len(branch_order) - 1)]
    return pred


def cond_agreement(build, bb, bytes_: set[int]) -> dict[int, float]:
    """L3: per byte, the share of its executions at which the branch was taken exactly when the
    popped condition (top of the visible stack before the step) is true."""
    agree, n = Counter(), Counter()
    for events, r in zip(build.traces(), bb.runs):
        steps = [e for e in visibility.mask_events(events) if e["type"] == "step"]
        assert len(steps) == len(r), "behaviour cache and trace disagree"
        t, hn = r.X[:, bh.IDX["taken"]], r.X[:, bh.IDX["has_next"]]
        for i in np.nonzero(np.isin(r.phys_op, list(bytes_)))[0]:
            st = steps[i]["stack"]
            if hn[i] < 0.5 or not st or not isinstance(st[-1], bool):
                continue
            b = int(r.phys_op[i])
            n[b] += 1
            agree[b] += bool(st[-1]) == bool(t[i])
    return {b: agree[b] / n[b] for b in n}


def h3_cond_predict(build, bb, stats: dict[int, dict]) -> dict[int, int]:
    pred = {b: h3_rule(s) for b, s in stats.items()}
    cond = {b for b, p in pred.items() if p == -1}
    agr = cond_agreement(build, bb, cond) if cond else {}
    for b in cond:
        pred[b] = OP["VM_BRT"] if agr.get(b, 1.0) >= 0.5 else OP["VM_BRF"]
    return pred


def _merge(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).copy()
    y[y == OP["VM_BRF"]] = OP["VM_BRT"]
    return y


def _t2_scores(ys, ps) -> dict:
    y, p = np.array(ys), np.array(ps)
    labels = list(range(len(SEMANTIC_OPS)))
    present = sorted(set(y.tolist()))
    f1 = f1_score(y, p, labels=present, average=None, zero_division=0)
    return {"macro_f1": classification_metrics(y, p, labels=labels)["macro_f1"],
            "macro_f1_brt_brf_merged": classification_metrics(_merge(y), _merge(p), labels=labels)["macro_f1"],
            "n": int(len(y)),
            "per_class_f1": {SEMANTIC_OPS[c]: float(v) for c, v in zip(present, f1)}}


def score_t2(builds, predict) -> dict:
    """``predict(build, bb, stats) -> {byte: op}``; unit = (build, executed byte) as in T2."""
    ys, ps = [], []
    for b in builds:
        bb = build_behavior(b, CACHE_DIR, _HASH)
        stats = byte_stats(bb)
        pred = predict(b, bb, stats)
        for byte in stats:
            op = b.labels.semantic_of_byte(byte)
            if op in OP:
                ys.append(OP[op]); ps.append(pred[byte])
    return _t2_scores(ys, ps)


def rf_merged(results_dir: Path, level: str, config: str) -> dict | None:
    """Re-score the saved random-forest T2 test predictions (no retraining) with and without
    BRT/BRF merged: capability results for the ladder levels, the main study for L3 otherwise."""
    pats = [f"{results_dir}/capability/{level}/t2_classical/t2_opcode/random_forest/{config}/seed=*/predictions.npz"]
    if level == "L3":
        pats.append(f"{results_dir}/t2_classical/t2_opcode/random_forest/{config}/seed=*/predictions.npz")
    for pat in pats:
        files = sorted(glob.glob(pat))
        if files:
            runs = []
            for f in files:
                with np.load(f, allow_pickle=True) as z:
                    r = _t2_scores(z["y_true"], z["y_pred"])
                    r.pop("per_class_f1")
                    runs.append(r)
            return {"source": str(Path(pat).parents[2]),
                    **{k: [r[k] for r in runs] for k in ("macro_f1", "macro_f1_brt_brf_merged", "n")}}
    return None


# --------------------------------------------------------------------------------------
# H4
# --------------------------------------------------------------------------------------

def branch_roles(build) -> dict[tuple[int, int], str]:
    """Labels only (scoring): the role of every BRT/BRF site, see the module docstring."""
    out = {}
    for f, raw in zip(build.labels.functions, build.labels.raw.get("functions") or []):
        preds = raw.get("opaque_predicates") or []
        opaque_branch = {p["branch_uid"] for p in preds}
        disp = {u for blk in f.cfg_observed if blk["role"] == "dispatcher" for u in blk["instr_uids"]}
        uid_block = {u: blk for blk in f.cfg_observed if blk["role"] != "dispatcher" for u in blk["instr_uids"]}
        true_last = {blk["block_id"]: blk["instr_uids"][-1] for blk in f.cfg_true if blk["instr_uids"]}
        for ins in f.instructions:
            if ins.get("semantic_op") not in ("VM_BRT", "VM_BRF"):
                continue
            uid, origin = ins["uid"], ins.get("origin")
            if origin == "flatten":
                if uid in disp:
                    role = "dispatcher"
                else:                                  # the branch that replaced a block's terminator
                    blk = uid_block.get(uid) or {}
                    term = true_last.get(blk.get("src_block"))
                    role = ("opaque" if term in opaque_branch else
                            "original" if term is not None and term < PASS_UID_BASE else "inserted")
            elif origin == "opaque":
                role = "opaque"
            elif origin in ("orig", "subst"):
                role = "original"
            else:
                role = "inserted"                      # e.g. bogus loops (origin junk)
            out[(f.func_id, ins["byte_offset"])] = role
    return out


def _site_truth(build, roles) -> dict[tuple[int, int], tuple[bool, str, bool, str]]:
    """Labels only: per site (is opaque code, category for the error breakdown, is_noise, op).
    Opaque code = the guard, the branch and the skip label of an opaque predicate, including the
    encoding spans of its constants (``opaque_id``) and the flattening branch that replaced it."""
    out = {}
    for f in build.labels.functions:
        disp = {blk["block_id"] for blk in f.cfg_observed if blk["role"] == "dispatcher"}
        for ins in f.instructions:
            key = (f.func_id, ins["byte_offset"])
            y = (ins.get("origin") == "opaque" or ins.get("opaque_id") is not None
                 or roles.get(key) == "opaque")
            cat = "dispatcher" if ins.get("obs_block") in disp and f.flattened else str(ins.get("origin"))
            out[key] = (y, cat, is_noise(ins), str(ins.get("semantic_op")))
    return out


def _prf(tp: int, fp: int, fn: int) -> dict:
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn}


def h4(builds, rule: str) -> dict:
    """Constant-branch rule: opaque branch sites and (rule ``pops``, L2) guard slices."""
    res: dict = {"rule": rule}
    acc = {v: Counter() for v in ("all", "deflat")}
    cand_roles, flag_roles = Counter(), Counter()
    sl = {v: Counter() for v in ("all", "deflat")}
    sl_fp, sl_fn = Counter(), Counter()
    sl_noise = Counter()
    for b in builds:
        bb = build_behavior(b, CACHE_DIR, _HASH)
        ph, ln, X = bb.concat("phys_op"), bb.concat("length"), bb.concat("X")
        taken, dsp = X[:, bh.IDX["taken"]], X[:, bh.IDX["dsp"]]
        sign, hn = X[:, bh.IDX["jump_sign"]], X[:, bh.IDX["has_next"]]
        cond = set()
        for p in np.unique(ph[ln == 3]):
            m = (ph == p) & (ln == 3) & (hn > 0.5)
            if not m.any():
                continue
            t = taken[m].mean()
            if rule == "pops":
                ok = dsp[m].mean() < -0.5
            else:
                ok = 0 < t < 1 or (rule == "varying+forward" and t == 1 and (sign[m] > 0).all())
            if ok:
                cond.add(int(p))
        dirs: dict[tuple, set] = defaultdict(set)
        for r in bb.runs:
            t = r.X[:, bh.IDX["taken"]]
            h = r.X[:, bh.IDX["has_next"]]
            for i in np.nonzero(np.isin(r.phys_op, list(cond)) & (h > 0.5))[0]:
                dirs[int(r.fid[i]), int(r.ip[i])].add(int(t[i]))
        flagged = {k for k, d in dirs.items() if len(d) == 1}
        roles = branch_roles(b)
        truth = _site_truth(b, roles)
        executed = {(int(f), int(a)) for r in bb.runs for f, a in zip(r.fid.tolist(), r.ip.tolist())}
        for key in executed:
            role = roles.get(key)
            if role is None and key not in dirs:
                continue                                  # neither a branch nor a candidate
            role = role or "not_a_branch"
            if key in dirs:
                cand_roles[role] += 1
            f = key in flagged
            flag_roles[role] += f
            y = role == "opaque"
            in_disp = role == "dispatcher" or truth.get(key, (0, ""))[1] == "dispatcher"
            for v in ("all", "deflat"):
                if v == "deflat" and in_disp:
                    continue
                acc[v]["tp"] += f and y; acc[v]["fp"] += f and not y; acc[v]["fn"] += (not f) and y
        if rule != "pops":
            continue
        guard: set[tuple] = set()
        guard_deflat: set[tuple] = set()
        for r in bb.runs:
            sp = np.rint(np.expm1(r.X[:, bh.IDX["sp_log"]])).astype(int)
            for i in range(len(r)):
                key = (int(r.fid[i]), int(r.ip[i]))
                if key not in flagged:
                    continue
                sl_sites = {key}
                base = sp[i] - 1                      # depth after the branch pops the condition
                j = i - 1
                while j >= 0 and r.fid[j] == r.fid[i] and sp[j] > base:
                    sl_sites.add((int(r.fid[j]), int(r.ip[j])))
                    j -= 1
                if j >= 0 and r.fid[j] == r.fid[i] and sp[j] == base:
                    sl_sites.add((int(r.fid[j]), int(r.ip[j])))   # the first push of the guard
                guard |= sl_sites
                if roles.get(key) != "dispatcher":
                    guard_deflat |= sl_sites
        for key in executed:
            if key not in truth:
                continue
            y, cat, noise, op = truth[key]
            for v, g_set in (("all", guard), ("deflat", guard_deflat)):
                if v == "deflat" and cat == "dispatcher":
                    continue
                g = key in g_set
                sl[v]["tp"] += g and y; sl[v]["fp"] += g and not y; sl[v]["fn"] += (not g) and y
            if key in guard:
                sl_noise[noise] += 1
                if not y:
                    sl_fp[cat] += 1
            elif y:
                sl_fn[op] += 1
    res["branch"] = _prf(acc["all"]["tp"], acc["all"]["fp"], acc["all"]["fn"])
    res["branch_deflat"] = _prf(acc["deflat"]["tp"], acc["deflat"]["fp"], acc["deflat"]["fn"])
    res["candidate_sites_by_role"] = dict(cand_roles)
    res["flagged_sites_by_role"] = dict(flag_roles)
    n_orig = cand_roles.get("original", 0)
    res["original_branch_sites"] = n_orig
    res["original_constant_share"] = flag_roles.get("original", 0) / max(n_orig, 1)
    if rule == "pops":
        res["opaque_sites"] = _prf(sl["all"]["tp"], sl["all"]["fp"], sl["all"]["fn"])
        res["opaque_sites_deflat"] = _prf(sl["deflat"]["tp"], sl["deflat"]["fp"], sl["deflat"]["fn"])
        res["opaque_sites_fp_by_category"] = dict(sl_fp.most_common())
        res["opaque_sites_fn_by_op"] = dict(sl_fn.most_common())
        res["flagged_sites_is_noise_precision"] = sl_noise[True] / max(sum(sl_noise.values()), 1)
    return res


def forward_census(builds) -> dict:
    """L0: always-taken length-3 bytes by operation (labels, scoring only) and jump direction
    (visible). Checks the ``varying+forward`` rule on every program, not only the test ones."""
    out: Counter = Counter()
    for b in builds:
        bb = build_behavior(b, CACHE_DIR, _HASH)
        ph, ln, X = bb.concat("phys_op"), bb.concat("length"), bb.concat("X")
        taken, sign, hn = X[:, bh.IDX["taken"]], X[:, bh.IDX["jump_sign"]], X[:, bh.IDX["has_next"]]
        for p in np.unique(ph[ln == 3]):
            m = (ph == p) & (ln == 3) & (hn > 0.5)
            if not m.any() or taken[m].mean() < 1:
                continue
            fwd = (sign[m] > 0).mean()
            d = "forward_only" if fwd == 1 else ("backward_only" if fwd == 0 else "mixed")
            out[f"{b.labels.semantic_of_byte(int(p))}:{d}"] += 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------------------
# op-identity audit
# --------------------------------------------------------------------------------------

def _origin(ins: dict) -> str:
    o = str(ins.get("origin"))
    return "bogus" if o == "junk" and ins.get("dummy_kind") == "bogus_loop" else o


def op_identity_audit(builds, exec_builds) -> dict:
    """Per inserting origin: builds whose inserted code uses an op that the function's
    pre-obfuscation code (``ir_true``) never uses, which ops (number of builds), the share of the
    origin's static instructions with such an op, and (``exec_builds``) of its executed steps."""
    n_builds: Counter = Counter()
    leak_builds: Counter = Counter()
    leak_ops: dict[str, Counter] = defaultdict(Counter)
    static = defaultdict(Counter)
    for b in builds:
        seen, leaked = set(), set()
        for f in b.labels.functions:
            ref = {e.get("op") for e in f.ir_true}
            for ins in f.instructions:
                o = _origin(ins)
                if o == "orig":
                    continue
                seen.add(o)
                bad = ins.get("semantic_op") not in ref
                static[o]["n"] += 1
                static[o]["leak"] += bad
                if bad:
                    leaked.add((o, ins.get("semantic_op")))
        for o in seen:
            n_builds[o] += 1
        for o in {o for o, _ in leaked}:
            leak_builds[o] += 1
        for o, op in leaked:
            leak_ops[o][op] += 1
    executed = defaultdict(Counter)
    for b in exec_builds:
        bb = build_behavior(b, CACHE_DIR, _HASH)
        ref = {f.func_id: {e.get("op") for e in f.ir_true} for f in b.labels.functions}
        fid, ip = bb.concat("fid"), bb.concat("ip")
        cnt = Counter(zip(fid.tolist(), ip.tolist()))
        for (fi, a), k in cnt.items():
            ins = b.labels.site(fi, a)
            if ins is None or _origin(ins) == "orig":
                continue
            o = _origin(ins)
            executed[o]["n"] += k
            executed[o]["leak"] += k * (ins.get("semantic_op") not in ref.get(fi, set()))
    return {o: {"builds": n_builds[o], "builds_with_leak": leak_builds[o],
                "leaking_ops": dict(leak_ops[o].most_common()),
                "static_share": static[o]["leak"] / max(static[o]["n"], 1),
                "executed_share": (executed[o]["leak"] / executed[o]["n"]) if executed[o]["n"] else None}
            for o in sorted(n_builds)}


_HASH = "nohash"


def _parts(spec: str):
    for part in spec.split(";"):
        root, cfgs = part.split(":")
        yield root, cfgs.split(",")


def main() -> None:
    global _HASH
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--t2", default="dataset_ladder:permute,full,full_extended;dataset_t2pass:opaque+permute,encode+permute,flatten+permute")
    ap.add_argument("--h4", default="dataset_t2pass:permute,opaque+permute,flatten+permute;dataset_ladder:full,full_extended")
    ap.add_argument("--audit", default="dataset_t2pass:junk+permute,opaque+permute,encode+permute,flatten+permute,subst+permute,transpose+permute,shuffle+permute;dataset_tmpl:junk+bogus;dataset_ladder:full,full_extended")
    ap.add_argument("--only", default="audit,t2,h4", help="comma list of parts to run")
    ap.add_argument("--out", default=None, help="output file (default <results-dir>/analysis/heuristics.json)")
    args = ap.parse_args()
    only = set(args.only.split(","))
    out_path = Path(args.out) if args.out else Path(args.results_dir) / "analysis" / "heuristics.json"
    res: dict = {"h2": {}, "h3": {}, "h3_cond": {}, "rf_merged": {}, "h4": {}, "op_identity": {}}
    if only != {"audit", "t2", "h4"} and out_path.exists():   # partial rerun: keep the other parts
        res.update(json.loads(out_path.read_text()))
        for part, keys in (("audit", ("op_identity",)), ("t2", ("h2", "h3", "h3_cond", "h3_val", "h3_v1", "rf_merged")),
                           ("h4", ("h4", "h4_forward_census_L0"))):
            if part in only:
                for k in keys:
                    res[k] = {}
    if "audit" in only:
        visibility.set_level("L0")
        for root, cfgs in _parts(args.audit):
            ds = Dataset(root)
            _HASH = ds.content_hash
            for c in cfgs:
                bs = ds.builds(None, [c])
                res["op_identity"][c] = op_identity_audit(bs, [b for b in bs if b.seed == 0])
                print(f"[e4] op identity {c}: {res['op_identity'][c]}", flush=True)
    if "t2" in only:
        for root, cfgs in _parts(args.t2):
            for level in ("L0", "L2", "L3"):
                visibility.set_level(level)
                ds = Dataset(root)
                _HASH = ds.content_hash
                for c in cfgs:
                    tr, te = ds.builds("train", [c]), ds.builds("test", [c])
                    res["rf_merged"].setdefault(level, {})[c] = rf_merged(Path(args.results_dir), level, c)
                    if level in ("L0", "L2"):
                        m = h2_fit(tr, level)
                        f = score_t2(te, lambda b, bb, st: h2_predict(m, st, level))
                        res["h2"].setdefault(level, {})[c] = f
                        print(f"[e4] H2 {level} {c}: {f}", flush=True)
                    if level == "L3":
                        cnt = Counter()
                        for b in tr:
                            for byte, s in byte_stats(build_behavior(b, CACHE_DIR, _HASH)).items():
                                op = b.labels.semantic_of_byte(byte)
                                if op in ("VM_BRT", "VM_BRF"):
                                    cnt[OP[op]] += s["n"]
                        order = [o for o, _ in cnt.most_common()] or list(BRANCHES)
                        res["h3"][c] = score_t2(te, lambda b, bb, st: h3_predict(st, order))
                        res["h3_cond"][c] = score_t2(te, h3_cond_predict)
                        # the decision list was revised after inspecting test confusions (docs/11,
                        # E4 design revision 5); the validation programs show whether it generalises
                        va = ds.builds("val", [c])
                        res.setdefault("h3_val", {})[c] = score_t2(va, h3_cond_predict)
                        res.setdefault("h3_v1", {})[c] = {
                            "test": score_t2(te, lambda b, bb, st: h3_predict(st, order, v1=True)),
                            "val": score_t2(va, lambda b, bb, st: h3_predict(st, order, v1=True))}
                        print(f"[e4] H3 L3 {c}: {res['h3'][c]} cond: {res['h3_cond'][c]}", flush=True)
                    print(f"[e4] RF {level} {c}: {res['rf_merged'][level][c]}", flush=True)
    if "h4" in only:
        for root, cfgs in _parts(args.h4):
            for level, rules in (("L0", ("varying", "varying+forward")), ("L2", ("pops",))):
                visibility.set_level(level)
                ds = Dataset(root)
                _HASH = ds.content_hash
                for c in cfgs:
                    if level == "L0":
                        fc = forward_census([b for b in ds.builds(None, [c]) if b.seed == 0])
                        res.setdefault("h4_forward_census_L0", {})[c] = fc
                        print(f"[e4] H4 L0 forward census {c}: {fc}", flush=True)
                    for rule in rules:
                        r = h4(ds.builds("test", [c]), rule)
                        res["h4"].setdefault(f"{level}:{rule}", {})[c] = r
                        print(f"[e4] H4 {level} {rule} {c}: {r}", flush=True)
    write_json(out_path, res)


if __name__ == "__main__":
    main()
