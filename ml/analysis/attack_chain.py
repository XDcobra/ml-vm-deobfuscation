"""E3 (ADR-035): the attack as a chain -- which link carries the end result?

The T1 template pipeline (``pipeline_t2t3`` in ``ml/tasks/t1_trace2ir/train_classical.py``)
recovers IR from a trace window in stages. Each stage is switched between the attacker's own
output and an oracle (labels); the full 2^4 factorial gives every cell, so the contribution of a
stage is measured with and without the others (knock-out, knock-in, Shapley share):

* removal  -- drop inserted steps: T3 random forest on ``is_noise`` (pred) or the label (oracle);
* naming   -- name each opcode byte: T2 random forest (pred) or the label (oracle);
* collapse -- fold a span of steps that together implement one original instruction (a
  constant-decode span of ``encode`` or a substitution span of ``subst``) into that instruction:
  not attempted (none, as in the pipeline) or done from the labels (oracle). The oracle marks the
  span and names the original instruction; the constant of a decoded ``VM_IMM`` still comes from
  the operand stage (at L3 it is the value the span leaves on the stack);
* operands -- the operand tokens: read off the visible behaviour by the fixed templates
  (``step_tokens``; quality follows the capability level) or taken from the labels (oracle: the
  operands of the original instruction, i.e. original slot numbers and jump directions).

Target (design revision, docs/11 E3): the T1 target as defined in docs/03 -- the ``ir_true``
entries of the distinct ``origin_uid`` s of the window in execution order. ``t1_target`` in
``ml/data/windows.py`` deviates in two places, which E3 corrects locally (both are reported):
consecutive steps of one substitution span emit the original instruction once per step, and the
jump direction of an ``ir_true`` entry is always ``<fwd>`` because its operand is a label id, not
a displacement (the direction here follows the position of the label's ``VM_IDLE`` marker).

Generalist regime as in T1: both forests are trained once on the training programs of all
configs. Metrics on the non-empty test windows (64 steps, stride 32 as T1): token edit
similarity (T1 headline) and the same on mnemonics only (operand tokens removed). Diagnostics:
execution-weighted removal errors of the forest (real steps removed, inserted steps kept, by
emitting pass) and template operand errors by operand kind.

    PYTHONPATH=. python -m ml.analysis.attack_chain --dataset dataset_ladder --visibility L3

Writes ``<results-dir>/analysis/attack_chain_<level>[_<tag>].json``.
"""
from __future__ import annotations

import argparse
from itertools import combinations, product
from math import factorial
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from ml.data import visibility
from ml.data.behavior import build_behavior
from ml.data.features import SEMANTIC_OPS, extract, t2_build_table, t3_build_table
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs, is_noise
from ml.data.tokenizer import (BACK, FWD, UNK_OP, arity_token, const_token, func_token,
                               ir_instr_tokens, slot_token)
from ml.data.windows import t1_windows
from ml.eval.metrics import mean_std
from ml.models.classical import ClassicalModel
from ml.tasks.t1_trace2ir.train_classical import step_tokens
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

SEEDS = (1, 2, 3)
STAGES = ("removal", "naming", "collapse", "operands")
OPTIONS = {"removal": ("pred", "oracle"), "naming": ("pred", "oracle"),
           "collapse": ("none", "oracle"), "operands": ("template", "oracle")}
JUMPS = ("VM_GOTO", "VM_BRT", "VM_BRF")
OPERAND_KIND = {"VM_IMM": "const", "VM_LDL": "slot", "VM_STL": "slot", "VM_GOTO": "jump",
                "VM_BRT": "jump", "VM_BRF": "jump", "VM_INVK": "call", "VM_BACK": "call"}


def mnemonics(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.startswith("VM_") or t == UNK_OP]


def edit_similarity(p: list[str], r: list[str]) -> float:
    """``1 - d / max(len)`` as in ``ml.eval.metrics.sequence_metrics`` (token Levenshtein)."""
    if not p and not r:
        return 1.0
    return 1.0 - Levenshtein.distance(p, r) / max(len(p), len(r))


# ------------------------------------------------------------------------------ target

def _entry_tokens(fl) -> dict[int, list[str]]:
    """Tokens of every ``ir_true`` entry of a function, jump direction from the label position."""
    cache = getattr(fl, "_e3_tokens", None)
    if cache is not None:
        return cache
    label_pos = {e["operands"][0]: k for k, e in enumerate(fl.ir_true)
                 if e["op"] == "VM_IDLE" and e.get("operands")}
    out = {}
    for k, e in enumerate(fl.ir_true):
        toks = ir_instr_tokens(e)
        ops = e.get("operands") or []
        if e["op"] in JUMPS and ops and isinstance(ops[0], int) and ops[0] in label_pos:
            toks = [e["op"], FWD if label_pos[ops[0]] > k else BACK]
        out[e["uid"]] = toks
    fl._e3_tokens = out
    return out


def chain_target(build, fids, ips) -> list[str]:
    """docs/03 T1 target: ``ir_true`` of the distinct ``origin_uid`` s in execution order (a run of
    consecutive steps of one original instruction -- decode or substitution span -- gives it once)."""
    out: list[str] = []
    prev = None
    for f, ip in zip(fids, ips):
        fl = build.labels.by_fid.get(int(f))
        ins = fl.by_offset.get(int(ip)) if fl else None
        if ins is None or ins.get("origin_uid") is None:
            prev = None
            continue
        key = (int(f), ins["origin_uid"])
        if key == prev:
            continue
        prev = key
        toks = _entry_tokens(fl).get(ins["origin_uid"])
        if toks is not None:
            out.extend(toks)
    return out


def _label_operands(ins: dict) -> list[str]:
    """Operand tokens of an emitted (inserted) instruction from its own label record."""
    op, o = ins.get("semantic_op"), ins.get("operands") or []
    if op == "VM_IMM":
        return [const_token(ins.get("imm"))]
    if op in ("VM_LDL", "VM_STL"):
        return [slot_token(o[0] if o else 0)]
    if op in JUMPS:
        v = int(o[0]) if o else 0
        return [BACK if v < 0 or (v & 0xFFFF) >= 0x8000 else FWD]
    if op == "VM_INVK":
        return [func_token(o[0] if o else 0), arity_token(o[1] if len(o) > 1 else 0)]
    if op == "VM_BACK":
        return [arity_token(o[0] if o else 0)]
    return []


# ------------------------------------------------------------------------- per-step data

class RunInfo:
    """Label-derived per-step arrays of one run (oracles and target only, never model input)."""

    def __init__(self, build, r):
        n = len(r)
        self.r = r
        self.phys = r.phys_op.tolist()
        self.site = [(int(f), int(a)) for f, a in zip(r.fid.tolist(), r.ip.tolist())]
        self.noise = [True] * n          # oracle removal
        self.key: list = [None] * n      # (fid, origin_uid) of non-noise steps
        self.span = [False] * n          # step belongs to a decode / substitution span
        self.entry: list = [None] * n    # tokens of the original instruction (corrected)
        self.oracle_ops: list = [[] for _ in range(n)]
        self.phys_ops: list = [None] * n  # operands of the executed instruction itself
        self.origin: list = [None] * n    # emitting stage (orig, junk, opaque, flatten, encode, ...)
        for i, (f, a) in enumerate(self.site):
            fl = build.labels.by_fid.get(f)
            ins = fl.by_offset.get(a) if fl else None
            if ins is None:
                continue
            ou = ins.get("origin_uid")
            self.phys_ops[i] = _label_operands(ins)
            self.origin[i] = str(ins.get("origin", "?"))
            self.noise[i] = bool(is_noise(ins))
            if ou is not None:
                self.key[i] = (f, ou)
                self.span[i] = ins.get("origin") != "orig"
                self.entry[i] = _entry_tokens(fl).get(ou)
            if ou is not None and not self.span[i] and self.entry[i] is not None:
                self.oracle_ops[i] = self.entry[i][1:]
            else:
                self.oracle_ops[i] = _label_operands(ins)


def removal_errors(infos: dict, keys: list, pred_noise: dict) -> dict:
    """Execution-weighted errors of the predicted removal on whole test runs: share of non-noise
    steps removed, and inserted steps kept per non-noise step, each by emitting stage."""
    n_sig = n_noise = 0
    removed: dict = {}
    kept: dict = {}
    for key in keys:
        for ri, pn in zip(infos[key], pred_noise[key]):
            for z, p, o in zip(ri.noise, pn, ri.origin):
                if o is None:
                    continue
                if z:
                    n_noise += 1
                    if not p:
                        kept[o] = kept.get(o, 0) + 1
                else:
                    n_sig += 1
                    if p:
                        removed[o] = removed.get(o, 0) + 1
    d = max(n_sig, 1)
    return {"n_signal": n_sig, "n_noise": n_noise,
            "signal_removed": sum(removed.values()) / d,
            "noise_kept_rate": sum(kept.values()) / max(n_noise, 1),
            "noise_kept_per_signal": sum(kept.values()) / d,
            "removed_by_origin": {k: v / d for k, v in sorted(removed.items())},
            "kept_by_origin_per_signal": {k: v / d for k, v in sorted(kept.items())}}


def window_tokens(ri: RunInfo, lo: int, hi: int, cell: dict, noise, names: dict) -> list[str]:
    r = ri.r
    collapse = cell["collapse"] == "oracle"
    oracle_ops = cell["operands"] == "oracle"
    out: list[str] = []
    prev = None
    for i in range(lo, hi):
        if noise[i]:
            prev = None
            continue
        if collapse and ri.span[i] and ri.entry[i] is not None:
            k = ri.key[i]
            if k == prev:
                continue
            prev = k
            op = ri.entry[i][0]
            if oracle_ops:
                out.extend(ri.entry[i])
            else:  # operand read at the last step of the span inside the window
                j = i
                while j + 1 < hi and not noise[j + 1] and ri.key[j + 1] == k and ri.span[j + 1]:
                    j += 1
                out.append(op)
                out.extend(step_tokens(op, r, j)[1:])
            continue
        prev = None
        op = names.get(ri.phys[i], UNK_OP)
        if oracle_ops:
            out.append(op)
            out.extend(ri.oracle_ops[i])
        else:
            out.extend(step_tokens(op, r, i))
    return out


def operand_errors(infos: dict, by_cfg: dict, oracle_names: dict) -> dict:
    """With removal, naming and collapse from the labels: share of executed instructions whose
    template operand differs from the original, per operand kind, split by cause. Execution-weighted
    over whole test runs (no windowing)."""
    res: dict = {}
    for cfg, keys in by_cfg.items():
        cnt: dict = {}
        for key in keys:
            names = oracle_names[key]
            for ri in infos[key]:
                n = len(ri.phys)
                i = 0
                while i < n:
                    if ri.noise[i]:
                        i += 1
                        continue
                    if ri.span[i] and ri.entry[i] is not None:
                        j = i
                        while j + 1 < n and not ri.noise[j + 1] and ri.key[j + 1] == ri.key[i]:
                            j += 1
                        op, truth, phys = ri.entry[i][0], ri.entry[i][1:], None
                        tmpl = step_tokens(op, ri.r, j)[1:]
                        i = j + 1
                    else:
                        op = names.get(ri.phys[i], UNK_OP)
                        truth = ri.oracle_ops[i]
                        tmpl = step_tokens(op, ri.r, i)[1:]
                        phys = ri.phys_ops[i]
                        i += 1
                    kind = OPERAND_KIND.get(op)
                    if kind is None:
                        continue
                    c = cnt.setdefault(kind, {"n": 0, "wrong": 0, "wrong_physical_equal": 0})
                    c["n"] += 1
                    if tmpl != truth:
                        c["wrong"] += 1
                        # template read the instruction correctly, but the obfuscation changed the
                        # operand itself (slot shuffle, block transposition)
                        c["wrong_physical_equal"] += int(phys is not None and tmpl == phys)
        res[cfg] = {k: {**v, "error_rate": v["wrong"] / v["n"] if v["n"] else float("nan")}
                    for k, v in sorted(cnt.items())}
    return res


# ---------------------------------------------------------------------------- driver

def shapley(values: dict) -> dict:
    """Shapley share of each stage in ``v(all oracle) - v(all pred)`` from the full factorial."""
    m = len(STAGES)
    out = {}
    for s in STAGES:
        rest = [t for t in STAGES if t != s]
        phi = 0.0
        for k in range(m):
            w = factorial(k) * factorial(m - k - 1) / factorial(m)
            for sub in combinations(rest, k):
                on = frozenset(sub)
                phi += w * (values[on | {s}] - values[on])
        out[s] = phi
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--configs", default="permute,junk,full,full_extended")
    ap.add_argument("--window", type=int, default=None, help="default: T1 src_window")
    ap.add_argument("--stride", type=int, default=None, help="default: T1 stride")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--jobs", type=int, default=1, help="random-forest threads")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    args = ap.parse_args()
    visibility.set_level(args.visibility)
    ds = Dataset(args.dataset)
    configs = args.configs.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    s2s = load_hparams(None)["seq2seq"]
    window = args.window or s2s["src_window"]
    stride = args.stride or s2s["stride"]
    builds = {s: ds.builds(s, configs) for s in SPLITS}
    assert_disjoint_programs(builds["train"], builds["val"], builds["test"])

    # test windows (identical to T1: t1_windows per build), kept only where the target is non-empty
    infos, tabs, wins, oracle_names, oracle_noise = {}, {}, [], {}, {}
    t1_vs = {c: [] for c in configs}
    for b in builds["test"]:
        bb = build_behavior(b, CACHE_DIR, ds.content_hash)
        tw = t1_windows([b], window, stride, None, CACHE_DIR, ds.content_hash)
        infos[b.key] = [RunInfo(b, r) for r in bb.runs]
        tab2, tab3 = t2_build_table(b, bb), t3_build_table(b, bb)
        tabs[b.key] = (tab2, tab3)
        oracle_names[b.key] = dict(zip(tab2.meta["byte"].tolist(),
                                       [SEMANTIC_OPS[k] for k in tab2.y["semantic_op"]]))
        oracle_noise[b.key] = [ri.noise for ri in infos[b.key]]
        for t_old, run, lo in zip(tw.targets, tw.meta["run"].tolist(), tw.meta["start"].tolist()):
            r = bb.runs[run]
            hi = min(len(r), lo + window)
            tgt = chain_target(b, r.fid[lo:hi], r.ip[lo:hi])
            if tgt:
                wins.append((b.key, b.config, run, lo, hi, tgt))
                t1_vs[b.config].append(edit_similarity(list(t_old), tgt))
    cfg_of = np.array([w[1] for w in wins])
    by_cfg = {c: sorted({b.key for b in builds["test"] if b.config == c}) for c in configs}
    print(f"[e3] {args.visibility}: {len(wins)} non-empty windows", flush=True)

    tr2 = extract(builds["train"], "t2", CACHE_DIR, ds.content_hash)
    tr3 = extract(builds["train"], "t3", CACHE_DIR, ds.content_hash)
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    cells = [dict(zip(STAGES, v)) for v in product(*(OPTIONS[s] for s in STAGES))]

    def evaluate(cell, names_of, noise_of) -> dict:
        memo: dict = {}
        e = np.empty(len(wins)); mn = np.empty(len(wins))
        for k, (key, _, run, lo, hi, tgt) in enumerate(wins):
            p = window_tokens(infos[key][run], lo, hi, cell, noise_of[key][run], names_of[key])
            mk = (tuple(p), tuple(tgt))
            if mk not in memo:
                memo[mk] = (edit_similarity(p, tgt), edit_similarity(mnemonics(p), mnemonics(tgt)))
            e[k], mn[k] = memo[mk]
        out = {c: (float(e[cfg_of == c].mean()), float(mn[cfg_of == c].mean())) for c in configs}
        out["all"] = (float(e.mean()), float(mn.mean()))
        return out

    per_seed: dict = {}  # seed -> cell index -> config -> (edit, mnemonic)
    oracle_only: dict = {}
    rem_err: dict = {}
    for seed in seeds:
        set_seed(seed)
        t2 = ClassicalModel("random_forest", seed=seed, n_jobs=args.jobs, **hp).fit(
            tr2.X, tr2.y["semantic_op"])
        t3 = ClassicalModel("random_forest", seed=seed, n_jobs=args.jobs, **hp).fit(
            tr3.X, tr3.y["is_noise"])
        pred_names, pred_noise = {}, {}
        for key, (tab2, tab3) in tabs.items():
            pred_names[key] = dict(zip(tab2.meta["byte"].tolist(),
                                       [SEMANTIC_OPS[k] for k in t2.predict(tab2.X)])) if len(tab2) else {}
            z = t3.positive_proba(tab3.X) >= 0.5 if len(tab3) else np.zeros(0, bool)
            noisy = {(f, a) for f, a, q in zip(tab3.meta["fid"].tolist(), tab3.meta["ip"].tolist(),
                                               z.tolist()) if q} if len(tab3) else set()
            pred_noise[key] = [[s in noisy for s in ri.site] for ri in infos[key]]
        rem_err[seed] = {c: removal_errors(infos, by_cfg[c], pred_noise) for c in configs}
        per_seed[seed] = {}
        for ci, cell in enumerate(cells):
            if cell["removal"] == "oracle" and cell["naming"] == "oracle":
                if ci not in oracle_only:
                    oracle_only[ci] = evaluate(cell, oracle_names, oracle_noise)
                per_seed[seed][ci] = oracle_only[ci]
                continue
            per_seed[seed][ci] = evaluate(
                cell, pred_names if cell["naming"] == "pred" else oracle_names,
                pred_noise if cell["removal"] == "pred" else oracle_noise)
            print(f"[e3] {args.visibility} seed={seed} {cell}: " + " ".join(
                f"{c}={v[0]:.3f}/{v[1]:.3f}" for c, v in per_seed[seed][ci].items()), flush=True)
        for ci, cell in enumerate(cells):
            if ci in oracle_only and seed == seeds[0]:
                print(f"[e3] {args.visibility} {cell}: " + " ".join(
                    f"{c}={v[0]:.3f}/{v[1]:.3f}" for c, v in oracle_only[ci].items()), flush=True)

    groups = configs + ["all"]
    res: dict = {"level": args.visibility, "configs": configs, "window": window, "stride": stride,
                 "seeds": seeds, "target": "docs/03 (chain_target)", "n_windows_nonempty":
                 {c: int((cfg_of == c).sum()) for c in configs} | {"all": len(wins)},
                 "t1_target_vs_chain_target_edit_similarity":
                 {c: mean_std(v)[0] for c, v in t1_vs.items()},
                 "cells": [], "attribution": {}}
    for ci, cell in enumerate(cells):
        res["cells"].append({**cell, "scores": {g: {
            "edit": mean_std([per_seed[s][ci][g][0] for s in seeds]),
            "mnemonic": mean_std([per_seed[s][ci][g][1] for s in seeds])} for g in groups}})
    idx = {tuple(c[s] for s in STAGES): ci for ci, c in enumerate(cells)}
    for g in groups:
        res["attribution"][g] = {}
        for mi, metric in enumerate(("edit", "mnemonic")):
            sh, ko, ki = {s: [] for s in STAGES}, {s: [] for s in STAGES}, {s: [] for s in STAGES}
            for seed in seeds:
                v = {}
                for on_bits in product((0, 1), repeat=len(STAGES)):
                    on = frozenset(s for s, b in zip(STAGES, on_bits) if b)
                    key = tuple(OPTIONS[s][1] if s in on else OPTIONS[s][0] for s in STAGES)
                    v[on] = per_seed[seed][idx[key]][g][mi]
                full = frozenset(STAGES)
                for s, x in shapley(v).items():
                    sh[s].append(x)
                for s in STAGES:
                    ko[s].append(v[full] - v[full - {s}])
                    ki[s].append(v[frozenset({s})] - v[frozenset()])
            res["attribution"][g][metric] = {
                "shapley": {s: mean_std(x) for s, x in sh.items()},
                "knock_out": {s: mean_std(x) for s, x in ko.items()},
                "knock_in": {s: mean_std(x) for s, x in ki.items()}}
    res["operand_errors"] = operand_errors(infos, by_cfg, oracle_names)
    res["removal_errors"] = {}
    for c in configs:
        e0 = rem_err[seeds[0]][c]
        res["removal_errors"][c] = {"n_signal": e0["n_signal"], "n_noise": e0["n_noise"]}
        for k in ("signal_removed", "noise_kept_rate", "noise_kept_per_signal"):
            res["removal_errors"][c][k] = mean_std([rem_err[s][c][k] for s in seeds])
        for k in ("removed_by_origin", "kept_by_origin_per_signal"):
            kinds = sorted({o for s in seeds for o in rem_err[s][c][k]})
            res["removal_errors"][c][k] = {o: mean_std([rem_err[s][c][k].get(o, 0.0) for s in seeds])
                                           for o in kinds}
    suffix = f"_{args.tag}" if args.tag else ""
    write_json(Path(args.results_dir) / "analysis" / f"attack_chain_{args.visibility}{suffix}.json", res)


if __name__ == "__main__":
    main()
