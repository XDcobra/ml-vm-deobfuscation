"""E2 (ADR-035): does an attacker who holds several builds of the same program find the inserted code
by aligning their traces?

Every build of a program executes the same original computation on the same input; the inserted
code is redrawn per build seed. For each run (program, config, input) the traces of k builds
(seed indices 0..k-1) are aligned pairwise with a longest common subsequence over per-step tokens
that do not depend on the opcode permutation:

* L1: instruction length + operand bytes
* L2: + stack-depth change
* L3: + pushed value

Jump operands are relative deltas and change whenever the layout between source and target changes,
so for jumps (the only 3-byte instructions; the length is visible at every level) the operand is
replaced by the taken/not-taken outcome (design revision R1 in docs/11; ``--tokens raw`` keeps the
operand, as in the first run).

A step's *match score* is the fraction of the other k-1 builds whose alignment contains it; a site
(function, ip) gets the mean over its executions in all inputs. Attacks scored on the builds of
seed indices 0 and 1 (present for every k, so all k are scored on the same builds):

* unsupervised: site is inserted <=> 1 - score >= tau, tau fitted on the validation programs; also
  the threshold-free ROC-AUC and average precision of 1 - score;
* supervised: the T3 random forest at the same capability level, with and without the score as an
  extra feature (seeds 1-3, threshold on validation);
* oracle deflattening (flattened configs, unsupervised, ``is_dummy`` only): the steps of dispatcher
  blocks (labels, ``cfg_observed`` role) are removed before the alignment and dispatcher sites are
  predicted as not inserted -- an upper bound for an attacker who first deflattens (ADR-031).

Both T3 labels are scored: ``is_dummy`` (dead code) and ``is_noise`` (no original counterpart),
each with its prevalence and the all-positive F1 (= 2p / (1 + p)) of the test sites. Labels define
the experiment and the oracle arm only.

    PYTHONPATH=. python -m ml.analysis.cross_build --dataset dataset_ladder --workers 3

Writes ``<results-dir>/analysis/cross_build.json`` (``cross_build_raw_tokens.json`` with
``--tokens raw``).
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rapidfuzz.distance import LCSseq
from sklearn.metrics import roc_auc_score

from ml.data import behavior as bh
from ml.data import visibility
from ml.data.behavior import build_behavior
from ml.data.features import FeatureTable, extract
from ml.data.loader import SPLITS, Build, Dataset, assert_disjoint_programs
from ml.eval.metrics import best_f1_threshold, classification_metrics, mean_std, pr_auc
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

LEVELS = ("L1", "L2", "L3")
KS = (2, 3, 5)           # k = 1 is the single-build baseline (rf_base)
EVAL_SEEDS = (0, 1)      # seed indices scored for every k
SEEDS = (1, 2, 3)
LABELS = ("is_dummy", "is_noise")
JUMP_LEN = 3             # VM_GOTO / VM_BRT / VM_BRF (Rel16) are the only 3-byte instructions
_ds: Dataset | None = None
_token_mode = "nojump"


def tokens(r, level: str, mode: str = "nojump") -> list[int]:
    """Permutation-independent token per step of one run (behaviour computed at L3)."""
    opnd = r.opnd.astype(np.int64).copy()
    if mode == "nojump":
        jmp = r.length == JUMP_LEN
        opnd[jmp] = r.X[jmp, bh.IDX["taken"]].astype(np.int64)
    parts = [r.length.astype(np.int64), opnd]
    if level in ("L2", "L3"):
        parts.append(np.round(r.X[:, bh.IDX["dsp"]]).astype(np.int64))
    if level == "L3":
        v = np.where(np.isfinite(r.pushed), np.round(r.pushed * 1e6), -9e15).astype(np.int64)
        parts.append(v)
    h = np.zeros(len(r), np.uint64)
    for p in parts:                                   # order-dependent 64-bit mix
        h = (h * np.uint64(1_000_003)) ^ p.astype(np.uint64)
    return h.tolist()


def matched(a: list[int], b: list[int]) -> tuple[np.ndarray, np.ndarray]:
    ma, mb = np.zeros(len(a), bool), np.zeros(len(b), bool)
    for op in LCSseq.opcodes(a, b):
        if op.tag == "equal":
            ma[op.src_start:op.src_end] = True
            mb[op.dest_start:op.dest_end] = True
    return ma, mb


def dispatcher_sites(build: Build) -> set[tuple[int, int]]:
    """(fid, ip) of the instructions in dispatcher blocks -- labels, oracle arm only."""
    out = set()
    for f in build.labels.functions:
        roles = {b["block_id"]: b["role"] for b in f.cfg_observed}
        for ins in f.instructions:
            if roles.get(ins.get("obs_block")) == "dispatcher":
                out.add((f.func_id, ins["byte_offset"]))
    return out


def _init(root: str, mode: str) -> None:
    global _ds, _token_mode
    visibility.set_level("L3")
    _ds = Dataset(root)
    _token_mode = mode


def program_scores(job: tuple[str, str, bool]) -> dict:
    """Site scores {(arm, level, k, build key): {(fid, ip): score}} for one (config, program)."""
    config, program, flattened = job
    builds = {b.seed: b for b in _ds._builds if b.config == config and b.program == program}
    seeds = sorted(builds)[:max(KS)]
    beh = {s: build_behavior(builds[s], CACHE_DIR, _ds.content_hash) for s in seeds}
    n_runs = min(len(beh[s].runs) for s in seeds)
    arms = {"trace": None}
    if flattened:
        arms["deflat"] = {s: dispatcher_sites(builds[s]) for s in seeds}
    out = {}
    for arm, disp in arms.items():
        keep = {s: [np.ones(len(beh[s].runs[i]), bool) if disp is None else
                    np.array([(f, a) not in disp[s] for f, a in
                              zip(beh[s].runs[i].fid.tolist(), beh[s].runs[i].ip.tolist())], bool)
                    for i in range(n_runs)] for s in seeds}
        for level in LEVELS:
            # per seed, per run: matched flags (on the kept steps) against every other seed
            flags = {s: [dict() for _ in range(n_runs)] for s in seeds}
            for i in range(n_runs):
                tok = {s: np.array(tokens(beh[s].runs[i], level, _token_mode), dtype=np.uint64)
                       [keep[s][i]].tolist() for s in seeds}
                for s, t in combinations(seeds, 2):
                    if s not in EVAL_SEEDS and t not in EVAL_SEEDS:
                        continue                      # pair never used by a scored build
                    ma, mb = matched(tok[s], tok[t])
                    flags[s][i][t], flags[t][i][s] = ma, mb
            for k in KS:
                for s in EVAL_SEEDS:
                    others = [t for t in seeds[:k] if t != s]
                    tot, cnt = {}, {}
                    for i in range(n_runs):
                        r = beh[s].runs[i]
                        sc = np.ones(len(r))          # dispatcher steps (oracle arm): original-like
                        sc[keep[s][i]] = np.mean([flags[s][i][t] for t in others], axis=0)
                        for f, a, v in zip(r.fid.tolist(), r.ip.tolist(), sc.tolist()):
                            tot[f, a] = tot.get((f, a), 0.0) + v
                            cnt[f, a] = cnt.get((f, a), 0) + 1
                    out[arm, level, k, builds[s].key] = {key: tot[key] / cnt[key] for key in tot}
    return out


def add_score(t: FeatureTable, scores: dict, arm: str, level: str, k: int) -> np.ndarray:
    col = np.full(len(t), np.nan)
    for j, (b, f, a) in enumerate(zip(t.meta["build"], t.meta["fid"], t.meta["ip"])):
        col[j] = scores.get((arm, level, k, b), {}).get((int(f), int(a)), np.nan)
    return col


def unsupervised(y_val, col_val, y_test, col_test) -> dict:
    """Inserted <=> 1 - match score >= tau (tau on validation); threshold-free AUCs on test."""
    sv, st = 1.0 - np.nan_to_num(col_val, nan=0.0), 1.0 - np.nan_to_num(col_test, nan=0.0)
    thr = best_f1_threshold(y_val, sv)
    m = classification_metrics(y_test, (st >= thr).astype(int), labels=[0, 1])
    auc = float(roc_auc_score(y_test, st)) if 0 < y_test.sum() < len(y_test) else float("nan")
    return {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "tau": thr,
            "roc_auc": auc, "avg_precision": pr_auc(y_test, st)}


def rf_f1(X: dict, y: dict, hp: dict, n_jobs: int) -> list[float]:
    out = []
    for seed in SEEDS:
        set_seed(seed)
        m = ClassicalModel("random_forest", seed=seed, balance=True, n_jobs=n_jobs, **hp)
        m.fit(X["train"], y["train"], X["val"], y["val"])
        th = best_f1_threshold(y["val"], m.positive_proba(X["val"]))
        p = (m.positive_proba(X["test"]) >= th).astype(int)
        out.append(classification_metrics(y["test"], p, labels=[0, 1])["f1"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--configs", default="junk,full,full_extended")
    ap.add_argument("--tokens", choices=("nojump", "raw"), default="nojump")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    visibility.set_level("L3")
    ds = Dataset(args.dataset)
    configs = args.configs.split(",")
    passes = {c: ds.manifest["configs"][c]["passes"] for c in configs}
    jobs = sorted({(b.config, b.program, "flatten" in passes[b.config])
                   for b in ds._builds if b.config in configs})
    scores: dict = {}
    with Pool(args.workers, initializer=_init, initargs=(args.dataset, args.tokens)) as pool:
        for n, part in enumerate(pool.imap_unordered(program_scores, jobs), 1):
            scores.update(part)
            if n % 12 == 0 or n == len(jobs):
                print(f"[e2] aligned {n}/{len(jobs)}", flush=True)
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    res: dict = {"token_design": args.tokens, "eval_seed_indices": list(EVAL_SEEDS),
                 "ks": list(KS), "seeds": list(SEEDS), "dataset_hash": ds.content_hash,
                 "results": {}}
    for level in LEVELS:
        visibility.set_level(level)
        lds = Dataset(args.dataset)
        for config in configs:
            b = {s: [x for x in lds.builds(s, [config]) if x.seed in EVAL_SEEDS] for s in SPLITS}
            assert_disjoint_programs(b["train"], b["val"], b["test"])
            tab = {s: extract(bs, "t3", CACHE_DIR, lds.content_hash) for s, bs in b.items()}
            arms = ["trace"] + (["deflat"] if "flatten" in passes[config] else [])
            cols = {(arm, k): {s: add_score(t, scores, arm, level, k) for s, t in tab.items()}
                    for arm in arms for k in KS}
            cell: dict = {"n_test_sites": len(tab["test"]), "labels": {}, "per_program": {}}
            # per test program, k = max: ROC-AUC (is_dummy) and mean match per site class
            tt, col = tab["test"], cols["trace", max(KS)]["test"]
            prog = np.array([str(x).split("/")[0] for x in tt.meta["build"]])
            yd, yn = tt.y["is_dummy"].astype(bool), tt.y["is_noise"].astype(bool)
            for pg in sorted(set(prog)):
                m = prog == pg
                cls = {"dummy": m & yd, "original": m & ~yn, "other_inserted": m & yn & ~yd}
                cell["per_program"][pg] = {
                    "n_sites": int(m.sum()), "dummy_prevalence": float(yd[m].mean()),
                    "roc_auc_is_dummy": (float(roc_auc_score(yd[m], 1.0 - np.nan_to_num(col[m])))
                                         if 0 < yd[m].sum() < m.sum() else float("nan")),
                    "mean_match": {c: (float(np.nanmean(col[v])) if v.any() else float("nan"))
                                   for c, v in cls.items()},
                    "n": {c: int(v.sum()) for c, v in cls.items()}}
            done: dict = {}
            for lab in LABELS:
                y = {s: t.y[lab] for s, t in tab.items()}
                same = next((o for o in done if all(np.array_equal(y[s], tab[s].y[o])
                                                    for s in SPLITS)), None)
                if same is not None:                  # junk: is_noise == is_dummy
                    cell["labels"][lab] = {**cell["labels"][same], "same_as": same}
                    continue
                p = float(np.mean(y["test"]))
                ent: dict = {"prevalence": p, "all_positive_f1": 2 * p / (1 + p)}
                base = rf_f1({s: t.X for s, t in tab.items()}, y, hp, args.workers)
                ent["rf_base"], ent["rf_base_values"] = mean_std(base), base
                for k in KS:
                    col = cols["trace", k]
                    rf = rf_f1({s: np.c_[t.X, np.nan_to_num(col[s], nan=0.0)]
                                for s, t in tab.items()}, y, hp, args.workers)
                    e = {"unsupervised": unsupervised(y["val"], col["val"], y["test"], col["test"]),
                         "rf_with_alignment": mean_std(rf), "rf_values": rf,
                         "mean_match_score": {
                             "inserted": float(np.nanmean(col["test"][y["test"] == 1])),
                             "other": float(np.nanmean(col["test"][y["test"] == 0]))}}
                    if "deflat" in arms and lab == "is_dummy":
                        cd = cols["deflat", k]
                        e["unsupervised_oracle_deflat"] = unsupervised(y["val"], cd["val"],
                                                                       y["test"], cd["test"])
                    ent[str(k)] = e
                    u = e["unsupervised"]
                    print(f"[e2] {level} {config} {lab} k={k}: prev {p:.3f} allpos "
                          f"{ent['all_positive_f1']:.3f} unsup F1 {u['f1']:.3f} AUC "
                          f"{u['roc_auc']:.3f} AP {u['avg_precision']:.3f} rf "
                          f"{ent['rf_base'][0]:.3f}->{e['rf_with_alignment'][0]:.3f}"
                          + (f" deflat F1 {e['unsupervised_oracle_deflat']['f1']:.3f}"
                             if "unsupervised_oracle_deflat" in e else ""), flush=True)
                cell["labels"][lab] = ent
                done[lab] = True
            res["results"].setdefault(level, {})[config] = cell
    name = "cross_build.json" if args.tokens == "nojump" else "cross_build_raw_tokens.json"
    write_json(Path(args.results_dir) / "analysis" / name, res)


if __name__ == "__main__":
    main()
