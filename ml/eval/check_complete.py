"""Completeness gate: every (task, model, config, seed) the study promises must have a result.

    python -m ml.eval.check_complete --results-dir ml/results [--dataset dataset/]

Expectations are derived from the configuration grid, not from what happens to exist, so a
silently skipped or killed run shows up as missing. Exit code 1 if anything is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ml.utils.config import has_pass

# Mirror of the grid in minivm/tools/datagen/backend.go (checked against the dataset if given).
GRID = [
    "plain", "junk", "opaque", "flatten", "encode", "permute",
    "shuffle", "subst", "noise", "transpose", "bogus",
    "junk+opaque", "junk+opaque+flatten", "junk+opaque+flatten+encode", "full",
    "junk+permute", "opaque+permute", "flatten+permute", "encode+permute",
    "shuffle+permute", "subst+permute", "transpose+permute",
    "junk+flatten", "junk+encode", "junk+opaque+encode", "junk+flatten+encode",
    "junk+bogus", "junk+noise", "junk+bogus+noise", "flatten@chain", "full@chain",
    "full_extended",
]
T1_CONFIGS = ["plain", "permute", "junk", "junk+opaque", "flatten", "junk+opaque+flatten",
              "junk+opaque+flatten+encode", "full", "flatten@chain", "full@chain"]
SEEDS = (1, 2, 3)
LOFO_FOLDS = 8
CAPABILITY_LEVELS = ("L0", "L1", "L2", "L3", "L3-raw", "L3-stackvals", "L3-locals")
T2_SINGLE_PASS = ("junk+permute", "opaque+permute", "flatten+permute", "encode+permute",
                  "shuffle+permute", "subst+permute", "transpose+permute")   # ADR-034
NATIVE_BUILDS = 16       # 4 test programs x plain/permute/full/full_extended (ADR-033)


def expectations() -> dict[str, list[tuple[str, str, str, str, int]]]:
    """group -> [(subdir, task, model, config, seed)]"""
    t2 = [c for c in GRID if has_pass(c, "P")]
    t3 = [c for c in GRID if has_pass(c, "J")]
    gnn = [c for c in GRID if has_pass(c, "F")]   # graphs exist only for flattened functions
    ex: dict[str, list] = {}
    ex["t2_classical"] = (
        [("t2_classical", "t2_opcode", m, c, 0) for c in t2
         for m in ("baseline_majority", "baseline_random", "baseline_frequency_rank")]
        + [("t2_classical", "t2_opcode", m + v, c, s) for c in t2 for s in SEEDS
           for m in ("logistic_regression", "random_forest", "xgboost") for v in ("", "_noprobes")])
    ex["t2_neural"] = [("t2_neural", "t2_opcode", a, c, s) for c in t2 for s in SEEDS
                       for a in ("lstm", "transformer", "cnn")]
    ex["t3_classical"] = (
        [("t3_classical", "t3_dummy", m, c, 0) for c in t3
         for m in ("baseline_all_negative", "baseline_random", "baseline_dataflow_rule",
                   "isolation_forest")]
        + [("t3_classical", "t3_dummy", m + v, c, s) for c in t3 for s in SEEDS
           for m in ("logistic_regression", "random_forest", "xgboost") for v in ("", "_nodataflow")])
    ex["t3_neural"] = [("t3_neural", "t3_dummy", a, c, s) for c in t3 for s in SEEDS
                       for a in ("lstm", "transformer")]
    ex["t1_classical"] = (
        [("t1_classical", "t1_trace2ir", "baseline_identity", c, 0) for c in T1_CONFIGS + ["all"]]
        + [("t1_classical", "t1_trace2ir", "pipeline_t2t3", c, s) for c in T1_CONFIGS + ["all"]
           for s in SEEDS])
    ex["t1_neural"] = [("t1_neural", "t1_trace2ir", a, c, s) for c in T1_CONFIGS + ["all"]
                       for s in SEEDS for a in ("transformer", "lstm")]
    ex["gnn"] = (
        [("gnn", "gnn_cfg", f"baseline_{b}_{src}", c, 0) for c in gnn + ["all"]
         for b in ("majority", "random") for src in ("labels", "trace")]
        + [("gnn", "gnn_cfg", f"{a}_{src}", c, s) for c in gnn + ["all"] for s in SEEDS
           for a in ("graphsage", "gcn", "gat") for src in ("labels", "trace")])
    ex["lofo"] = [(f"lofo/fold={k}", task, m, c, 1) for k in range(LOFO_FOLDS)
                  for task, cfgs, models in (
                      ("t2_opcode", ("permute", "full"), ("logistic_regression", "random_forest",
                                                          "xgboost")),
                      ("t3_dummy", ("junk", "full"), ("logistic_regression", "random_forest",
                                                       "xgboost")))
                  for c in cfgs for m in models]
    # attacker capability levels (ADR-032): matched classical runs on the anchor configs
    ex["capability"] = [
        (f"capability/{lv}/{grp}", task, m, c, s)
        for lv in CAPABILITY_LEVELS
        for grp, task, cfgs, base, models, var in (
            ("t2_classical", "t2_opcode", ("permute", "full", "full_extended"),
             ("baseline_majority", "baseline_random", "baseline_frequency_rank"),
             ("logistic_regression", "random_forest", "xgboost"), "_noprobes"),
            ("t3_classical", "t3_dummy", ("junk", "full", "full_extended"),
             ("baseline_all_negative", "baseline_random", "baseline_dataflow_rule", "isolation_forest"),
             ("logistic_regression", "random_forest", "xgboost"), "_nodataflow"))
        for c in cfgs
        for m, s in [(b_, 0) for b_ in base] + [(m_ + v, s_) for m_ in models for v in ("", var)
                                               for s_ in SEEDS]]
    ex["capability_neural"] = [
        (f"capability/{lv}/{grp}", task, "transformer", c, s)
        for lv in ("L0", "L1", "L2", "L3")
        for grp, task, cfgs in (("t2_neural", "t2_opcode", ("permute", "full", "full_extended")),
                                ("t3_neural", "t3_dummy", ("junk", "full", "full_extended")))
        for c in cfgs for s in SEEDS]
    return ex


# Defender-oriented experiments E1-E8 (ADR-035, docs/11): file -> check of its content. Each
# check returns the list of missing parts; seeds are the three training seeds of every arm.
E1_FOLDS = {"t2": {"opaque+permute": 3, "encode+permute": 2}, "t3": {"junk+opaque": 3, "junk+bogus": 3}}
CHAIN_CONFIGS = ("permute", "junk", "full", "full_extended")


def _seeds_ok(arm: dict) -> bool:
    return len(arm.get("values") or []) == len(SEEDS)


def _check_holdout(d: dict, arms=("seen", "unseen", "reference")) -> list[str]:
    miss = []
    for task, cfgs in E1_FOLDS.items():
        for cfg, n in cfgs.items():
            folds = ((d.get(task) or {}).get(cfg) or {}).get("folds") or {}
            for k in range(n):
                fo = folds.get(str(k))
                if not fo or not all(a in fo and _seeds_ok(fo[a]) for a in arms):
                    miss.append(f"{task}/{cfg}/fold {k}")
    return miss


def _check_novel(d: dict) -> list[str]:
    return [f"{t}/{a}" for t in ("t2", "t3") for a in ("unseen", "seen_mix", "reference")
            if not _seeds_ok((d.get(t) or {}).get(a) or {})]


def _check_cross(d: dict) -> list[str]:
    res = d.get("results") or {}
    return [f"{lv}/{c}/k={k}" for lv in ("L1", "L2", "L3") for c in ("junk", "full", "full_extended")
            for k in ("2", "3", "5")
            if len((((res.get(lv) or {}).get(c) or {}).get("labels", {}).get("is_dummy", {}).get(k, {})
                    .get("rf_values")) or []) != len(SEEDS)]


def _check_chain(d: dict) -> list[str]:
    miss = [] if len(d.get("cells") or []) == 16 else ["16 cells"]
    if sorted(d.get("seeds") or []) != list(SEEDS):
        miss.append("seeds")
    return miss + [c for c in CHAIN_CONFIGS if c not in (d.get("attribution") or {})]


def _check_heuristics(d: dict) -> list[str]:
    return [k for k in ("h2", "h3", "h3_v1", "h3_val", "h4", "op_identity", "rf_merged") if not d.get(k)]


def _check_interactions(d: dict) -> list[str]:
    return [k for k in ("t2/random_forest", "t2/transformer", "t3/random_forest", "t3/transformer")
            if not (d.get(k) or {}).get("full_additivity")]


# E6-E8 (ADR-035/038): native recovery of the VM state, insertion intensity, weaker attackers.
E6_RUNS = 384                       # 2 binaries x 4 programs x 4 configs x 12 inputs
DOSE_VALUES = {"opaque+permute:opaque_prob": (0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
               "encode+permute:encode_prob": (0.0, 0.25, 0.5, 1.0),
               "junk+permute:junk_density": (0.0, 0.1, 0.3, 0.5, 0.8),
               "junk:junk_density": (0.1, 0.3, 0.5, 0.8),
               "junk+opaque:opaque_prob": (0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
               "junk+bogus:bogus_density": (0.0, 0.02, 0.08, 0.2)}
WEAK_TASKS = ("t2/permute", "t2/full", "t3/junk", "t3/full")


def _check_e6_full(d: dict) -> list[str]:
    miss = [] if len(d.get("runs") or []) == E6_RUNS else [f"{E6_RUNS} runs"]
    return miss + [k for k in ("leak/all", "hard/all") if k not in (d.get("per_config") or {})]


def _check_e6_e2e(d: dict) -> list[str]:
    cfgs = d.get("configs") or {}
    need = {"permute": ("t2",), "full": ("t2", "t3"), "full_extended": ("t2", "t3")}
    return [f"{c}/{t}" for c, ts in need.items() for t in ts
            if not all(b in ((cfgs.get(c) or {}).get(t) or {}) for b in ("leak", "hard"))]


def _check_dose(series: dict, seeds_of) -> list[str]:
    miss = []
    for name, doses in DOSE_VALUES.items():
        rows = {r["value"]: r for r in (series.get(name) or {}).get("rows") or []}
        miss += [f"{name}@{v}" for v in doses if v not in rows or len(seeds_of(rows[v]) or []) != len(SEEDS)]
    return miss


def _check_weak(d: dict) -> list[str]:
    miss = [c for c in ("permute", "full") if c not in (d.get("clustering") or {})]
    for t in WEAK_TASKS:
        pr = (d.get("programs") or {}).get(t) or {}
        miss += [f"programs {t}/{n}" for n in ("2", "4", "8", "16")
                 if len((pr.get(n) or {}).get("per_draw") or []) != 10]
        inp = (d.get("inputs") or {}).get(t) or {}
        miss += [f"inputs {t}/{a}/{n}" for a in ("mismatched", "matched") for n in ("1", "3", "6", "12")
                 if n not in (inp.get(a) or {})]
        tr = (d.get("truncation") or {}).get(t) or {}
        miss += [f"truncation {t}/{f}" for f in ("0.1", "0.3", "1.0") if f not in tr]
    return miss


def _check_uncertainty(d: dict) -> list[str]:
    exp = {"t2": ("permute", "full", "full_extended"), "t3": ("junk", "full", "full_extended")}
    miss = []
    for t, cs in exp.items():
        r = (d.get("tasks") or {}).get(t) or {}
        miss += [f"{t}/{c}" for c in cs if len(((r.get("configs") or {}).get(c) or {}).get("per_seed") or []) != 3]
        miss += [f"{t} contrasts" for _ in [0] if len(r.get("contrasts") or {}) != 2]
    return miss


def _check_reference(d: dict) -> list[str]:
    keys = ("t2/permute", "t2/full", "t2/full_extended", "t3/junk", "t3/full", "t3/full_extended")
    a = d.get("analysts") or {}
    miss = [f"{r}/{k}" for r in ("R1", "R2", "R3", "R4") for k in keys if k not in (a.get(r) or {})]
    miss += [f"R3/{k} draws" for k in keys if len(((a.get("R3") or {}).get(k) or {}).get("programs_per_draw") or []) != 10]
    return miss


DEFENDER_FILES = {
    "template_holdout_L0.json": lambda d: _check_holdout(d),
    "template_holdout_L3.json": lambda d: _check_holdout(d),
    "template_holdout_neural.json": lambda d: _check_holdout(d["L0"]) + _check_holdout(d["L3"]),
    "novel_family_L0.json": _check_novel,
    "novel_family_L3.json": _check_novel,
    "novel_family_h4.json": lambda d: [r for r in ("L0:varying", "L0:varying+forward", "L2:pops")
                                       if r not in (d.get("h4") or {})],
    "cross_build.json": _check_cross,
    "attack_chain_L0.json": _check_chain,
    "attack_chain_L2.json": _check_chain,
    "attack_chain_L3.json": _check_chain,
    "heuristics.json": _check_heuristics,
    "interactions.json": _check_interactions,
    "native_stack_e6_full.json": _check_e6_full,
    "native_stack_e6_e2e.json": _check_e6_e2e,
    "dose_L0.json": lambda d: _check_dose(d["series"], lambda r: r.get("values")),
    "dose_L3.json": lambda d: _check_dose(d["series"], lambda r: r.get("values")),
    "dose_neural.json": lambda d: (_check_dose(d["levels"]["L0"]["series"], lambda r: r["views"].get("values"))
                                   + _check_dose(d["levels"]["L3"]["series"], lambda r: r["views"].get("values"))),
    "weak_attacker_L0.json": _check_weak,
    "weak_attacker_L3.json": _check_weak,
    "uncertainty_L3.json": _check_uncertainty,
    "reference_analysts.json": _check_reference,
}


def check_defender(analysis: Path) -> int:
    """Presence and completeness of the E1-E11 result files; returns the number of incomplete files."""
    bad = 0
    for fname, check in DEFENDER_FILES.items():
        p = analysis / fname
        if not p.exists():
            miss = ["file"]
        else:
            try:
                miss = check(json.loads(p.read_text(encoding="utf-8")))
            except (KeyError, TypeError, ValueError) as exc:
                miss = [f"unreadable ({exc.__class__.__name__})"]
        bad += bool(miss)
        print(f"analysis/{fname:30s} {'complete' if not miss else 'MISSING ' + ', '.join(miss)}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--groups", default=None, help="comma-separated subset of groups")
    args = ap.parse_args()
    root = Path(args.results_dir)
    if args.dataset:
        present = sorted(p.name for p in (Path(args.dataset) / "data" / "gcd").iterdir())
        if sorted(GRID) != present:
            sys.exit(f"GRID differs from dataset configs: {sorted(set(GRID) ^ set(present))}")
    groups = set(args.groups.split(",")) if args.groups else None
    total_missing = 0
    for group, rows in expectations().items():
        if groups and group not in groups:
            continue
        missing = [r for r in rows
                   if not (root / r[0] / r[1] / r[2] / r[3] / f"seed={r[4]}" / "metrics.json").exists()]
        total_missing += len(missing)
        status = "complete" if not missing else f"MISSING {len(missing)}"
        print(f"{group:14s} {len(rows) - len(missing):5d}/{len(rows):<5d} {status}")
        by_cfg: dict[str, int] = {}
        for r in missing:
            by_cfg[r[3]] = by_cfg.get(r[3], 0) + 1
        for c, n in sorted(by_cfg.items()):
            print(f"    {c}: {n} missing")
    for f in ("t3_fp_origin.json", "transfer_t2.json", "transfer_t3.json", "overhead.json",
              "deflatten.json", "dataset.json"):
        ok = (root / "analysis" / f).exists()
        total_missing += not ok
        print(f"analysis/{f:22s} {'present' if ok else 'MISSING'}")
    # E9 (docs/11 revision 5, ADR-043): both splits, all nine configs, revision-5 attacker and measures
    for fn in ("functional_L3.json", "functional_L3_val.json"):
        fp = root / "analysis" / fn
        ok = fp.exists()
        if ok:
            d = json.loads(fp.read_text())
            cfgs = d.get("configs", {})
            ok = (len(cfgs) == 9 and d.get("repair", {}).get("spans") is True
                  and all("inserted_share_of_kept" in c["tradeoff"]["verify"]["heldout"] for c in cfgs.values()))
        total_missing += not ok
        print(f"analysis/{fn:30s} {'complete (revision 5)' if ok else 'MISSING or pre-revision-5'}")
    # E9 revision 6 (ADR-044): the repair-budget curve on the four encode/flatten configurations
    want_seeds = {"junk+opaque+flatten": [1, 2, 3], "junk+opaque+flatten+encode": [1, 2, 3],
                  "full": [1], "full_extended": [1]}
    for fn in ("functional_budget_L3.json", "functional_budget_L3_val.json"):
        fp = root / "analysis" / fn
        ok = fp.exists()
        if ok:
            d = json.loads(fp.read_text())
            cfgs = d.get("configs", {})
            ok = (d.get("caps") == [400, 800, 1600, 3200] and set(cfgs) == set(want_seeds)
                  and all(cfgs[c]["seeds"] == s and cfgs[c]["n_builds"] == 20 for c, s in want_seeds.items())
                  and d.get("attacker", {}).get("repair_spans") is True)
        total_missing += not ok
        print(f"analysis/{fn:30s} {'complete (revision 6)' if ok else 'MISSING or incomplete'}")
    # E9 revision 7 (ADR-045): the verifying attacker on the budget curve
    for fn in ("functional_budget_L3_verify.json", "functional_budget_L3_val_verify.json"):
        fp = root / "analysis" / fn
        ok = fp.exists()
        if ok:
            d = json.loads(fp.read_text())
            cfgs = d.get("configs", {})
            ok = (d.get("verify_points") == ["400:200", "1600:800", "3200:1600"]
                  and set(cfgs) == {"junk+opaque+flatten", "junk+opaque+flatten+encode"}
                  and all(c["seeds"] == [1, 2, 3] and c["n_builds"] == 20 and "verify_curve" in c
                          for c in cfgs.values()))
        total_missing += not ok
        print(f"analysis/{fn:36s} {'complete (revision 7)' if ok else 'MISSING or incomplete'}")
    # E9 revision 8 (ADR-046): the verifying attacker with pruner stage 4 (dead-store elimination)
    for fn in ("functional_budget_L3_dse.json", "functional_budget_L3_val_dse.json"):
        fp = root / "analysis" / fn
        ok = fp.exists()
        if ok:
            d = json.loads(fp.read_text())
            cfgs = d.get("configs", {})
            ok = (d.get("verify_points") == ["400:200", "1600:800", "3200:1600"] and d.get("prune_dse") is True
                  and set(cfgs) == {"junk+opaque+flatten", "junk+opaque+flatten+encode"}
                  and all(c["seeds"] == [1, 2, 3] and c["n_builds"] == 20 and "verify_dse_curve" in c
                          for c in cfgs.values()))
        total_missing += not ok
        print(f"analysis/{fn:36s} {'complete (revision 8)' if ok else 'MISSING or incomplete'}")
    # deflatten must hold every trace GNN for every seed (the default --models is graphsage_trace only)
    dfl = root / "analysis" / "deflatten.json"
    if dfl.exists():
        d = json.loads(dfl.read_text())
        want = [f"{m}/seed={s}" for m in ("graphsage_trace", "gat_trace", "gcn_trace") for s in SEEDS]
        gaps = sorted({k.split("/")[0] for c in d.values() for k in want if k not in c})
        total_missing += bool(gaps)
        if gaps:
            print(f"analysis/deflatten.json         MISSING models {','.join(gaps)}")
    for c in T2_SINGLE_PASS:
        n = len(list((root / "capability/L0/t2_classical/t2_opcode/random_forest" / c).glob("seed=*/metrics.json")))
        total_missing += n != len(SEEDS)
        if n != len(SEEDS):
            print(f"capability/L0 T2 {c}: {n}/{len(SEEDS)} random forest seeds")
    mech = root / "analysis" / "t2_mechanism.json"
    total_missing += not mech.exists()
    print(f"analysis/t2_mechanism.json      {'present' if mech.exists() else 'MISSING'}")
    nat = root / "analysis" / "native_pilot.json"
    n_builds = len(json.loads(nat.read_text())["builds"]) if nat.exists() else 0
    total_missing += n_builds != NATIVE_BUILDS
    print(f"analysis/native_pilot.json      {n_builds}/{NATIVE_BUILDS} builds")
    total_missing += check_defender(root / "analysis")
    sys.exit(1 if total_missing else 0)


if __name__ == "__main__":
    main()
