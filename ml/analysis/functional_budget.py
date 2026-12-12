"""E9 revision 6: repair-budget curve of the functional-recovery attacker (docs/11, E9).

The revision-5 run showed that clean-correct of the verifying attacker equals the share of repairs
that verified, and that almost every repair on the encode configurations that did not verify was cut
off at the 400-rebuild cap (independent review, 2026-12-08). Whether a pass *denies* a clean
function or only *raises the cost* of separating it therefore depends on the cap. This module runs
the same label-free repair arm (T3 at 0.5 with span decisions, fixpoint repair, T2 names) once with
the largest cap and records the state after each smaller cap (``repair(..., snaps=...)``, equal to a
run truncated there), then scores every cap like the revision-5 repair arm, per reconstruction.

    python -m ml.analysis.functional_budget --dataset dataset_v2 --split test \
        --configs junk+opaque+flatten,junk+opaque+flatten+encode --seeds 1,2,3 [--shard k/n]
    python -m ml.analysis.functional_budget ... --merge-shards config=n,...
    -> ml/results/analysis/functional_budget_L3{,_val}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from ml.analysis import functional as F
from ml.data import visibility
from ml.data.behavior import BuildBehavior, build_behavior
from ml.data.features import SEMANTIC_OPS, extract, t2_build_table, t3_build_table
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json

CAPS = (400, 800, 1600, 3200)
PROTOS = ("heldout", "few")


def collect_budget(config: str, ds: Dataset, hp: dict, seeds: list[int], split: str, caps=CAPS,
                   shard: tuple[int, int] = (0, 1), jobs: int = 1, verify_points=(),
                   verify_protos=("heldout",), dse: bool = False) -> dict:
    """Per (cap, protocol, seed) one record per reconstruction (repair arm, T2 names). With
    ``verify_points`` [(R, P), ...] (revision 7) also the verifying attacker per point: the repair
    after R rebuilds if it verifies, otherwise keep-all repaired for R rebuilds; then the verifying
    pruner with P rebuilds per stage (revision 5 is the point (400, 200)). With ``dse`` (revision 8)
    also the same reconstruction after stage 4, dead-store elimination with P rebuilds
    (:func:`functional.prune_dead`), as arm ``verify_dse``; the ``verify`` records stay those of
    revision 7."""
    assert all(r in caps for r, _ in verify_points), "every verify point needs its repair cap"
    builds = {s: ds.builds(s, [config]) for s in SPLITS}
    programs = sorted({b.program for b in builds[split]})
    n_builds = len(builds[split])
    k, n_shards = shard
    builds[split] = builds[split][k::n_shards]
    assert_disjoint_programs(builds["train"], builds["val"], builds["test"])
    tr2 = extract(builds["train"], "t2", CACHE_DIR, ds.content_hash)
    tr3 = extract(builds["train"], "t3", CACHE_DIR, ds.content_hash)
    models = {}
    for seed in seeds:
        F.set_seed(seed)
        t2 = (ClassicalModel("random_forest", seed=seed, n_jobs=jobs, **hp).fit(
            tr2.X, tr2.y["semantic_op"]) if config in F.PERMUTED else None)
        t3 = ClassicalModel("random_forest", seed=seed, n_jobs=jobs, **hp).fit(tr3.X, tr3.y["is_noise"])
        models[seed] = (t2, t3)
    recs: list = []
    for b in builds[split]:
        t_build = time.time()
        bb = build_behavior(b, CACHE_DIR, ds.content_hash)
        runs = [F.parse_run(ev) for ev in b.traces()]
        okept_all = F.oracle_kept(b, runs)
        for proto, obs, test in F.protocols(len(runs)):
            if proto not in PROTOS:
                continue
            obs_runs = [runs[i] for i in obs]
            sub = BuildBehavior([bb.runs[i] for i in obs])
            tab2 = t2_build_table(b, sub) if config in F.PERMUTED else None
            tab3 = t3_build_table(b, sub)
            okept = okept_all[np.isin(okept_all, np.unique(np.concatenate([r.site for r in obs_runs])))]
            u_s, u_n = np.unique(np.concatenate([r.site for r in obs_runs]), return_counts=True)
            steps_w = dict(zip(u_s.tolist(), u_n.tolist()))
            for seed in seeds:
                t2, t3 = models[seed]
                alts: dict = {}
                if config in F.PERMUTED and len(tab2):
                    pr = t2.predict_proba(tab2.X)
                    top = np.argsort(-pr, axis=1)[:, :F.REPAIR_NAMES]
                    cls = [SEMANTIC_OPS[int(c)] for c in t2.classes_]
                    bytes_ = tab2.meta["byte"].tolist()
                    pn = dict(zip(bytes_, [cls[int(t[0])] for t in top]))
                    alts = {bt: [cls[int(c)] for c in t[1:]] for bt, t in zip(bytes_, top)}
                else:
                    pn = F.canonical_names(b)
                if len(tab3):
                    pz = t3.positive_proba(tab3.X)
                    s3 = tab3.meta["fid"].astype(np.int64) * F.SITE + tab3.meta["ip"].astype(np.int64)
                    pk = np.array(sorted(s3[pz < 0.5].tolist()), np.int64)
                    pmap = dict(zip(s3.tolist(), np.abs(pz - 0.5).tolist()))
                    praw = dict(zip(s3.tolist(), pz.tolist()))
                else:
                    pk, pmap, praw = np.zeros(0, np.int64), {}, {}
                snaps = {c: None for c in caps if c < max(caps)}
                kp, nm, used = F.repair(obs_runs, pk, pn, pmap, alts, b.labels, max_trials=max(caps), snaps=snaps)
                snaps[max(caps)] = (kp, nm)
                ver_at: dict = {}
                for cap in caps:
                    ka, na = snaps[cap]
                    prog = F.build_program(F.observe(obs_runs, ka), na, b.labels, "template")
                    res = [F.test_run(prog, runs[i]) for i in test]
                    ver = all(F.lockstep_failure(prog, r, ka) is None
                              for r in sorted(obs_runs, key=lambda x: x.n_steps))
                    c = F.cleanliness(F.removal_errors(b, obs_runs, okept, ka, steps_w))
                    ver_at[cap] = bool(ver)
                    recs.append({"arm": "repair", "cap": cap, "proto": proto, "seed": seed, "build": b.key,
                                 "program": b.program, "ok": sum(x == "ok" for x in res), "n": len(res),
                                 "verified": bool(ver), "trials": min(used, cap), "at_limit": used >= cap,
                                 "trials_uncapped": used, **c})
                if not verify_points or proto not in verify_protos:
                    continue
                # verifying attacker (as in functional.collect), one record per (R, P) point
                sites = np.array(sorted(praw), np.int64)
                fb = None
                if not all(ver_at[r] for r, _ in verify_points):
                    rs_ = sorted({r for r, _ in verify_points})
                    fsn = {r: None for r in rs_ if r < max(rs_)}
                    fk, fn, fused = F.repair(obs_runs, sites, pn, pmap, alts, b.labels, max_trials=max(rs_), snaps=fsn)
                    fsn[max(rs_)] = (fk, fn)
                    fb = (fsn, fused)
                for r_cap, p_cap in verify_points:
                    if ver_at[r_cap]:
                        start, (k0, n0), used_k = "repair", snaps[r_cap], 0
                    else:
                        start, (k0, n0), used_k = "keep_all", fb[0][r_cap], min(fb[1], r_cap)
                    kv, used_p, nu, hit = F.prune(obs_runs, k0, n0, praw, b.labels, max_trials=p_cap)
                    prog = F.build_program(F.observe(obs_runs, kv), n0, b.labels, "template")
                    res = [F.test_run(prog, runs[i]) for i in test]
                    ver = all(F.lockstep_failure(prog, r, kv) is None
                              for r in sorted(obs_runs, key=lambda x: x.n_steps))
                    c = F.cleanliness(F.removal_errors(b, obs_runs, okept, kv, steps_w))
                    recs.append({"arm": "verify", "cap": f"{r_cap}:{p_cap}", "proto": proto, "seed": seed,
                                 "build": b.key, "program": b.program, "ok": sum(x == "ok" for x in res),
                                 "n": len(res), "verified": bool(ver), "start": start, "trials": used_p,
                                 "at_limit": bool(hit), "units": nu,
                                 "repair_trials": min(used, r_cap) + used_k,
                                 "repair_at_limit": used >= r_cap or (start == "keep_all" and fb[1] >= r_cap),
                                 **c})
                    if not dse:
                        continue
                    kd, used_d, n_dead, hit_d = F.prune_dead(obs_runs, kv, n0, praw, b.labels, max_trials=p_cap)
                    prog = F.build_program(F.observe(obs_runs, kd), n0, b.labels, "template")
                    res = [F.test_run(prog, runs[i]) for i in test]
                    ver = all(F.lockstep_failure(prog, r, kd) is None
                              for r in sorted(obs_runs, key=lambda x: x.n_steps))
                    c = F.cleanliness(F.removal_errors(b, obs_runs, okept, kd, steps_w))
                    recs.append({**recs[-1], "arm": "verify_dse", "ok": sum(x == "ok" for x in res),
                                 "verified": bool(ver), "trials": used_p + used_d,
                                 "at_limit": bool(hit) or bool(hit_d), "dse_trials": used_d,
                                 "dse_removed": n_dead, "dse_at_limit": bool(hit_d), **c})
        print(f"[e9b] {config} {b.key} ({time.time() - t_build:.0f}s)", flush=True)
    return {"records": recs, "programs": programs, "n_builds": n_builds, "seeds": seeds,
            "builds": [b.key for b in builds[split]]}


def summarize(recs: list, seeds: list[int], programs: list[str], caps=CAPS, arm: str = "repair") -> dict:
    """Per cap (repair) or (R:P) point (verify) and protocol: the revision-5 measures
    (``aggregate_clean``) plus per-program purity clean-correct and the share still running."""
    out: dict = {}
    recs = [r for r in recs if r.get("arm", "repair") == arm]
    for cap in caps:
        key = f"{arm}@{cap}"
        clean = {(key, r["proto"], r["seed"]): [] for r in recs if r["cap"] == cap}
        for r in recs:
            if r["cap"] == cap:
                clean[(key, r["proto"], r["seed"])].append(r)
        agg = F.aggregate_clean(clean, seeds, programs)[key]
        for proto, e in agg.items():
            rs = [r for r in recs if r["cap"] == cap and r["proto"] == proto]
            if arm in ("verify", "verify_dse"):
                e["repair_at_limit"] = float(np.mean([r["repair_at_limit"] for r in rs]))
            for p in programs:
                pr = [r for r in rs if r["program"] == p]
                e["per_program"][p][f"clean_correct_purity@{F.CLEAN_X}"] = float(np.mean([
                    sum(r["ok"] for r in pr if r["seed"] == s and F.purity_share(r) <= F.CLEAN_X)
                    / max(sum(r["n"] for r in pr if r["seed"] == s), 1) for s in seeds]))
        out[str(cap)] = agg
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seeds", default="1,2,3", help="config=seeds;... or one list for all")
    ap.add_argument("--caps", default=",".join(map(str, CAPS)))
    ap.add_argument("--shard", default="")
    ap.add_argument("--merge-shards", default="", help="config=n,...")
    ap.add_argument("--verify-points", default="", help="revision 7: R:P,... (repair cap : pruner budget per stage)")
    ap.add_argument("--verify-protos", default="heldout")
    ap.add_argument("--prune-dse", action="store_true",
                    help="revision 8: also stage 4 of the pruner (dead-store elimination), arm verify_dse")
    ap.add_argument("--tag", default="", help="output suffix, e.g. verify -> functional_budget_L3_verify.json")
    args = ap.parse_args()
    sys.setrecursionlimit(50_000)
    visibility.set_level(args.visibility)
    caps = tuple(int(c) for c in args.caps.split(","))
    vpoints = tuple(tuple(int(x) for x in v.split(":")) for v in args.verify_points.split(",") if v)
    vprotos = tuple(args.verify_protos.split(","))
    seeds_of = ({c: [int(s) for s in v.split(",")] for c, v in (x.split("=") for x in args.seeds.split(";"))}
                if "=" in args.seeds else {c: [int(s) for s in args.seeds.split(",")]
                                           for c in args.configs.split(",")})
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    meta = {"level": args.visibility, "split": args.split, "caps": list(caps), "protocols": list(PROTOS),
            "verify_points": [f"{r}:{p}" for r, p in vpoints], "verify_protocols": list(vprotos) if vpoints else [],
            **({"prune_dse": True} if args.prune_dse else {}),
            "attacker": {"threshold": 0.5, "span_decisions": F.SPAN_DECISIONS, "repair_spans": F.REPAIR_SPANS,
                         "segment": F.REPAIR_SEGMENT, "names": F.REPAIR_NAMES}}
    assert F.REPAIR_SPANS and F.SPAN_DECISIONS
    tag = f"_{args.tag}" if args.tag else ""
    shard_dir = Path(args.results_dir) / "analysis" / f"functional_budget{tag}_shards"
    split = "" if args.split == "test" else f"_{args.split}"
    out = {**meta, "configs": {}, "datasets": {}}
    n_merge = dict((c, int(n)) for c, n in (x.split("=") for x in args.merge_shards.split(","))) \
        if args.merge_shards else {}
    for config in args.configs.split(","):
        ds = Dataset(args.dataset)
        seeds = seeds_of[config]
        stem = f"{args.visibility}_{args.split}_{config}"
        if args.shard:
            k, n = (int(x) for x in args.shard.split("/"))
            acc = collect_budget(config, ds, hp, seeds, args.split, caps, (k, n),
                                 verify_points=vpoints, verify_protos=vprotos, dse=args.prune_dse)
            shard_dir.mkdir(parents=True, exist_ok=True)
            (shard_dir / f"{stem}_{k}of{n}.json").write_text(json.dumps(
                {"meta": {**meta, "hash": ds.content_hash}, "acc": acc}))
            continue
        if n_merge:
            accs = [json.loads((shard_dir / f"{stem}_{k}of{n_merge[config]}.json").read_text())
                    for k in range(n_merge[config])]
            for a in accs:
                assert a["meta"] == {**meta, "hash": ds.content_hash}, "shard parameters differ"
                assert a["acc"]["seeds"] == seeds
            keys = [x for a in accs for x in a["acc"]["builds"]]
            assert len(keys) == len(set(keys)) == accs[0]["acc"]["n_builds"], "shards incomplete or overlapping"
            acc = {"records": [r for a in accs for r in a["acc"]["records"]],
                   "programs": accs[0]["acc"]["programs"], "seeds": seeds, "n_builds": len(keys)}
        else:
            acc = collect_budget(config, ds, hp, seeds, args.split, caps,
                                 verify_points=vpoints, verify_protos=vprotos, dse=args.prune_dse)
        out["datasets"][config] = {"name": Path(args.dataset).name, "hash": ds.content_hash}
        out["configs"][config] = {"seeds": seeds, "n_builds": acc["n_builds"],
                                  "curve": summarize(acc["records"], seeds, acc["programs"], caps),
                                  **({"verify_curve": summarize(acc["records"], seeds, acc["programs"],
                                                                [f"{r}:{p}" for r, p in vpoints], "verify")}
                                     if vpoints else {}),
                                  **({"verify_dse_curve": summarize(acc["records"], seeds, acc["programs"],
                                                                    [f"{r}:{p}" for r, p in vpoints], "verify_dse")}
                                     if vpoints and args.prune_dse else {}),
                                  "records": acc["records"]}
        cv = out["configs"][config]["curve"]
        print(f"[e9b] {config} heldout clean-correct@5% by cap: " + " ".join(
            f"{c}={cv[str(c)]['heldout'][f'clean_correct@{F.CLEAN_X}'][0]:.3f}" for c in caps), flush=True)
    if not args.shard:
        write_json(Path(args.results_dir) / "analysis" / f"functional_budget_{args.visibility}{split}{tag}.json", out)


if __name__ == "__main__":
    main()
