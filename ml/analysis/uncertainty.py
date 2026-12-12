"""E10 (docs/11): uncertainty of the anchor results over test programs and builds.

The main tables report the spread over model seeds only. The test set is four programs with five
builds each, and the pooled headline metric (macro-F1 for T2, F1 of ``is_dummy`` for T3) pools all
of them. This module refits the random forest of the main study on the anchor configurations of
``dataset_ladder`` (builds identical to ``dataset_v2``; ADR-032), keeps the test predictions, and
resamples the test set:

* **hierarchical bootstrap** -- programs with replacement, then builds with replacement within
  each drawn program; the pooled metric is recomputed on the pooled rows of the resample (exactly,
  from per-build confusion counts) and averaged over the three model seeds;
* **builds only** -- programs fixed, builds resampled within each program (the part of the
  uncertainty that more builds of the same programs would remove);
* **leave one program out** -- the pooled metric on the other three programs;
* **per program** -- the pooled metric of each program alone;
* **paired contrasts** between anchor configurations of one task: both configurations are
  resampled with the same programs and build indices (build seeds do not depend on the
  configuration), so the interval is that of the difference.

With four programs the program level of the bootstrap has 35 distinct multisets; its percentile
interval describes how much the result depends on which of these four programs are tested, not a
confidence interval for the population of programs. The leave-one-program-out values are reported
for this reason.

    PYTHONPATH=. python -m ml.analysis.uncertainty --visibility L3

Writes ``<results-dir>/analysis/uncertainty_<level>.json``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data import visibility
from ml.data.features import SEMANTIC_OPS, extract
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.eval.metrics import best_f1_threshold
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

SEEDS = (1, 2, 3)
B = 2000
BOOT_SEED = 20261207
TASKS = {"t2": ("semantic_op", ("permute", "full", "full_extended")),
         "t3": ("is_dummy", ("junk", "full", "full_extended"))}
CONTRASTS = {"t2": (("full", "permute"), ("full_extended", "full")),
             "t3": (("full", "junk"), ("full_extended", "full"))}
N_CLASSES = {"t2": len(SEMANTIC_OPS), "t3": 2}


def predictions(task: str, label: str, t: dict, hp: dict) -> list[np.ndarray]:
    """Test predictions of the main-study random forest, one array per seed."""
    out = []
    for s in SEEDS:
        set_seed(s)
        if task == "t2":
            m = ClassicalModel("random_forest", seed=s, **hp).fit(t["train"].X, t["train"].y[label])
            out.append(np.asarray(m.predict(t["test"].X)))
        else:
            m = ClassicalModel("random_forest", seed=s, balance=True, **hp)
            m.fit(t["train"].X, t["train"].y[label], t["val"].X, t["val"].y[label])
            thr = best_f1_threshold(t["val"].y[label], m.positive_proba(t["val"].X))
            out.append((m.positive_proba(t["test"].X) >= thr).astype(int))
    return out


def unit_counts(task: str, y: np.ndarray, preds: list[np.ndarray], units: np.ndarray, keys: list) -> np.ndarray:
    """Confusion counts per (seed, unit, class, [tp, fp, fn]); units index ``keys``."""
    k = N_CLASSES[task]
    out = np.zeros((len(preds), len(keys), k, 3), dtype=np.int64)
    for si, p in enumerate(preds):
        for ui in range(len(keys)):
            m = units == ui
            yt, yp = y[m].astype(int), p[m].astype(int)
            tp = np.bincount(yt[yt == yp], minlength=k)
            out[si, ui, :, 0] = tp
            out[si, ui, :, 1] = np.bincount(yp, minlength=k) - tp
            out[si, ui, :, 2] = np.bincount(yt, minlength=k) - tp
    return out


def score(task: str, c: np.ndarray) -> np.ndarray:
    """Pooled metric per seed from summed counts ``(seed, class, 3)``: T2 macro-F1 over the classes
    present in the truth (as ``classification_metrics``), T3 F1 of the positive class."""
    tp, fp, fn = c[..., 0].astype(float), c[..., 1].astype(float), c[..., 2].astype(float)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    if task == "t3":
        # no positive row in the selection: F1 undefined (a test program without dummy code)
        return np.where(tp[:, 1] + fn[:, 1] > 0, f1[:, 1], np.nan)
    present = (tp + fn) > 0
    return (f1 * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1)


def resample_index(programs: list[str], builds: dict[str, list[int]], rng, hierarchical: bool) -> list[tuple]:
    """One resample: list of (program, build index) with multiplicity."""
    progs = list(rng.choice(programs, size=len(programs), replace=True)) if hierarchical else programs
    out = []
    for p in progs:
        bs = builds[p]
        out += [(p, int(b)) for b in rng.choice(bs, size=len(bs), replace=True)]
    return out


def _pct(v: np.ndarray) -> list[float]:
    """Percentile interval over the resamples with a defined value."""
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def _defined(d: dict) -> dict:
    return {k: v for k, v in d.items() if not np.isnan(v)}


def analyse(task: str, counts: dict[str, np.ndarray], keys: list[tuple], configs) -> dict:
    """Bootstrap of each config and of the paired contrasts, on shared resamples."""
    programs = sorted({p for p, _ in keys})
    builds = {p: sorted({b for q, b in keys if q == p}) for p in programs}
    pos = {k: i for i, k in enumerate(keys)}

    def value(c: str, sel: list[tuple]) -> float:
        idx = [pos[k] for k in sel]
        return float(np.mean(score(task, counts[c][:, idx].sum(axis=1))))

    out: dict = {"programs": programs, "builds_per_program": {p: len(b) for p, b in builds.items()},
                 "configs": {}, "contrasts": {}}
    point = {c: value(c, keys) for c in configs}
    draws = {}
    for mode, hier in (("hierarchical", True), ("builds_only", False)):
        rng = np.random.default_rng(BOOT_SEED)
        sels = [resample_index(programs, builds, rng, hier) for _ in range(B)]
        draws[mode] = {c: np.array([value(c, s) for s in sels]) for c in configs}
    for c in configs:
        per_prog = _defined({p: value(c, [k for k in keys if k[0] == p]) for p in programs})
        lopo = _defined({p: value(c, [k for k in keys if k[0] != p]) for p in programs})
        out["configs"][c] = {
            "point": point[c],
            "per_seed": [float(x) for x in score(task, counts[c].sum(axis=1))],
            "hierarchical": _pct(draws["hierarchical"][c]), "builds_only": _pct(draws["builds_only"][c]),
            "per_program": per_prog, "lopo": lopo,
            "lopo_range": [min(lopo.values()), max(lopo.values())]}
    for a, b in CONTRASTS[task]:
        if a not in configs or b not in configs:
            continue
        pa, pb = out["configs"][a]["per_program"], out["configs"][b]["per_program"]
        d_prog = {p: pa[p] - pb[p] for p in programs if p in pa and p in pb}
        diff = {m: draws[m][a] - draws[m][b] for m in draws}
        out["contrasts"][f"{a}-{b}"] = {
            "point": point[a] - point[b], "hierarchical": _pct(diff["hierarchical"]),
            "builds_only": _pct(diff["builds_only"]),
            "share_positive_hierarchical": float(np.mean(diff["hierarchical"][~np.isnan(diff["hierarchical"])] > 0)),
            "per_program": d_prog, "programs_same_sign": int(sum(np.sign(v) == np.sign(point[a] - point[b])
                                                                 for v in d_prog.values())),
            "lopo": {p: out["configs"][a]["lopo"][p] - out["configs"][b]["lopo"][p] for p in programs
                     if p in out["configs"][a]["lopo"] and p in out["configs"][b]["lopo"]}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--n-jobs", type=int, default=3, help="random-forest threads (results do not depend on it)")
    args = ap.parse_args()
    visibility.set_level(args.visibility)
    ds = Dataset(args.dataset)
    hp = dict(load_hparams(None)["classical"]["random_forest"], n_jobs=args.n_jobs)
    res: dict = {"level": args.visibility, "dataset_hash": ds.content_hash, "seeds": list(SEEDS),
                 "bootstrap_resamples": B, "bootstrap_seed": BOOT_SEED, "tasks": {}}
    for task, (label, configs) in TASKS.items():
        counts, keys = {}, None
        for c in configs:
            b = {s: ds.builds(s, [c]) for s in SPLITS}
            assert_disjoint_programs(b["train"], b["val"], b["test"])
            t = {s: extract(bs, task, CACHE_DIR, ds.content_hash) for s, bs in b.items()}
            te = t["test"]
            ks = sorted({(str(p), int(s)) for p, s in zip(te.meta["program"], te.meta["seed"])})
            # every config must have the same test builds (paired contrasts)
            all_builds = sorted({(x.program, int(x.seed)) for x in b["test"]})
            keys = keys or all_builds
            assert keys == all_builds, (c, all_builds)
            unit = np.array([keys.index((str(p), int(s))) for p, s in zip(te.meta["program"], te.meta["seed"])])
            preds = predictions(task, label, t, hp)
            counts[c] = unit_counts(task, te.y[label], preds, unit, keys)
            print(f"[e10] {args.visibility} {task}/{c}: pooled {score(task, counts[c].sum(axis=1)).mean():.3f} "
                  f"({len(ks)} of {len(keys)} builds with rows)", flush=True)
        r = analyse(task, counts, keys, configs)
        res["tasks"][task] = r
        for c, x in r["configs"].items():
            print(f"[e10] {task}/{c}: {x['point']:.3f} hier [{x['hierarchical'][0]:.3f}, {x['hierarchical'][1]:.3f}] "
                  f"builds [{x['builds_only'][0]:.3f}, {x['builds_only'][1]:.3f}] lopo "
                  f"[{x['lopo_range'][0]:.3f}, {x['lopo_range'][1]:.3f}]", flush=True)
        for k, x in r["contrasts"].items():
            print(f"[e10] {task} {k}: {x['point']:+.3f} hier [{x['hierarchical'][0]:+.3f}, {x['hierarchical'][1]:+.3f}] "
                  f"same sign {x['programs_same_sign']}/{len(r['programs'])}", flush=True)
    write_json(Path(args.results_dir) / "analysis" / f"uncertainty_{args.visibility}.json", res)


if __name__ == "__main__":
    main()
