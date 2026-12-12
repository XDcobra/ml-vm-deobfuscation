"""E10 / E11 helpers (docs/11): pooled metrics from per-build counts, resampling, program intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from ml.analysis.uncertainty import analyse, resample_index, score, unit_counts
from ml.eval.robustness import exact_boot, program_stats


def _check_pooled(task, y, preds, units, keys):
    c = unit_counts(task, y, preds, units, keys)
    got = score(task, c.sum(axis=1))
    for si, p in enumerate(preds):
        if task == "t3":
            want = f1_score(y, p, zero_division=0)
        else:
            want = f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)
        assert abs(got[si] - want) < 1e-12


def test_counts_reproduce_pooled_metrics():
    rng = np.random.default_rng(0)
    units = rng.integers(0, 6, 300)
    keys = [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0), ("c", 1)]
    y2 = rng.integers(0, 5, 300)
    _check_pooled("t2", y2, [np.where(rng.random(300) < .7, y2, rng.integers(0, 6, 300)) for _ in range(2)], units, keys)
    y3 = (rng.random(300) < .2).astype(int)
    _check_pooled("t3", y3, [np.where(rng.random(300) < .8, y3, 1 - y3) for _ in range(2)], units, keys)


def test_resample_keeps_structure():
    rng = np.random.default_rng(1)
    builds = {"a": [0, 1, 2], "b": [0, 1], "c": [0]}
    fixed = resample_index(["a", "b", "c"], builds, rng, hierarchical=False)
    assert sorted({p for p, _ in fixed}) == ["a", "b", "c"] and len(fixed) == 6
    for _ in range(20):
        sel = resample_index(["a", "b", "c"], builds, rng, hierarchical=True)
        assert all(b in builds[p] for p, b in sel)


def test_analyse_identical_configs_give_zero_contrast():
    rng = np.random.default_rng(2)
    keys = [(p, b) for p in ("a", "b", "c", "d") for b in range(3)]
    units = rng.integers(0, len(keys), 400)
    y = (rng.random(400) < .3).astype(int)
    p = [np.where(rng.random(400) < .8, y, 1 - y)]
    c = unit_counts("t3", y, p, units, keys)
    r = analyse("t3", {"full": c, "junk": c}, keys, ("junk", "full"))
    x = r["contrasts"]["full-junk"]
    assert x["point"] == 0 and x["hierarchical"] == [0.0, 0.0] and x["builds_only"] == [0.0, 0.0]
    lo, hi = r["configs"]["full"]["hierarchical"]
    assert lo <= r["configs"]["full"]["point"] <= hi


def test_program_interval_and_leave_one_out():
    assert exact_boot([0.5, 0.5, 0.5]) == (0.5, 0.5)
    s = program_stats({"a": 0.0, "b": 1.0, "c": 1.0, "d": 1.0})
    assert s["mean"] == 0.75 and s["lopo"] == (2 / 3, 1.0) and s["min"] == 0.0
    lo, hi = s["interval"]
    assert 0.0 <= lo < 0.75 < hi <= 1.0


def test_program_without_positives_is_undefined_not_zero():
    keys = [("a", 0), ("b", 0)]
    y = np.array([1, 0, 0, 0])
    units = np.array([0, 0, 1, 1])
    p = [np.array([1, 0, 1, 0])]
    c = unit_counts("t3", y, p, units, keys)
    assert np.isnan(score("t3", c[:, [1]].sum(axis=1)))[0]          # program b: no dummy code
    r = analyse("t3", {"junk": c, "full": c}, keys, ("junk", "full"))
    assert set(r["configs"]["full"]["per_program"]) == {"a"}
