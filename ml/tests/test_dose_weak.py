"""E7 / E8 helpers (docs/11): byte-category views, cluster naming, run truncation."""
from __future__ import annotations

import numpy as np

from ml.analysis.dose import t2_views
from ml.analysis.weak_attacker import name_hungarian, name_majority, truncated_events


class _T:
    def __init__(self, y, build, byte):
        self.y, self.meta = {"semantic_op": np.array(y)}, {"build": np.array(build), "byte": np.array(byte)}


def test_t2_views_categories_and_orig_weighting():
    te = _T([2, 3, 4], ["b", "b", "b"], [10, 11, 12])
    origin = {("b", 10): (5, 5), ("b", 11): (1, 9), ("b", 12): (0, 7)}   # orig-only, mixed, inserted-only
    v = t2_views(te, np.array([2, 0, 4]), origin)
    assert v["share_orig_only"] == v["share_mixed"] == v["share_inserted_only"] == 1 / 3
    assert v["accuracy_orig_only"] == 1.0 and v["accuracy_mixed"] == 0.0 and v["accuracy_inserted_only"] == 1.0
    assert v["orig_step_accuracy"] == 5 / 6                     # weighted by original executions
    assert v["n_ops_orig_bytes"] == 2                           # inserted-only byte dropped


def test_naming_majority_is_many_to_one_hungarian_one_to_one():
    y = np.array([0, 0, 0, 1, 1, 2])
    c = np.array([0, 0, 1, 1, 2, 2])
    assert name_majority(y, c).tolist() == [0, 0, 0, 0, 1, 1]      # op 2 never named
    assert name_hungarian(y, c).tolist() == [0, 0, 1, 1, 2, 2]      # each op at most once
    assert name_hungarian(y, np.arange(6)).tolist().count(-1) == 3     # surplus clusters unnamed


def _run(n_steps: int) -> list[dict]:
    ev = []
    for i in range(n_steps):
        ev.append({"type": "step", "depth": 0, "i": i})
        if i == 1:
            ev.append({"type": "call", "depth": 1})
    ev.append({"type": "return", "depth": 0, "result": []})
    return ev


def test_truncation_keeps_prefix_and_full_run_unchanged():
    ev = _run(10)
    assert truncated_events(ev, 1.0) is ev                       # trailing return kept at 100 %
    t = truncated_events(ev, 0.3)
    assert sum(e["type"] == "step" for e in t) == 3 and t[-1]["type"] == "step"
    assert t == ev[:len(t)]
    assert sum(e["type"] == "step" for e in truncated_events(ev, 0.01)) == 1
