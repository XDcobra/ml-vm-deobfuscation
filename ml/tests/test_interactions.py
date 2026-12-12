"""E5 contrasts: interaction arithmetic, placebo replicate SD, prevalence standardisation."""
from __future__ import annotations

import numpy as np

from ml.analysis import interactions as ia


def _cell(config: str, values, programs=None) -> dict:
    return {"config": config, "values": list(values), "programs": programs or {}}


def _cells(scores: dict[str, list[float]]) -> dict:
    return {frozenset(ia.config_passes(c)): _cell(c, v) for c, v in scores.items()}


def test_pair_interaction_and_effects():
    cells = _cells({"junk": [0.9, 0.9], "junk+opaque": [0.8, 0.8], "junk+flatten": [0.7, 0.7],
                    "junk+opaque+flatten": [0.5, 0.5]})
    rows = [r for r in ia.interactions("t2", cells, None) if r["kind"] == "pair"]
    assert len(rows) == 1
    r = rows[0]
    assert np.isclose(r["interaction"], 0.5 - 0.8 - 0.7 + 0.9)
    assert {r["A"], r["B"]} == {"opaque", "flatten"}
    assert np.isclose(r["effect_A"] + r["effect_B"], -0.1 - 0.2)


def test_additivity_weights_anchor_se():
    # the anchor enters the deviation with weight n-1 = 3 for four single passes
    cells = _cells({"permute": [0.5, 0.7], "junk+permute": [0.6, 0.6],
                    "opaque+permute": [0.6, 0.6], "flatten+permute": [0.6, 0.6],
                    "encode+permute": [0.6, 0.6], "full": [0.9, 0.9]})
    fa = ia.additivity("t2", cells, "permute", None)
    assert np.isclose(fa["additive_prediction"], 0.6 + 4 * 0.0)
    assert np.isclose(fa["deviation"], 0.9 - 4 * 0.6 + 3 * 0.6)
    assert np.isclose(fa["se"], 3 * 0.1)          # only the anchor has seed spread (se 0.1)


def test_placebo_rep_sd():
    cells = _cells({"junk": [0.8, 0.8], "junk+permute": [0.9, 0.9]})
    pl = ia.placebo("t3", cells)
    assert np.isclose(pl["rep_sd"], np.sqrt(0.1 ** 2 / 2))


def test_prev_std_f1_equals_f1_at_own_prevalence():
    c = np.array([30, 10, 5, 155])                 # tp, fp, fn, tn
    f1 = 2 * 30 / (2 * 30 + 10 + 5)
    assert np.isclose(ia.prev_std_f1(c, 35 / 200), f1)
