"""E2 cross-build alignment (ml/analysis/cross_build.py): token design and matching."""
from __future__ import annotations

import numpy as np

from ml.analysis import cross_build as cb
from ml.data import behavior as bh
from ml.data.behavior import compute_behavior
from ml.data import visibility


def _step(ip, raw, stack, locals_=(0, 0)):
    return {"type": "step", "fid": 0, "ip": ip, "op": 1, "raw": raw, "stack": list(stack),
            "locals": list(locals_), "depth": 0}


def _run(jump_delta: str):
    """IMM (4 bytes), GOTO (3 bytes, given delta), IMM, IMM -- one frame, no calls."""
    ev = [_step(0, "000001", []), _step(4, jump_delta, [7]), _step(8, "000002", [7]),
          _step(12, "000003", [7, 9]), _step(16, "", [7, 9, 11])]
    visibility.set_level("L3")
    return compute_behavior(ev)


def test_jump_operand_replaced_by_outcome():
    a, b = _run("0001"), _run("0101")          # same program, different jump delta
    assert a.length[1] == cb.JUMP_LEN
    for level in cb.LEVELS:
        ta, tb = cb.tokens(a, level), cb.tokens(b, level)
        assert ta == tb                          # nojump: the delta is not part of the token
        ra, rb = cb.tokens(a, level, "raw"), cb.tokens(b, level, "raw")
        assert ra[1] != rb[1] and ra[0] == rb[0]  # raw: only the jump differs
        assert ta[1] != ta[0]


def test_level_parts_change_tokens():
    r = _run("0001")
    assert cb.tokens(r, "L1") != cb.tokens(r, "L2") != cb.tokens(r, "L3")
    assert r.X[0, bh.IDX["dsp"]] == 1.0


def test_matched_marks_common_subsequence():
    a = [1, 2, 99, 3, 4]
    b = [1, 2, 3, 77, 4]
    ma, mb = cb.matched(a, b)
    assert ma.tolist() == [True, True, False, True, True]
    assert mb.tolist() == [True, True, True, False, True]
