"""E3 attack chain (ml/analysis/attack_chain.py): target, edit similarity and attribution."""
from __future__ import annotations

from types import SimpleNamespace

from ml.analysis import attack_chain as ac
from ml.eval.metrics import edit_distance


def _build():
    ir_true = [{"uid": 1, "op": "VM_IDLE", "operands": [7]},
               {"uid": 2, "op": "VM_LDL", "operands": [0]},
               {"uid": 3, "op": "VM_TLT", "operands": []},
               {"uid": 4, "op": "VM_BRF", "operands": [9]},
               {"uid": 5, "op": "VM_GOTO", "operands": [7]},
               {"uid": 6, "op": "VM_IDLE", "operands": [9]}]
    ins = {0: {"uid": 1, "origin": "orig", "origin_uid": 1},
           1: {"uid": 2, "origin": "orig", "origin_uid": 2},
           2: {"uid": 100, "origin": "subst", "origin_uid": 3},   # DIFI
           3: {"uid": 101, "origin": "subst", "origin_uid": 3},   # IMM 0
           4: {"uid": 102, "origin": "subst", "origin_uid": 3},   # TLT
           5: {"uid": 103, "origin": "junk", "origin_uid": None},
           6: {"uid": 4, "origin": "orig", "origin_uid": 4},
           7: {"uid": 5, "origin": "orig", "origin_uid": 5}}
    fl = SimpleNamespace(ir_true=ir_true, by_offset=ins)
    return SimpleNamespace(labels=SimpleNamespace(by_fid={0: fl}))


def test_chain_target_collapses_spans_and_orients_jumps():
    b = _build()
    tgt = ac.chain_target(b, [0] * 8, list(range(8)))
    # substitution span gives TLT once; BRF jumps forward to label 9, GOTO back to label 7
    assert tgt == ["VM_IDLE", "VM_LDL", "L0", "VM_TLT", "VM_BRF", "<fwd>", "VM_GOTO", "<back>"]


def test_edit_similarity_matches_metrics():
    p, r = ["VM_IMM", "1", "VM_SUMI"], ["VM_IMM", "2", "VM_SUMI", "VM_STL", "L0"]
    assert ac.edit_similarity(p, r) == 1 - edit_distance(p, r) / 5
    assert ac.edit_similarity([], []) == 1.0


def test_shapley_is_efficient_and_additive():
    from itertools import product
    gain = {"removal": 0.4, "naming": 0.1, "collapse": 0.05, "operands": 0.2}
    v = {}
    for bits in product((0, 1), repeat=4):
        on = frozenset(s for s, x in zip(ac.STAGES, bits) if x)
        v[on] = sum(gain[s] for s in on) + (0.1 if {"removal", "naming"} <= on else 0.0)
    sh = ac.shapley(v)
    assert abs(sum(sh.values()) - (v[frozenset(ac.STAGES)] - v[frozenset()])) < 1e-12
    assert abs(sh["collapse"] - 0.05) < 1e-12 and abs(sh["removal"] - 0.45) < 1e-12
