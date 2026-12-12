"""E9 functional recovery: interpreter semantics, ir_true interpreter, reconstruction from traces."""
from pathlib import Path

import numpy as np
import pytest

from ml.analysis import functional as F


def test_go_semantics():
    assert F.go_div(-7, 2) == -3 and F.go_rem(-7, 2) == -1
    assert F.go_div(7, -2) == -3 and F.go_rem(7, -2) == 1
    assert F.wrap(2 ** 63) == -2 ** 63
    assert F.go_div(-2 ** 63, -1) == -2 ** 63
    assert not F._eq(True, 1) and F._eq(False, False) and F._eq(3, 3)
    st = [True, 1]
    F.execute("VM_TEQ", None, st, [], None)
    assert st == [False]
    with pytest.raises(F.Trap):
        F.execute("VM_QUOI", None, [1, 0], [], None)


def test_run_ir_loop():
    # s = 0; i = n; while i > 0 { s += i; i-- }; return s
    ir = [
        {"op": "VM_IMM", "imm": 0, "operands": [0]}, {"op": "VM_STL", "operands": [1]},
        {"op": "VM_IDLE", "operands": [7]},
        {"op": "VM_LDL", "operands": [0]}, {"op": "VM_IMM", "imm": 0, "operands": [0]},
        {"op": "VM_TGT", "operands": []}, {"op": "VM_BRF", "operands": [8]},
        {"op": "VM_LDL", "operands": [1]}, {"op": "VM_LDL", "operands": [0]},
        {"op": "VM_SUMI", "operands": []}, {"op": "VM_STL", "operands": [1]},
        {"op": "VM_LDL", "operands": [0]}, {"op": "VM_IMM", "imm": 1, "operands": [0]},
        {"op": "VM_DIFI", "operands": []}, {"op": "VM_STL", "operands": [0]},
        {"op": "VM_GOTO", "operands": [7]},
        {"op": "VM_IDLE", "operands": [8]},
        {"op": "VM_LDL", "operands": [1]}, {"op": "VM_BACK", "operands": [1]},
    ]
    assert F.run_ir({0: (ir, 2, 1)}, 0, [4], F.Budget(1000)) == [10]
    with pytest.raises(F.Trap):
        F.run_ir({0: (ir, 2, 1)}, 0, [10 ** 6], F.Budget(1000))


LDL, IMM, TGT, BRF, BACK = 1, 2, 3, 4, 5
NAMES = {LDL: "VM_LDL", IMM: "VM_IMM", TGT: "VM_TGT", BRF: "VM_BRF", BACK: "VM_BACK"}


def _step(ip, op, raw, stack, n):
    return {"type": "step", "fid": 0, "depth": 0, "ip": ip, "op": op, "raw": raw,
            "stack": stack, "locals": [n], "sp": len(stack)}


def _events(n):
    """Flattened-like ``n > 0 ? 1 : 2``: the branch at ip 9 is removed (inserted) code."""
    c = n > 0
    ev = [{"type": "call", "fid": 0, "depth": 0, "args": [n]},
          _step(0, LDL, "000000", [], n), _step(4, IMM, "000000", [n], n),
          _step(8, TGT, "", [n, 0], n), _step(9, BRF, "0008", [c], n)]
    if c:
        ev += [_step(12, IMM, "000001", [], n), _step(16, BACK, "01", [1], n)]
    else:
        ev += [_step(20, IMM, "000002", [], n), _step(24, BACK, "01", [2], n)]
    return ev + [{"type": "return", "fid": 0, "depth": 0, "result": [1 if c else 2]}]


def test_reconstruction_infers_removed_branch():
    runs = [F.parse_run(_events(n)) for n in (5, -1)]
    kept = np.array(sorted({int(s) for r in runs for s in r.site.tolist()} - {9}), np.int64)
    prog = F.build_program(F.observe(runs, kept), NAMES, None, "template")
    node = prog.funcs[0][3][8]
    assert node.kind == "infer"
    for n, want in ((7, "ok"), (-3, "ok")):
        assert F.test_run(prog, F.parse_run(_events(n))) == want
    # only the positive path observed: the other direction must trap, not run wrong code
    one = F.build_program(F.observe(runs[:1], kept), NAMES, None, "template")
    assert one.funcs[0][3][8].kind == "infer"
    assert F.test_run(one, F.parse_run(_events(-3))) == "unobserved"
    # a mis-named opcode breaks the function
    bad = F.build_program(F.observe(runs, kept), {**NAMES, TGT: "VM_TLT"}, None, "template")
    assert F.test_run(bad, F.parse_run(_events(7))) == "wrong"


@pytest.mark.skipif(not Path("dataset_ladder/manifest.json").exists(), reason="dataset_ladder missing")
def test_oracle_reproduces_observed_outputs():
    from ml.data.loader import Dataset
    ds = Dataset("dataset_ladder")
    b = [x for x in ds.builds("test", ["full"]) if x.seed == 0][0]
    runs = [F.parse_run(ev) for ev in b.traces()]
    assert F.ir_validation(b, runs) == (len(runs), len(runs))
    ob = F.observe(runs, F.oracle_kept(b, runs))
    for mode in ("oracle", "template"):
        prog = F.build_program(ob, F.oracle_names(b), b.labels, mode)
        assert all(F.test_run(prog, r) == "ok" for r in runs)


def test_repair_restores_wrongly_removed_site():
    runs = [F.parse_run(_events(n)) for n in (5, -1)]
    all_sites = {int(s) for r in runs for s in r.site.tolist()}
    truth = np.array(sorted(all_sites - {9}), np.int64)
    # the attacker's removal also drops the original constant at ip 4 (most uncertain decision)
    pred = np.array(sorted(all_sites - {9, 4}), np.int64)
    p = {s: (0.01 if s == 4 else 0.4) for s in all_sites}
    broken = F.build_program(F.observe(runs, pred), NAMES, None, "template")
    assert F.test_run(broken, F.parse_run(_events(7))) != "ok"
    kept, names, used = F.repair(runs, pred, NAMES, p, {}, None)
    assert kept.tolist() == truth.tolist() and used >= 1
    fixed = F.build_program(F.observe(runs, kept), names, None, "template")
    assert F.test_run(fixed, F.parse_run(_events(7))) == "ok"
    assert F.test_run(fixed, F.parse_run(_events(-4))) == "ok"


SUMI, STL = 6, 7
NAMES2 = {**NAMES, SUMI: "VM_SUMI", STL: "VM_STL"}


def _events_decode(n):
    """``return n + 5`` with the constant 5 encoded as ``IMM 2; IMM 3; SUMI`` (ips 4, 8, 12)."""
    ev = [{"type": "call", "fid": 0, "depth": 0, "args": [n]},
          _step(0, LDL, "000000", [], n), _step(4, IMM, "000000", [n], n),
          _step(8, IMM, "000001", [n, 2], n), _step(12, SUMI, "", [n, 2, 3], n),
          _step(13, 8, "", [n, 5], n),  # 8 = VM_SUMI under another byte (handler duplicate)
          _step(14, BACK, "01", [n + 5], n)]
    return ev + [{"type": "return", "fid": 0, "depth": 0, "result": [n + 5]}]


def test_repair_spans_restores_whole_decode_span():
    names = {**NAMES2, 8: "VM_SUMI"}
    runs = [F.parse_run(_events_decode(n)) for n in (1, 7)]
    all_sites = {int(s) for r in runs for s in r.site.tolist()}
    pred = np.array(sorted(all_sites - {4, 8, 12}), np.int64)   # the whole span removed
    p = {s: 0.4 for s in all_sites}
    old = F.REPAIR_SPANS
    try:
        F.REPAIR_SPANS = False
        kept, _, _ = F.repair(runs, pred, names, p, {}, None)
        assert {4, 8, 12} - set(kept.tolist())          # single/pair changes cannot restore it
        F.REPAIR_SPANS = True
        kept, nm, _ = F.repair(runs, pred, names, p, {}, None)
        assert {4, 8, 12} <= set(kept.tolist())
        prog = F.build_program(F.observe(runs, kept), nm, None, "template")
        assert F.test_run(prog, F.parse_run(_events_decode(-4))) == "ok"
    finally:
        F.REPAIR_SPANS = old


def _events_junk(n):
    """``return n + 1`` with an inserted dead store ``IMM 9; STL 1`` (ips 4, 8) before the code."""
    ev = [{"type": "call", "fid": 0, "depth": 0, "args": [n]},
          _step(4, IMM, "000009", [], n), _step(8, STL, "000001", [9], n),
          _step(12, LDL, "000000", [], n), _step(16, IMM, "000001", [n], n),
          _step(20, SUMI, "", [n, 1], n), _step(24, BACK, "01", [n + 1], n)]
    return ev + [{"type": "return", "fid": 0, "depth": 0, "result": [n + 1]}]


def test_prune_units_are_stack_neutral_statements():
    runs = [F.parse_run(_events_junk(n)) for n in (1, 5)]
    p = {4: 0.9, 8: 0.9, 12: 0.2, 16: 0.2, 20: 0.2, 24: 0.05}
    units = F.prune_units(runs, {4, 8, 12, 16, 20}, p)
    assert units[0] == (4, 8)                      # IMM; STL returns to depth 0
    assert (12, 16, 20) in units                  # LDL; IMM; SUMI never returns to depth 0: rest of run
    assert all(set(u) <= {4, 8, 12, 16, 20} for u in units)


def test_prune_removes_dead_store_keeps_needed_code():
    runs = [F.parse_run(_events_junk(n)) for n in (1, 5)]
    allk = np.array(sorted({int(s) for r in runs for s in r.site.tolist()}), np.int64)
    p = {4: 0.9, 8: 0.9, 12: 0.6, 16: 0.6, 20: 0.6, 24: 0.05}   # T3 also suspects the real code
    kept, used, nunits, hit = F.prune(runs, allk, NAMES2, p, None)
    assert not hit
    assert {4, 8}.isdisjoint(kept.tolist())          # the dead store is removed
    assert {12, 16, 20, 24} <= set(kept.tolist())    # removing real code breaks lockstep
    prog = F.build_program(F.observe(runs, kept), NAMES2, None, "template")
    assert F.test_run(prog, F.parse_run(_events_junk(-7))) == "ok"
    assert used >= 2 and nunits >= 2


def test_aggregate_clean_criterion():
    rec = {("verify", "heldout", 1): [
        {"ok": 3, "n": 3, "verified": True, "program": "a", "inserted": 100, "inserted_kept": 4,
         "needed": 10, "needed_removed": 0, "start": "repair", "trials": 5, "units": 9,
         "steps_inserted": 1000, "steps_inserted_kept": 100, "steps_needed": 50, "steps_needed_removed": 0,
         "at_limit": False, "repair_trials": 3},
        {"ok": 3, "n": 3, "verified": True, "program": "b", "inserted": 100, "inserted_kept": 40,
         "needed": 10, "needed_removed": 1, "start": "keep_all", "trials": 400, "units": 9,
         "steps_inserted": 1000, "steps_inserted_kept": 10, "steps_needed": 50, "steps_needed_removed": 5,
         "at_limit": True, "repair_trials": 40}]}
    out = F.aggregate_clean(rec, [1], ["a", "b"])["verify"]["heldout"]
    assert out["output_accuracy"][0] == 1.0
    assert out[f"clean_correct@{F.CLEAN_X}"][0] == 0.5     # only the 4 % reconstruction is clean
    assert out["clean_correct@0.1"][0] == 0.5 and out["clean_correct@0.01"][0] == 0.0
    assert abs(out["inserted_kept"][0] - 0.22) < 1e-9 and out["start_repair"][0] == 0.5
    # purity: a has 4 inserted among 14 kept (29 %), b 40 among 49 -> neither is clean at 5 %
    assert out[f"clean_correct_purity@{F.CLEAN_X}"][0] == 0.0
    assert abs(out["inserted_share_of_kept"][0] - 44 / 63) < 1e-9
    # step-weighted: a keeps 10 % of the inserted steps, b 1 % -> only b is clean at 5 %
    assert out[f"clean_correct_steps@{F.CLEAN_X}"][0] == 0.5
    assert out["trials_at_limit"][0] == 0.5 and out["no_inserted"][0] == 0.0


def test_span_consistent_keeps_whole_decode_span():
    names = {**NAMES2, 8: "VM_SUMI"}
    runs = [F.parse_run(_events_decode(n)) for n in (1, 7)]
    all_sites = {int(s) for r in runs for s in r.site.tolist()}
    assert F.decode_spans(runs, names) == [(4, 8, 12)]
    part = np.array(sorted(all_sites - {4, 12}), np.int64)       # T3 removed two of three steps
    assert {4, 8, 12} <= set(F.span_consistent(runs, part, names).tolist())
    whole = np.array(sorted(all_sites - {4, 8, 12}), np.int64)   # removed as a unit: unchanged
    assert F.span_consistent(runs, whole, names).tolist() == whole.tolist()


def test_repair_drops_kept_step_whose_operands_were_removed():
    # T3 removed the inserted constant (ip 4) but kept the inserted store using it (ip 8): the store
    # diverges right where it executes; dropping the diverging step itself repairs the program
    runs = [F.parse_run(_events_junk(n)) for n in (1, 5)]
    allk = {int(s) for r in runs for s in r.site.tolist()}
    pred = np.array(sorted(allk - {4}), np.int64)
    p = {s: 0.4 for s in allk}
    old = F.REPAIR_SEGMENT
    try:
        F.REPAIR_SEGMENT = 0                       # no keep moves: only the drop move can help
        kept, nm, used = F.repair(runs, pred, NAMES2, p, {}, None)
    finally:
        F.REPAIR_SEGMENT = old
    assert {4, 8}.isdisjoint(kept.tolist()) and used >= 1
    prog = F.build_program(F.observe(runs, kept), nm, None, "template")
    assert F.test_run(prog, F.parse_run(_events_junk(-7))) == "ok"


def test_cli_keeps_revision5_defaults():
    """Regression: a store_true --repair-spans flag silently turned the span move off when omitted."""
    args = F.build_parser().parse_args([])
    assert args.repair_spans is True and F.REPAIR_SPANS is True
    assert F.build_parser().parse_args(["--no-repair-spans"]).repair_spans is False


def test_repair_snapshots_equal_truncated_runs():
    """Budget curve (revision 6): the state recorded after c rebuilds equals a run capped at c."""
    names = {**NAMES2, 8: "VM_SUMI"}
    runs = [F.parse_run(_events_decode(n)) for n in (1, 7)]
    all_sites = {int(s) for r in runs for s in r.site.tolist()}
    p = {s: 0.4 for s in all_sites}
    old = F.REPAIR_SPANS
    try:
        for spans in (False, True):
            F.REPAIR_SPANS = spans
            for drop in ({4, 8, 12}, {4, 13}, {0, 8}):
                pred = np.array(sorted(all_sites - drop), np.int64)
                full = F.repair(runs, pred, names, p, {}, None, max_trials=40)
                caps = range(0, full[2] + 3)
                snaps = {c: None for c in caps}
                again = F.repair(runs, pred, names, p, {}, None, max_trials=40, snaps=snaps)
                assert again[0].tolist() == full[0].tolist() and again[2] == full[2]
                for c in caps:
                    k, nm, _ = F.repair(runs, pred, names, p, {}, None, max_trials=c)
                    assert snaps[c][0].tolist() == k.tolist() and snaps[c][1] == nm, (spans, drop, c)
    finally:
        F.REPAIR_SPANS = old


DROP = 9
NAMES3 = {**NAMES2, DROP: "VM_DROP"}


def _events_split_junk(n):
    """``return n + 1`` with an inserted junk statement ``IMM 2; IMM 3; SUMI; STL 1`` (ips 4-12, 24)
    split by other inserted code ``IMM 7; DROP`` (ips 16, 20) that the attacker already removed."""
    def _step(ip, op, raw, stack, n):   # two locals: the argument and the junk slot
        return {"type": "step", "fid": 0, "depth": 0, "ip": ip, "op": op, "raw": raw,
                "stack": stack, "locals": [n, 0 if ip <= 24 else 5], "sp": len(stack)}
    ev = [{"type": "call", "fid": 0, "depth": 0, "args": [n]},
          _step(4, IMM, "000002", [], n), _step(8, IMM, "000003", [2], n),
          _step(12, SUMI, "", [2, 3], n), _step(16, IMM, "000007", [5], n),
          _step(20, DROP, "", [5, 7], n), _step(24, STL, "000001", [5], n),
          _step(28, LDL, "000000", [], n), _step(32, IMM, "000001", [n], n),
          _step(36, SUMI, "", [n, 1], n), _step(40, BACK, "01", [n + 1], n)]
    return ev + [{"type": "return", "fid": 0, "depth": 0, "result": [n + 1]}]


def test_prune_dead_removes_split_dead_store():
    """Revision 8: the statement split by removed code is not one stack-neutral unit of the trace,
    so stages 1-3 cannot remove it; stage 4 walks back along the kept steps and can."""
    runs = [F.parse_run(_events_split_junk(n)) for n in (1, 5)]
    allk = {int(s) for r in runs for s in r.site.tolist()}
    kept0 = np.array(sorted(allk - {16, 20}), np.int64)
    p = {s: (0.9 if s in (4, 8, 12, 24) else 0.05) for s in allk}
    kept, _, _, _ = F.prune(runs, kept0, NAMES3, p, None)
    assert {4, 8, 12, 24} <= set(kept.tolist())          # the published pruner cannot remove it
    assert F.dead_sinks(runs, set(kept.tolist()), NAMES3, p)[0] == (24, 12, 8, 4)
    kd, used, removed, hit = F.prune_dead(runs, kept, NAMES3, p, None)
    assert not hit and removed == 4 and used >= 1
    assert set(kd.tolist()) == {28, 32, 36, 40}
    prog = F.build_program(F.observe(runs, kd), NAMES3, None, "template")
    assert F.test_run(prog, F.parse_run(_events_split_junk(-7))) == "ok"


def _events_live_store(n):
    """``x := 3; return n + x``: the store to slot 1 is read by a kept load, so it is live."""
    def _step(ip, op, raw, stack, n):
        return {"type": "step", "fid": 0, "depth": 0, "ip": ip, "op": op, "raw": raw,
                "stack": stack, "locals": [n, 0 if ip <= 8 else 3], "sp": len(stack)}
    ev = [{"type": "call", "fid": 0, "depth": 0, "args": [n]},
          _step(4, IMM, "000003", [], n), _step(8, STL, "000001", [3], n),
          _step(12, LDL, "000000", [], n), _step(16, LDL, "000001", [n], n),
          _step(20, SUMI, "", [n, 3], n), _step(24, BACK, "01", [n + 3], n)]
    return ev + [{"type": "return", "fid": 0, "depth": 0, "result": [n + 3]}]


def test_prune_dead_keeps_live_store():
    """Revision 8, negative case (review of revision 8, D5): a store whose slot a kept load reads
    is no sink, and stage 4 removes nothing, even when T3 rates it as inserted."""
    runs = [F.parse_run(_events_live_store(n)) for n in (1, 5)]
    allk = np.array(sorted({int(s) for r in runs for s in r.site.tolist()}), np.int64)
    p = {int(s): 0.9 for s in allk}
    assert F.dead_sinks(runs, set(allk.tolist()), NAMES3, p) == []
    kd, used, removed, hit = F.prune_dead(runs, allk, NAMES3, p, None)
    assert removed == 0 and not hit and set(kd.tolist()) == set(allk.tolist())
    prog = F.build_program(F.observe(runs, kd), NAMES3, None, "template")
    assert F.test_run(prog, F.parse_run(_events_live_store(-7))) == "ok"
