"""Loader, split enforcement, label-leak guard, behavior vector, features, windows, graphs."""
from __future__ import annotations

import gzip
import json
import shutil

import numpy as np
import pytest

from ml.data import behavior as bh
from ml.data import features as F
from ml.data import graph_builder as G
from ml.data import windows as W
from ml.data.loader import (LABEL_FIELDS, VISIBLE_FIELDS, Dataset, SplitError, parse_event,
                            read_trace, validate_splits)
from ml.data.tokenizer import IRTokenizer, TraceTokenizer


# ------------------------------------------------------------------ splits

def test_splits_are_disjoint_by_function(mock_ds):
    names = [n for s in ("train", "val", "test") for n in mock_ds.splits[s]]
    assert len(names) == len(set(names))
    progs = {s: {b.program for b in mock_ds.builds(s)} for s in ("train", "val", "test")}
    assert not (progs["train"] & progs["test"]) and not (progs["train"] & progs["val"])
    assert all(progs.values())


def test_function_in_two_splits_raises(mock_root, tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(mock_root, root)
    with open(root / "splits" / "test.txt", "a") as fh:
        fh.write("gcd\n")   # gcd is a train program
    with pytest.raises(SplitError, match="gcd"):
        Dataset(root)


def test_program_without_split_raises(mock_root, tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(mock_root, root)
    (root / "splits" / "val.txt").write_text("digital_root\n")   # drops isqrt_newton
    with pytest.raises(SplitError, match="isqrt_newton"):
        Dataset(root)


def test_validate_splits_rejects_duplicates():
    with pytest.raises(SplitError):
        validate_splits({"train": ["a", "a"], "val": ["b"], "test": ["c"]})


# ------------------------------------------------------------------ visible-field whitelist

def test_parse_event_drops_label_fields():
    line = {"type": "step", "fn": "gcd", "fid": 0, "ip": 5, "op": 82, "raw": "000000",
            "args": [0], "stack": [36], "locals": [48, 36, 0], "depth": 0,
            "sem_op": "VM_IMM", "imm": 0}
    ev = parse_event(dict(line))
    assert set(ev) == {"type", *VISIBLE_FIELDS["step"]}
    assert ev["sp"] == 1  # absent on disk -> len(stack)
    assert not (set(ev) & LABEL_FIELDS) and "args" not in ev


def test_go_tracer_format_is_parsed():
    ev = parse_event({"type": "step", "fn": "gcd", "fid": 0, "ip": 4, "op": 160, "raw": "000000",
                      "args": [0], "stack": [48, 36], "locals": [48, 36, 0, 0, 0], "depth": 0})
    assert ev["type"] == "step" and ev["op"] == 160 and ev["sp"] == 2 and "fn" not in ev
    ret = parse_event({"type": "return", "fn": "gcd", "fid": 0, "result": 12, "depth": 0})
    assert ret["type"] == "return" and ret["result"] == [12]
    assert parse_event({"type": "error", "msg": "boom"}) is None
    # lite tracer: stack truncated, "sp" carries the true depth
    lite = parse_event({"type": "step", "fn": "f", "fid": 0, "ip": 0, "op": 1, "raw": "",
                        "args": [], "sp": 5, "stack": [1, 2], "locals": [], "depth": 0})
    assert lite["sp"] == 5


def test_legacy_spelling_is_still_accepted():
    ev = parse_event({"ev": "step", "fid": 0, "depth": 0, "ip": 4, "phys_op": 16, "raw": "",
                      "sp": 2, "stack": [48, 36], "locals": [48, 36]})
    assert ev["type"] == "step" and ev["op"] == 16 and "phys_op" not in ev and "ev" not in ev
    assert parse_event({"ev": "ret", "fid": 0, "depth": 0, "result": [12]})["type"] == "return"


def test_features_do_not_depend_on_label_fields(mock_ds, tmp_path):
    """Scramble every label field of a trace: model inputs must not change."""
    build = mock_ds.builds("train", ["full"])[0]
    src = build.trace_paths()[0]
    poisoned = tmp_path / "trace.jsonl"
    with gzip.open(src, "rt") as fh, open(poisoned, "w") as out:
        for line in fh:
            obj = json.loads(line)
            for key in ("sem_op", "imm", "fn"):
                if key in obj:
                    obj[key] = "POISON"
            if obj["type"] == "step":
                obj["args"] = [123456]
            out.write(json.dumps(obj) + "\n")
    a, b = bh.compute_behavior(read_trace(src)), bh.compute_behavior(read_trace(poisoned))
    for name in ("X", "cls", "rel_id", "dflow"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_behavior_is_invariant_to_opcode_renaming(mock_ds):
    """Renaming the opcode bytes (a new permutation) must not change behavior vectors."""
    events = mock_ds.builds("train", ["P"])[0].traces()[0]
    renamed = [dict(e, op=(e["op"] * 7 + 3) % 256) if e["type"] == "step" else e
               for e in events]
    a, b = bh.compute_behavior(events), bh.compute_behavior(renamed)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.rel_id, b.rel_id)


# ------------------------------------------------------------------ behavior vector

def _step(ip, raw, stack, locs, op=1):
    return {"type": "step", "fid": 0, "depth": 0, "ip": ip, "op": op, "raw": raw,
            "sp": len(stack), "stack": stack, "locals": locs}


def test_behavior_probes_and_classes():
    ev = [{"type": "call", "fid": 0, "depth": 0, "args": [7]},
          _step(0, "000000", [], [7, 0], op=10),        # push local 0
          _step(4, "000001", [7], [7, 0], op=11),       # push const 5
          _step(8, "", [7, 5], [7, 0], op=12),          # add -> 12
          _step(9, "000001", [12], [7, 0], op=13),      # store to local 1
          _step(13, "fff0", [], [7, 12], op=14),        # jump back to ip 0
          _step(0, "01", [], [7, 12], op=15),
          {"type": "return", "fid": 0, "depth": 0, "result": []}]
    b = bh.compute_behavior(ev)
    assert [bh.CLASSES[c] for c in b.cls] == ["push", "push", "binary", "store", "branch_taken",
                                              "callret"]
    assert b.X[2, bh.IDX["probe_add"]] == 1 and b.X[2, bh.IDX["probe_mul"]] == 0
    assert b.X[0, bh.IDX["opnd_eq_push_local"]] == 1
    assert b.X[3, bh.IDX["loc_changed"]] == 1 and b.X[3, bh.IDX["new_local_eq_top"]] == 1
    assert b.X[4, bh.IDX["taken"]] == 1 and b.X[4, bh.IDX["jump_sign"]] == -1
    assert b.rel_id.tolist() == [0, 1, 2, 3, 4, 5]
    assert b.dflow[3, 0] == 1.0     # the store is never read again: dead store


def test_bool_is_not_int():
    ev = [_step(0, "", [1], [0]), _step(1, "", [True], [0])]
    b = bh.compute_behavior(ev)
    assert b.X[0, bh.IDX["n_pop"]] == 1 and b.X[0, bh.IDX["push_bool"]] == 1


# ------------------------------------------------------------------ features / windows / graphs

def test_t2_table(mock_ds):
    t = F.extract(mock_ds.builds(configs=["P"]), "t2")
    assert t.X.shape == (len(t), len(F.T2_NAMES)) and np.isfinite(t.X).all()
    assert set(t.meta["split"]) == {"train", "val", "test"}
    for b in np.unique(t.meta["build"]):
        assert abs(t.meta["exec_share"][t.meta["build"] == b].sum() - 1.0) < 1e-6
    assert sorted(t.groups) == ["G1", "G2", "G3", "G4", "G5"]
    assert len(t.columns(("G5",))) == len(F.T2_NAMES) - len(t.groups["G5"])


def test_t3_table(mock_ds):
    t = F.extract(mock_ds.builds(configs=["J"]), "t3")
    assert t.X.shape[1] == len(F.T3_NAMES) and np.isfinite(t.X).all()
    assert 0 < t.y["is_dummy"].mean() < 1
    assert (t.y["is_noise"] >= t.y["is_dummy"]).all()
    plain = F.extract(mock_ds.builds(configs=["plain"]), "t3")
    assert plain.y["is_dummy"].sum() == 0


def test_windows_and_tokenizers(mock_ds):
    builds = mock_ds.builds("val", ["full"])
    c = W.t2_contexts(builds, n_contexts=8, context=4)
    assert c.x.shape[1:] == (8, 9, bh.DIM) and c.flag[c.ctx_mask][:, 4].all()
    w3 = W.t3_windows(builds, 32, 16)
    assert w3.x.shape[1:] == (32, bh.DIM) and w3.site.max() == len(w3.site_meta["build"]) - 1
    w1 = W.t1_windows(builds, 64, 32)
    tok = IRTokenizer()
    assert all(tok.unk_id not in tok.encode(t) for t in w1.targets)
    ids = W.encode_targets(w1.targets, tok, 160)
    assert tok.decode(ids[0]) == w1.targets[0][:160]
    plain = W.t1_windows(mock_ds.builds("val", ["plain"]), 64, 32)
    assert (plain.n_signal == plain.mask.sum(axis=1)).all()     # no noise at config plain
    src = TraceTokenizer()
    toks = src.tokens(builds[0].traces()[0])
    assert toks[0] == "<call>" and toks[1] == "op:0" and src.unk_id not in src.encode(toks)


@pytest.mark.parametrize("source", G.CFG_SOURCES)
def test_graphs(mock_ds, source):
    graphs = G.build_graphs(mock_ds.builds("train", ["plain", "J+F"]), source)
    assert graphs
    for g in graphs:
        assert g.x.shape == (g.num_nodes, G.NODE_DIM) and len(g.y) == g.num_nodes
        assert g.edge_index.shape[0] == 2 and (g.edge_index < g.num_nodes).all()
        if g.meta["config"] == "plain":
            assert (g.y == G.ROLES.index("body")).all()
    assert any((g.y == G.ROLES.index("dispatcher")).any() for g in graphs)
    data = G.to_pyg(graphs[0])
    assert data.x.shape[0] == graphs[0].num_nodes


# ------------------------------------------------------------------ capability levels (ADR-032)

from ml.data import visibility as vis  # noqa: E402


def _ladder_trace():
    return [{"type": "call", "fid": 0, "depth": 0, "args": [7]},
            _step(0, "000000", [], [7, 0], op=10),
            _step(4, "000001", [7], [7, 0], op=11),
            _step(8, "", [7, 5], [7, 0], op=12),
            _step(9, "000001", [12], [7, 0], op=13),
            _step(13, "fff0", [], [7, 12], op=14),
            _step(0, "01", [], [7, 12], op=15),
            {"type": "return", "fid": 0, "depth": 0, "result": []}]


@pytest.fixture
def level():
    yield vis.set_level
    vis.set_level(vis.FULL)


def test_level_l3_is_identity(level):
    ev = _ladder_trace()
    assert vis.mask_events(ev, "L3") is ev


@pytest.mark.parametrize("name", sorted(vis.LEVELS))
def test_masked_values_do_not_reach_features(level, name):
    """Changing a hidden field must not change any behavior output at that level."""
    raw_v, sp_v, stack_v, loc_v = vis.LEVELS[name]
    a_ev = _ladder_trace()
    b_ev = []
    for e in _ladder_trace():
        if e["type"] == "step":
            e = dict(e)
            if not raw_v and e["raw"]:
                e["raw"] = "f" * len(e["raw"])
            if not stack_v:
                e["stack"] = [v + 1000 for v in e["stack"]]
            if not loc_v:
                e["locals"] = [v + 1000 for v in e["locals"]]
        b_ev.append(e)
    level(name)
    a, b = bh.compute_behavior(a_ev), bh.compute_behavior(b_ev)
    for f in ("X", "cls", "rel_id", "opnd", "length", "next_ip"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    np.testing.assert_array_equal(np.isnan(a.dflow), np.isnan(b.dflow))


def test_levels_keep_structure_and_hide_values(level):
    level("L0")
    b = bh.compute_behavior(_ladder_trace())
    assert b.length.tolist() == [4, 4, 1, 4, 3, 2]          # operand length from ip deltas
    assert b.X[4, bh.IDX["taken"]] == 1                     # jumps visible through ip
    assert b.X[:, bh.IDX["n_pop"]].sum() == 0 and (b.opnd == -1).all()
    level("L2")
    b = bh.compute_behavior(_ladder_trace())
    assert b.X[2, bh.IDX["dsp"]] == -1                      # depth change visible
    assert b.X[2, bh.IDX["probe_add"]] == 0                 # values are not
    assert b.X[:, bh.IDX["push_int"]].sum() == 0
    level("L3-locals")
    b = bh.compute_behavior(_ladder_trace())
    assert b.X[2, bh.IDX["probe_add"]] == 1 and b.X[:, bh.IDX["loc_changed"]].sum() == 0


def test_level_is_recorded_and_cached_separately(level, mock_ds, tmp_path):
    build = mock_ds.builds("train", ["full"])[0]
    full = bh.build_behavior(build, tmp_path, "h" * 16)
    level("L1")
    l1 = bh.build_behavior(build, tmp_path, "h" * 16)
    assert not np.array_equal(full.concat("X"), l1.concat("X"))
    assert {p.name for p in (tmp_path / f"behavior-v{bh.CACHE_VERSION}").iterdir()} == \
        {"h" * 16, "h" * 16 + "-L1"}


def test_t1_target_jump_direction_from_label_position():
    """ADR-037: ir_true jump operands are label ids; the direction comes from the label position."""
    from ml.data.loader import FuncLabels
    from ml.data.tokenizer import BACK, FWD, ir_instr_tokens
    ir = [{"uid": 1, "op": "VM_IDLE", "operands": [1]},
          {"uid": 2, "op": "VM_BRF", "operands": [2]},
          {"uid": 3, "op": "VM_GOTO", "operands": [1]},
          {"uid": 4, "op": "VM_IDLE", "operands": [2]}]
    fl = FuncLabels("f", 0, [], ir, [], [])
    assert fl.jump_forward == {2: True, 3: False}
    assert ir_instr_tokens(ir[1], fl.jump_forward[2]) == ["VM_BRF", FWD]
    assert ir_instr_tokens(ir[2], fl.jump_forward[3]) == ["VM_GOTO", BACK]
