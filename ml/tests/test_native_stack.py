"""E6 native stack recovery (ml/analysis/native_stack.py) on a synthetic interpreter trace."""
from __future__ import annotations

import numpy as np

from ml.analysis import native_pilot as N
from ml.analysis import native_stack as S

CODE, TABLE, F, P, Q = 0x10000, 0x20000, 0x7000_0000, 0x7100_0000, 0x7200_0000
FETCH, DECODE, OPND, VPC = 0x400, 0x404, 0x408, 0x3fc
PUSHC, LDL, STL, ADD, DROP = 0x11, 0x22, 0x33, 0x44, 0x55
LEN = {PUSHC: 4, LDL: 4, STL: 4, ADD: 1, DROP: 1}


class Interp:
    """Records the memory behaviour of a stack VM whose context struct is at F: ip (F), stack
    array pointer (F+8), depth (F+16), locals pointer (F+32), locals count (F+40); 24-byte slots
    (tag u64, int u64, bool u8)."""

    def __init__(self, n_locals=3):
        self.recs, self.stack, self.loc = [], [], [0] * n_locals
        self.add(S.TAG_S, 8, 0x100, F + 8, P)
        self.add(S.TAG_S, 8, 0x100, F + 16, 0)
        self.add(S.TAG_S, 8, 0x100, F + 32, Q)
        self.add(S.TAG_S, 8, 0x100, F + 40, n_locals)
        for j in range(n_locals):
            self.slot(S.TAG_S, Q + 24 * j, 0)

    def add(self, tag, size, pc, addr, val):
        self.recs.append((tag, 0, size, pc, addr, val & 0xFFFF_FFFF_FFFF_FFFF))

    def slot(self, tag, a, v):
        self.add(tag, 8, 0x500 + tag, a, 0)
        self.add(tag, 8, 0x504 + tag, a + 8, v)
        self.add(tag, 1, 0x508 + tag, a + 16, 0)

    def push(self, v):
        d = len(self.stack)
        self.add(S.TAG_L, 8, 0x600, F + 8, P)
        self.add(S.TAG_L, 8, 0x604, F + 16, d)
        self.add(S.TAG_S, 8, 0x608, F + 16, d + 1)
        self.slot(S.TAG_S, P + 24 * d, v)
        self.stack.append(v)

    def pop(self):
        d = len(self.stack)
        self.add(S.TAG_L, 8, 0x700, F + 8, P)
        self.add(S.TAG_L, 8, 0x704, F + 16, d)
        self.slot(S.TAG_L, P + 24 * (d - 1), self.stack[-1])
        self.add(S.TAG_S, 8, 0x708, F + 16, d - 1)
        return self.stack.pop()

    def run(self, program, consts):
        truth, ip = [], 0
        for k, (op, u) in enumerate(program):
            truth.append((list(self.stack), list(self.loc)))
            self.add(N.TAG_B, 0, 0x3f0, 0, 0)
            self.add(S.TAG_L, 8, VPC, F, ip)
            self.add(S.TAG_L, 1, FETCH, CODE + ip, op)
            self.add(S.TAG_L, 1, DECODE, TABLE + op, op >> 4)
            for j, b in enumerate(u.to_bytes(3, "big") if LEN[op] == 4 else b""):
                self.add(S.TAG_L, 1, OPND, CODE + ip + 1 + j, b)
            self.add(S.TAG_S, 8, 0x800, 0x7300_0000 + 8 * (k % 64), k)   # allocator noise
            if op == PUSHC:
                self.push(consts[u])
            elif op == LDL:
                self.add(S.TAG_L, 8, 0x900, F + 32, Q)
                self.slot(S.TAG_L, Q + 24 * u, self.loc[u])
                self.push(self.loc[u])
            elif op == STL:
                v = self.pop()
                self.add(S.TAG_L, 8, 0x904, F + 32, Q)
                self.slot(S.TAG_S, Q + 24 * u, v)
                self.loc[u] = v
            elif op == ADD:
                b, a = self.pop(), self.pop()
                self.push(a + b)
            else:
                self.pop()
            ip += LEN[op]
            self.add(S.TAG_S, 8, 0x3f8, F, ip)
        return np.array(self.recs, dtype=N.DT), truth


def test_layout_and_state_recovery():
    consts = [3, 5, 7, 11]
    body = [(PUSHC, 0), (PUSHC, 1), (PUSHC, 2), (ADD, 0), (ADD, 0), (STL, 1), (LDL, 1),
            (LDL, 0), (ADD, 0), (STL, 2), (PUSHC, 3), (DROP, 0)]
    program = [(op, u) for _ in range(30) for op, u in body]
    rec, truth = Interp().run(program, consts)
    fetch = N.find_fetch(rec)
    assert fetch[0] == FETCH
    starts = N.segment(rec, FETCH)
    assert len(starts) == len(program)
    site, base, cov, ctx = S.find_vpc(rec, starts)
    assert (site, base, cov) == (VPC, CODE, 1.0) and set(ctx) == {F}
    operands = [u if LEN[op] == 4 else None for op, u in program]
    lay = S.learn_layout(rec, starts, ctx, operands)
    assert (lay["o_sp"], lay["o_p"], lay["stride"], lay["o_q"]) == (16, 8, 24, 32)
    assert lay["slot_fields"] == [(0, 8), (8, 8), (16, 1)]
    got = []

    def at(k, mem):
        d = S.cell(mem, F + lay["o_sp"])
        got.append([S.cell(mem, P + 24 * j + 8) for j in range(d)])

    S.Replay(rec, starts).run(at)
    assert got == [st for st, _ in truth]


def test_relocation_burst():
    recs = []
    for j in range(40):                              # memmove of 40 words by +0x1000
        recs.append((S.TAG_L, 0, 8, 0x10, 0x5000 + 8 * j, 1000 + j))
        recs.append((S.TAG_S, 0, 8, 0x14, 0x6000 + 8 * j, 1000 + j))
    rec = np.array(recs, dtype=N.DT)
    assert S.find_relocations(rec) == [(79, 0x5000, 0x5000 + 8 * 40, 0x1000)]


def test_events_interleave_calls_and_returns():
    st = lambda fid, d, stack: {"type": "step", "fid": fid, "depth": d, "stack": stack}  # noqa: E731
    steps = [st(0, 0, []), st(0, 0, [4]), st(1, 1, []), st(1, 1, [9]), st(0, 0, [9])]
    opened = [True, False, True, False, False]
    closed = [[], [], [], [], [7]]
    operands = [None, 0x000101, None, 1, None]      # the frame-ending step returns one value
    ev = S.build_events(steps, opened, closed, operands, [4], {})
    kinds = [(e["type"], e.get("args", e.get("result"))) for e in ev]
    assert kinds == [("call", [4]), ("step", None), ("step", None), ("call", [4]), ("step", None),
                     ("step", None), ("return", [9]), ("step", None), ("return", [])]


def test_calibration_pools_runs_and_breaks_the_stride_tie(tmp_path):
    consts = [3, 5, 7, 11]
    shallow = [(PUSHC, 0), (PUSHC, 1), (ADD, 0), (STL, 1), (LDL, 1), (DROP, 0)] * 30
    deep = [(PUSHC, 0), (PUSHC, 1), (PUSHC, 2), (PUSHC, 3), (ADD, 0), (ADD, 0), (ADD, 0),
            (STL, 1), (LDL, 1), (LDL, 0), (ADD, 0), (STL, 2)] * 30   # grows from depth 3
    paths = []
    for name, prog in (("shallow", shallow), ("deep", deep)):
        rec, _ = Interp().run(prog, consts)
        paths.append(tmp_path / f"{name}.bin")
        rec.tofile(paths[-1])
    # alone, the shallow run cannot tell the slot stride (24 and 32 explain it equally)
    rec = N.read_native(paths[0])
    starts = N.segment(rec, FETCH)
    _, _, _, ctx = S.find_vpc(rec, starts)
    ops = [u if LEN[op] == 4 else None for op, u in shallow]
    assert S.learn_layout(rec, starts, ctx, ops)["stride_ties"][:2] == [24, 32]
    lay = S.calibrate(paths)
    assert (lay["o_sp"], lay["o_p"], lay["stride"], lay["o_q"]) == (16, 8, 24, 32)
    assert lay["stride_ties"] == [24] and (lay["fetch_site"], lay["vpc_site"]) == (FETCH, VPC)
    assert lay["decoding"] == {"tag_field": 0, "payload_field": {"0": 1}}


def test_streaming_recovery_matches_the_vm_trace(tmp_path):
    import io
    import json
    consts = [3, 5, 7, 11]
    prog = [(PUSHC, 0), (PUSHC, 1), (PUSHC, 2), (PUSHC, 3), (ADD, 0), (ADD, 0), (ADD, 0),
            (STL, 1), (LDL, 1), (LDL, 0), (ADD, 0), (STL, 2)] * 20
    rec, truth = Interp().run(prog, consts)
    path = tmp_path / "t.bin"
    rec.tofile(path)
    frozen = S.calibrate([path])
    vm = tmp_path / "vm.jsonl"
    with open(vm, "w") as fh:
        fh.write(json.dumps({"type": "call", "fid": 0, "args": [], "depth": 0}) + "\n")
        ip = 0
        for (op, u), (stack, loc) in zip(prog, truth):
            raw = u.to_bytes(3, "big").hex() if LEN[op] == 4 else ""
            fh.write(json.dumps({"type": "step", "fid": 0, "ip": ip, "op": op, "raw": raw,
                                 "stack": stack, "locals": loc, "depth": 0}) + "\n")
            ip += LEN[op]
    labels = {"opcode_permutation": {}, "functions": [{"offset": 0, "func_id": 0}]}
    row = S.analyse_stream(io.BytesIO(rec.tobytes()), frozen, labels, vm, chunk=1000)
    assert row["segmentation_exact"] and row["visible_step_match"] == 1.0
    assert row == {**S.analyse_run(path, labels, frozen=frozen, vm_path=vm), "streamed": True}
