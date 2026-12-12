"""Native-trace pilot analysis (ADR-033) on a synthetic interpreter trace."""
from __future__ import annotations

import numpy as np

from ml.analysis import native_pilot as N

CODE, TABLE = 0x10000, 0x20000
FETCH, DECODE, OPND = 0x400, 0x404, 0x408


def _trace(program, decode, noise_reads=64):
    """program: list of (opcode byte, operand bytes); executes it twice (a loop)."""
    recs = []
    add = lambda tag, size=0, pc=0, addr=0, val=0: recs.append((tag, 0, size, pc, addr, val))
    for k in range(noise_reads):                      # a start-up byte-stream decoder
        add(N.TAG_L, 1, 0x900, 0x50000 + k, k % 7)
        add(N.TAG_L, 1, 0x904, 0x60000 + k % 7, 0)
    for _ in range(2):
        ip = 0
        for op, operands in program:
            add(N.TAG_B, pc=0x3f0)                    # loop head
            add(N.TAG_L, 1, FETCH, CODE + ip, op)
            add(N.TAG_L, 1, DECODE, TABLE + op, decode[op])
            if operands:
                v = int.from_bytes(bytes(operands), "little")
                add(N.TAG_L, len(operands), OPND, CODE + ip + 1, v)
            add(N.TAG_B, pc=0x1000 + 0x40 * decode[op])  # handler of the semantic op
            ip += 1 + len(operands)
    return np.array(recs, dtype=N.DT)


def test_fetch_segmentation_and_handlers():
    decode = {0x21: 1, 0x99: 1, 0x42: 2, 0x10: 3}     # 0x21 and 0x99 duplicate one operation
    program = [(0x21, [0, 5]), (0x42, []), (0x99, [0, 7]), (0x10, [3, 0])] * 20
    rec = _trace(program, decode)
    pa, pb, base, n = N.find_fetch(rec)
    assert (pa, pb, base, n) == (FETCH, DECODE, TABLE, 2 * len(program))
    starts = N.segment(rec, pa)
    ops = rec["val"][starts].astype(np.int64)
    addrs = rec["addr"][starts]
    assert ops.tolist() == [op for op, _ in program] * 2
    lens = N.operand_lengths(rec, starts, addrs, ops)
    assert lens == {0x21: 3, 0x99: 3, 0x42: 1, 0x10: 3}
    cls = N.handler_classes([(rec, starts, ops)])
    assert cls[0x21] == cls[0x99] and len({cls[0x21], cls[0x42], cls[0x10]}) == 3


def test_short_runs_lose_the_fetch_to_startup_code():
    decode = {0x21: 1, 0x42: 2}
    rec = _trace([(0x21, [0, 5]), (0x42, [])] * 5, decode)   # 20 steps < 64 start-up reads
    assert N.find_fetch(rec)[0] != FETCH
