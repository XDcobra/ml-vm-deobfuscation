"""The behavior vector: the shared, permutation-invariant step representation (docs/05).

A step is described by what the instruction *did*, computed from two consecutive ``step``
records of the same frame (the tracer is pre-execution). The numeric value of ``phys_op`` is
never a feature; it is kept only as a grouping key for the T2 unit ``(build, byte)`` and is
replaced by a within-trace relative id for sequence models.

Everything in this module reads visible trace fields only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import visibility as vis
from .loader import Build

CACHE_VERSION = 3

# Coarse behavior classes (docs/05 lists 8; "nop" is added for steps with no visible effect).
CLASSES = ["push", "pop", "binary", "unary", "store", "branch_taken", "branch_fall",
           "callret", "nop"]
N_CLASSES = len(CLASSES)
C_PUSH, C_POP, C_BIN, C_UN, C_STORE, C_BRT, C_BRF, C_CALL, C_NOP = range(N_CLASSES)

PROBES_BIN = ["add", "sub", "mul", "div", "mod", "eq", "ne", "lt", "le", "gt", "ge", "and", "or"]
PROBES_UN = ["neg", "not"]

FEATURE_GROUPS: dict[str, list[str]] = {
    "shape": ["len1", "len2", "len3", "len4", "has_opnd", "opnd_u_log", "opnd_s16_sign",
              "opnd_s16_log"],
    "stack": ["dsp", "n_pop", "n_push", "push_int", "push_bool", "push_none", "sp_log"],
    "locals": ["loc_changed", "loc_idx", "new_local_eq_top", "opnd_eq_loc_idx"],
    "value": ["push_eq_local", "push_eq_local_idx", "push_eq_popped", "opnd_eq_push_local"],
    "control": ["taken", "jump_sign", "jump_log", "depth_up", "depth_down", "has_next"],
    "probes": [f"probe_{p}" for p in PROBES_BIN + PROBES_UN],
}
FEATURE_NAMES: list[str] = [n for g in FEATURE_GROUPS.values() for n in g]
DIM = len(FEATURE_NAMES)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}
GROUP_IDX = {g: [IDX[n] for n in names] for g, names in FEATURE_GROUPS.items()}

# Dataflow summaries (D3, hand-written analysis); NaN where not applicable.
DFLOW_NAMES = ["dead_store", "push_to_poponly", "pop_of_purepush", "push_to_deadstore"]

_MASK64 = (1 << 64) - 1


def _wrap(v: int) -> int:
    v &= _MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def _same(a: Any, b: Any) -> bool:
    """Type-strict equality (``True`` must not equal ``1``)."""
    return type(a) is type(b) and a == b


def _tdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _slog(v: float) -> float:
    return float(np.sign(v) * np.log1p(abs(v)))


@dataclass
class BehaviorTrace:
    """Per-step arrays of one run (all of length ``n`` steps)."""
    X: np.ndarray          # [n, DIM] float32 behavior vectors
    cls: np.ndarray        # [n] int8 coarse behavior class
    rel_id: np.ndarray     # [n] int32 order of first appearance of the byte in this trace
    phys_op: np.ndarray    # [n] int16 grouping key ONLY (never a feature)
    fid: np.ndarray        # [n] int32
    ip: np.ndarray         # [n] int32
    depth: np.ndarray      # [n] int32
    length: np.ndarray     # [n] int8 instruction length in bytes
    next_ip: np.ndarray    # [n] int32 ip of the next step in the same frame (-1 if none)
    opnd: np.ndarray       # [n] int64 raw operand as unsigned (-1 if none)
    pushed: np.ndarray     # [n] float64 signed-log of the pushed value (NaN if none)
    dflow: np.ndarray      # [n, 4] float32, see DFLOW_NAMES

    def __len__(self) -> int:
        return int(self.X.shape[0])


_FIELDS = ["X", "cls", "rel_id", "phys_op", "fid", "ip", "depth", "length", "next_ip", "opnd",
           "pushed", "dflow"]


def compute_behavior(events: list[dict[str, Any]]) -> BehaviorTrace:
    """Compute the behavior arrays for one visible-only event list, restricted to the current
    capability level (``ml.data.visibility``)."""
    events = vis.mask_events(events)
    steps: list[dict[str, Any]] = []
    nxt: list[int] = []
    dchg: list[int] = []
    ret_n: list[int] = []
    frame: list[int] = []
    last: dict[int, int] = {}
    act: dict[int, int] = {}
    n_act = 0
    for ev in events:
        kind = ev["type"]
        d = ev["depth"]
        if kind == "step":
            i = len(steps)
            steps.append(ev)
            nxt.append(-1)
            dchg.append(0)
            ret_n.append(0)
            if d not in act:
                act[d] = n_act
                n_act += 1
            frame.append(act[d])
            prev = last.get(d)
            if prev is not None:
                nxt[prev] = i
            last[d] = i
        elif kind == "call":
            last.pop(d, None)
            act[d] = n_act
            n_act += 1
            if d - 1 in last:
                dchg[last[d - 1]] = 1
        elif kind == "return":
            if d in last:
                dchg[last[d]] = -1
                ret_n[last[d]] = len(ev["result"])
                last.pop(d)
            act.pop(d, None)

    n = len(steps)
    X = np.zeros((n, DIM), dtype=np.float32)
    cls = np.zeros(n, dtype=np.int8)
    rel_id = np.zeros(n, dtype=np.int32)
    phys = np.zeros(n, dtype=np.int16)
    fid = np.zeros(n, dtype=np.int32)
    ip = np.zeros(n, dtype=np.int32)
    depth = np.zeros(n, dtype=np.int32)
    length = np.ones(n, dtype=np.int8)
    next_ip = np.full(n, -1, dtype=np.int32)
    opnd = np.full(n, -1, dtype=np.int64)
    pushed_v = np.full(n, np.nan, dtype=np.float64)
    n_pop_a = np.zeros(n, dtype=np.int32)
    n_push_a = np.zeros(n, dtype=np.int32)
    is_store = np.zeros(n, dtype=bool)
    is_read = np.zeros(n, dtype=bool)
    slot = np.full(n, -1, dtype=np.int64)

    first_seen: dict[int, int] = {}
    P0 = IDX["probe_add"]
    for i, s in enumerate(steps):
        st, loc, raw = s["stack"], s["locals"], s["raw"]
        op = int(s["op"])
        phys[i] = op
        rel_id[i] = first_seen.setdefault(op, len(first_seen))
        fid[i], ip[i], depth[i] = s["fid"], s["ip"], s["depth"]
        L = 1 + len(raw) // 2
        length[i] = min(L, 127)
        x = X[i]
        x[min(max(L, 1), 4) - 1] = 1.0
        ou = -1
        if raw and raw[0] == "?":            # operand bytes hidden: length known, value not
            x[IDX["has_opnd"]] = 1.0
        elif raw:
            ou = int(raw, 16)
            opnd[i] = min(ou, (1 << 62))
            s16 = ou & 0xFFFF
            if s16 >= 0x8000:
                s16 -= 0x10000
            x[IDX["has_opnd"]] = 1.0
            x[IDX["opnd_u_log"]] = np.log1p(ou)
            x[IDX["opnd_s16_sign"]] = float(np.sign(s16))
            x[IDX["opnd_s16_log"]] = np.log1p(abs(s16))
        x[IDX["sp_log"]] = np.log1p(len(st))
        x[IDX["depth_up"]] = 1.0 if dchg[i] > 0 else 0.0
        x[IDX["depth_down"]] = 1.0 if dchg[i] < 0 else 0.0

        j = nxt[i]
        taken = False
        changed = -1
        if j >= 0:
            s2 = steps[j]
            st2, loc2 = s2["stack"], s2["locals"]
            p = 0
            m = min(len(st), len(st2))
            while p < m and _same(st[p], st2[p]):
                p += 1
            popped, pushed = st[p:], st2[p:]
            next_ip[i] = s2["ip"]
            taken = s2["ip"] != s["ip"] + L
            x[IDX["has_next"]] = 1.0
            if taken:
                dist = s2["ip"] - (s["ip"] + L)
                x[IDX["taken"]] = 1.0
                x[IDX["jump_sign"]] = float(np.sign(dist))
                x[IDX["jump_log"]] = np.log1p(abs(dist))
            for k in range(min(len(loc), len(loc2))):
                if not _same(loc[k], loc2[k]):
                    changed = k
                    break
            if changed >= 0:
                x[IDX["loc_changed"]] = 1.0
                x[IDX["loc_idx"]] = (min(changed, 15) + 1) / 16.0
                x[IDX["new_local_eq_top"]] = 1.0 if st and _same(loc2[changed], st[-1]) else 0.0
                x[IDX["opnd_eq_loc_idx"]] = 1.0 if ou == changed else 0.0
        else:
            popped = st[len(st) - ret_n[i]:] if ret_n[i] else []
            pushed = []
        n_pop, n_push = len(popped), len(pushed)
        n_pop_a[i], n_push_a[i] = n_pop, n_push
        x[IDX["dsp"]] = float(np.clip(n_push - n_pop, -4, 4))
        x[IDX["n_pop"]] = min(n_pop, 4)
        x[IDX["n_push"]] = min(n_push, 4)
        if pushed and pushed[-1] is vis.HIDDEN:
            pass                             # stack depth visible, value hidden
        elif pushed:
            top = pushed[-1]
            if isinstance(top, bool):
                x[IDX["push_bool"]] = 1.0
                pushed_v[i] = float(top)
            else:
                x[IDX["push_int"]] = 1.0
                pushed_v[i] = _slog(float(top))
            for k, lv in enumerate(loc):
                if _same(lv, top):
                    x[IDX["push_eq_local"]] = 1.0
                    x[IDX["push_eq_local_idx"]] = (min(k, 15) + 1) / 16.0
                    break
            if 0 <= ou < len(loc) and _same(loc[ou], top):
                x[IDX["opnd_eq_push_local"]] = 1.0
            if any(_same(top, q) for q in popped):
                x[IDX["push_eq_popped"]] = 1.0
        else:
            x[IDX["push_none"]] = 1.0

        # arithmetic probes (hypothesis tests an analyst would run)
        if n_pop == 2 and n_push == 1:
            a, b, r = popped[0], popped[1], pushed[0]
            a_int = not isinstance(a, bool)
            b_int = not isinstance(b, bool)
            if a_int and b_int:
                if not isinstance(r, bool):
                    res = [r == _wrap(a + b), r == _wrap(a - b), r == _wrap(a * b),
                           b != 0 and r == _tdiv(a, b),
                           b != 0 and r == a - b * _tdiv(a, b)]
                    for q, ok in enumerate(res):
                        x[P0 + q] = 1.0 if ok else 0.0
                else:
                    res = [a == b, a != b, a < b, a <= b, a > b, a >= b]
                    for q, v in enumerate(res):
                        x[P0 + 5 + q] = 1.0 if r == v else 0.0
            elif not a_int and not b_int and isinstance(r, bool):
                x[P0 + 5] = 1.0 if r == (a == b) else 0.0
                x[P0 + 6] = 1.0 if r == (a != b) else 0.0
                x[P0 + 11] = 1.0 if r == (a and b) else 0.0
                x[P0 + 12] = 1.0 if r == (a or b) else 0.0
        elif n_pop == 1 and n_push == 1:
            a, r = popped[0], pushed[0]
            if not isinstance(a, bool) and not isinstance(r, bool):
                x[P0 + 13] = 1.0 if r == _wrap(-a) else 0.0
            elif isinstance(a, bool) and isinstance(r, bool):
                x[P0 + 14] = 1.0 if r == (not a) else 0.0

        store = changed >= 0 or (n_pop == 1 and n_push == 0 and L == 4 and 0 <= ou < len(loc)
                                 and dchg[i] == 0 and not taken)
        if store:
            is_store[i] = True
            slot[i] = changed if changed >= 0 else ou
        elif (n_pop == 0 and n_push == 1 and L == 4 and 0 <= ou < len(loc)
              and _same(loc[ou], pushed[0])):
            is_read[i] = True
            slot[i] = ou

        if dchg[i] != 0:
            c = C_CALL
        elif taken:
            c = C_BRT
        elif L == 3:
            c = C_BRF
        elif store:
            c = C_STORE
        elif n_pop == 2 and n_push == 1:
            c = C_BIN
        elif n_pop == 1 and n_push == 1:
            c = C_UN
        elif n_push > 0 and n_pop == 0:
            c = C_PUSH
        elif n_pop > 0 and n_push == 0:
            c = C_POP
        else:
            c = C_NOP
        cls[i] = c

    dflow = _dataflow(steps, frame, cls, n_pop_a, n_push_a, is_store, is_read, slot)
    return BehaviorTrace(X, cls, rel_id, phys, fid, ip, depth, length, next_ip, opnd, pushed_v,
                         dflow)


def _dataflow(steps, frame, cls, n_pop, n_push, is_store, is_read, slot) -> np.ndarray:
    """Dynamic liveness / producer-consumer summaries per step (D3)."""
    n = len(steps)
    out = np.full((n, len(DFLOW_NAMES)), np.nan, dtype=np.float32)
    if n == 0:
        return out
    by_frame: dict[int, list[int]] = {}
    for i, f in enumerate(frame):
        by_frame.setdefault(f, []).append(i)
    consumer = np.full(n, -1, dtype=np.int64)
    producer = np.full(n, -1, dtype=np.int64)   # producer of the last value a step popped
    for idxs in by_frame.values():
        # dead stores: backward scan, per local the next access kind
        nxt_acc: dict[int, str] = {}
        for i in reversed(idxs):
            k = int(slot[i])
            if is_store[i]:
                out[i, 0] = 0.0 if nxt_acc.get(k) == "r" else 1.0
                nxt_acc[k] = "w"
            elif is_read[i]:
                nxt_acc[k] = "r"
        # producer / consumer: shadow stack of producing step indices
        shadow: list[int] = []
        for i in idxs:
            sp = len(steps[i]["stack"])
            if len(shadow) > sp:
                del shadow[sp:]
            elif len(shadow) < sp:
                shadow.extend([-1] * (sp - len(shadow)))
            for _ in range(min(int(n_pop[i]), len(shadow))):
                p = shadow.pop()
                if p >= 0:
                    consumer[p] = i
                producer[i] = p
            shadow.extend([i] * int(n_push[i]))
    pure_push = (n_push == 1) & (n_pop == 0) & (cls == C_PUSH)
    pop_only = (cls == C_POP) & (n_pop == 1)
    for i in np.nonzero(pure_push)[0]:
        c = consumer[i]
        out[i, 1] = 1.0 if c >= 0 and pop_only[c] else 0.0
        out[i, 3] = 1.0 if c >= 0 and is_store[c] and out[c, 0] == 1.0 else 0.0
    for i in np.nonzero(pop_only)[0]:
        p = producer[i]
        out[i, 2] = 1.0 if p >= 0 and pure_push[p] else 0.0
    return out


# --------------------------------------------------------------------------------------
# build level (pooled over the input runs) + on-disk cache
# --------------------------------------------------------------------------------------

@dataclass
class BuildBehavior:
    """Behavior arrays of all runs of a build."""
    runs: list[BehaviorTrace]

    def concat(self, name: str) -> np.ndarray:
        arrs = [getattr(r, name) for r in self.runs]
        if not arrs:
            return np.zeros((0, DIM), dtype=np.float32) if name == "X" else np.zeros(0)
        return np.concatenate(arrs, axis=0)

    @property
    def run_index(self) -> np.ndarray:
        return np.concatenate([np.full(len(r), k, dtype=np.int32)
                               for k, r in enumerate(self.runs)]) if self.runs else np.zeros(0, np.int32)

    @property
    def n_steps(self) -> int:
        return sum(len(r) for r in self.runs)


def build_behavior(build: Build, cache_dir: Path | str | None = None,
                   content_hash: str = "nohash") -> BuildBehavior:
    """Behavior arrays for every run of ``build``; cached on disk when ``cache_dir`` is given.

    The cache is keyed by the dataset manifest's ``content_sha256`` and ``CACHE_VERSION``.
    """
    cache_file = None
    if cache_dir is not None:
        level = vis.current_level()
        sub = content_hash[:16] if level == vis.FULL else f"{content_hash[:16]}-{level}"
        cache_file = (Path(cache_dir) / f"behavior-v{CACHE_VERSION}" / sub
                      / build.program / build.config / f"seed={build.seed}.npz")
        if cache_file.exists():
            with np.load(cache_file) as z:
                offs = z["offsets"]
                return BuildBehavior([
                    BehaviorTrace(**{f: z[f][offs[k]:offs[k + 1]] for f in _FIELDS})
                    for k in range(len(offs) - 1)])
    runs = [compute_behavior(ev) for ev in build.traces()]
    bb = BuildBehavior(runs)
    if cache_file is not None and runs:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        offs = np.cumsum([0] + [len(r) for r in runs])
        # Write-then-rename: concurrent jobs may build the same entry; readers must never
        # see a partially written file.
        tmp = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, offsets=offs, **{f: bb.concat(f) for f in _FIELDS})
        os.replace(tmp, cache_file)
    return bb
