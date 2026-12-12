"""E6 feasibility study: recover the VM operand stack (L2 depth, L3 values) and the locals from a
native trace of the stripped binary, without symbols (docs/11_e6_native_stack.md).

Input (``native_pilot/e6_trace.sh``): per run a QEMU plugin trace with stores and 8-byte loads
(``<target>_input=<i>.bin``, targets ``leak`` and ``hard``) and the VM-level JSONL trace of the
same run (``vm_input=<i>.jsonl``, ground truth for scoring only).

Analyst procedure. It uses only the native trace; the VM source was read to know what to look
for, but no offset, stride, layout or opcode identity is taken from it -- each is a statistic of
the trace. S1 (fetch site, step segmentation) and S3 (operand bytes) are those of the pilot
(``ml.analysis.native_pilot``).

S4  *Virtual-PC cell.* The 8-byte load site whose value v satisfies ``fetch address - v = const``
    for the next fetch is the load of the virtual instruction pointer; the address it reads is
    the *context cell* F of the current VM frame (it changes on calls and returns).
S5  *Stack-pointer cell.* An 8-byte store that writes the previous value of its address +-1 is a
    counter update; the most frequent offset of such stores from F (F itself excluded) is the
    stack-pointer cell, at ``F + o_sp``. Depth before a step = its value at the fetch.
S6  *Stack array.* On steps where the depth grows, the stores of the handler are matched against
    ``P + s * d`` with P an 8-byte pointer loaded from ``F + o`` in the same step and d the depth
    before the step; the (o, s) pair that explains most such steps gives the array pointer and the
    slot stride (ties: the smallest stride, i.e. packed slots); the store offsets inside a slot
    (and their sizes) give the slot fields.
S7  *Value decoding.* The slot field with the fewest distinct values is the type tag; for each tag
    value the payload is the other field that varies most; a one-byte payload in {0, 1} is
    rendered as a boolean.
S8  *Locals.* A step with an operand u (S3, big-endian) that moves a slot between ``Q + s * u``
    and the top of the operand stack (equal field values; Q an 8-byte pointer loaded from
    ``F + o``, s the slot stride of S6) votes for o; the most voted o is the locals pointer. The
    locals count is the 8-byte cell right behind that pointer (Go slice header: pointer, length).
S9  *Calls.* The interpreter frames live on the goroutine stack, which the Go runtime moves when
    it grows: a burst of 8-byte stores that rewrite just-loaded values at a constant distance
    delta is a relocation, and every known context cell inside the copied range moves by delta.
    A step whose context cell is new opens a VM call; returning to an older cell closes the calls
    above it. The call depth is the nesting level; a function is named by its entry ip.
S10 *Events.* Steps, calls and returns in the dataset trace schema (``build_events``), compared
    field by field with the VM trace (``visible_step_match``, ``callret_events_match``).

All cells are read from a shadow memory replayed from the recorded loads and stores. A cell that
was never observed is taken as 0 (fresh Go heap memory is zeroed) and counted as a fallback.

    PYTHONPATH=. python -m ml.analysis.native_stack --events-dir native_pilot/out/e6/events
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml.analysis.native_pilot import (DT, TAG_B, TAG_L, bytecode_image, find_fetch, operand_lengths,
                                      read_native, read_vm, segment)
from ml.utils.logging import write_json

TAG_S = ord("S")
NEAR = 256            # context fields are searched within F +- NEAR bytes
STRIDES = range(8, 65, 8)
LOOKBACK = 48         # records searched before a fetch for the virtual-PC load
LEARN_STEPS = 2000    # the layout (S5-S8) is learned on this prefix of a run


def is_ptr(v: int) -> bool:
    return 0x10000 <= v < 0xFFFF_FFFF_FFFF


# ----------------------------------------------------------------------------------------- S4

def find_vpc(rec: np.ndarray, starts: np.ndarray,
             site: int | None = None) -> tuple[int, int, float, list[int | None]]:
    """(load site, code base, share of steps where the site was found, context cell per step).
    The site is learned from the ``LOOKBACK`` records before each fetch."""
    tag, size, pc = rec["tag"], rec["size"], rec["pc"]
    cand: Counter = Counter()
    for k, s in enumerate(starts.tolist()):
        fa = int(rec["addr"][s])
        lo = max(0, s - LOOKBACK)
        seen = set()
        for j in range(s - 1, lo - 1, -1):
            if tag[j] == TAG_L and size[j] == 8:
                if site is not None and pc[j] != site:
                    continue
                key = (int(pc[j]), fa - int(rec["val"][j]))
                if key not in seen:
                    seen.add(key)
                    cand[key] += 1
    (site, base), _ = cand.most_common(1)[0]
    # the context cell of step k: the last load of the site since the previous fetch; when an
    # interruption (GC, preemption) pushed it out of reach, the previous step's cell is kept
    hits = np.nonzero((tag == TAG_L) & (size == 8) & (pc == site))[0]
    cells: list[int | None] = []
    prev_start, found = -1, 0
    for s in starts.tolist():
        j = int(np.searchsorted(hits, s)) - 1
        if j >= 0 and hits[j] > prev_start:
            cells.append(int(rec["addr"][hits[j]]))
            found += 1
        else:
            cells.append(cells[-1] if cells else None)
        prev_start = s
    n = found
    return site, base, n / len(starts), cells


# ----------------------------------------------------------------------------------------- shadow

class Replay:
    """Iterate over the memory records in order, keeping a shadow memory {addr: (size, value)};
    ``at_step(k)`` is called right before the fetch of step k, ``on_access`` for every access with
    the previous shadow entry of the address."""

    CHUNK = 1 << 20

    def __init__(self, rec: np.ndarray, starts: np.ndarray):
        self.rec = rec                     # may be a read-only memmap; read chunk by chunk
        self.starts = starts.tolist()      # record indices of the fetches (memory records)

    def run(self, at_step, on_access=None) -> dict:
        mem: dict[int, tuple[int, int]] = {}
        k, n_steps = -1, len(self.starts)
        nxt_start = self.starts[0] if n_steps else -1
        for c0 in range(0, len(self.rec), self.CHUNK):
            ch = np.asarray(self.rec[c0:c0 + self.CHUNK])
            m = np.nonzero(ch["tag"] != TAG_B)[0]
            ch = ch[m]
            for i, t, sz, a, v in zip((m + c0).tolist(), ch["tag"].tolist(), ch["size"].tolist(),
                                      ch["addr"].tolist(), ch["val"].tolist()):
                while i == nxt_start:
                    k += 1
                    at_step(k, mem)
                    nxt_start = self.starts[k + 1] if k + 1 < n_steps else -1
                if on_access is not None and k >= 0:
                    on_access(k, t, a, sz, v, mem.get(a))
                mem[a] = (sz, v)
        while k + 1 < n_steps:
            k += 1
            at_step(k, mem)
        return mem


def cell(mem: dict, a: int, default: int | None = 0) -> int | None:
    e = mem.get(a)
    return e[1] if e is not None and e[0] == 8 else default


# ----------------------------------------------------------------------------------------- S5-S8

def learn_layout(rec: np.ndarray, starts: np.ndarray, ctx: list[int | None],
                 operands: list[int | None], max_steps: int = LEARN_STEPS,
                 fixed: dict | None = None) -> dict:
    """Learn o_sp, (o_p, stride, fields) of the stack and o_q of the locals from the first
    ``max_steps`` steps of one run. Parameters in ``fixed`` (keys ``o_sp``, ``o_p`` + ``stride``,
    ``slot_fields``) are taken as given instead of being chosen; the raw votes of every stage are
    returned under ``_votes`` so that :func:`calibrate` can pool them over runs."""
    fixed = fixed or {}
    if len(starts) > max_steps:
        rec, starts = rec[:starts[max_steps]], starts[:max_steps]
        ctx, operands = ctx[:max_steps], operands[:max_steps]
    rp = Replay(rec, starts)
    # S5: counter updates relative to the context cell
    counters: Counter = Counter()
    per_step: set = set()

    def on_acc5(k, t, a, sz, v, prev):
        f = ctx[k]
        if t != TAG_S or sz != 8 or f is None or prev is None or prev[0] != 8:
            return
        if abs(v - prev[1]) == 1 and a != f and abs(a - f) < NEAR and (k, a - f) not in per_step:
            per_step.add((k, a - f))
            counters[a - f] += 1

    if "o_sp" in fixed:
        o_sp = fixed["o_sp"]
    else:
        rp.run(lambda k, mem: None, on_acc5)
        if not counters:
            return {}
        o_sp = counters.most_common(1)[0][0]
    votes = {"o_sp": counters}

    # depth before every step, pointer candidates loaded per step, stores per step
    depth = [0] * len(starts)
    loaded_ptr: dict[int, dict[int, int]] = defaultdict(dict)
    stores: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    accesses: dict[int, list[int]] = defaultdict(list)

    def at6(k, mem):
        f = ctx[k]
        depth[k] = cell(mem, f + o_sp) if f is not None else 0

    def on_acc6(k, t, a, sz, v, prev):
        f = ctx[k]
        if f is None:
            return
        if t == TAG_L and sz == 8 and abs(a - f) < NEAR and is_ptr(v):
            loaded_ptr[k].setdefault(a - f, v)
        if t == TAG_S:
            stores[k].append((a, sz, v))
        accesses[k].append((a, sz, v))

    rp.run(at6, on_acc6)
    n = len(starts)
    grows = [k for k in range(n - 1) if ctx[k] is not None and ctx[k + 1] == ctx[k]
             and depth[k + 1] == depth[k] + 1 and depth[k] >= 1]
    # S6: pointer cell and stride that explain the stores of growing steps
    hits: Counter = Counter()
    for k in grows:
        addrs = {a for a, _, _ in stores[k]}
        for o, p in loaded_ptr[k].items():
            for s in STRIDES:
                if p + s * depth[k] in addrs:
                    hits[(o, s)] += 1
    votes["stride"] = hits
    if "stride" in fixed:
        o_p, stride = fixed["o_p"], fixed["stride"]
    elif not hits:
        return {"o_sp": o_sp, "_votes": votes}
    else:
        o_p, stride = pick_stride(hits)
    n_hit = hits.get((o_p, stride), 0)
    ties = sorted(s for (o, s), c in hits.items() if c == n_hit and o == o_p)
    fields: Counter = Counter()
    for k in grows:
        p = loaded_ptr[k].get(o_p)
        if p is None:
            continue
        lo = p + stride * depth[k]
        fields.update({(a - lo, sz) for a, sz, _ in stores[k] if lo <= a < lo + stride})
    votes.update(fields=fields, grows=len(grows))
    slot_fields = ([tuple(f) for f in fixed["slot_fields"]] if "slot_fields" in fixed else
                   sorted(f for f, c in fields.items() if c >= 0.5 * len(grows)))

    # S8: locals -- a slot at Q + stride * operand whose fields equal those of the stack slot
    # moved in the same step (load a local and push it, or pop and store it)
    lhits: Counter = Counter()
    lsteps = 0
    for k in range(n):
        u = operands[k]
        p = loaded_ptr[k].get(o_p)
        if u is None or p is None:
            continue
        lsteps += 1
        vals = {a: v for a, _, v in accesses[k]}
        tops = set()
        for j in (depth[k] - 1, depth[k]):
            t = tuple(vals.get(p + stride * j + f) for f, _ in slot_fields)
            if None not in t:
                tops.add(t)
        for o, q in loaded_ptr[k].items():
            if o != o_p and tuple(vals.get(q + stride * u + f) for f, _ in slot_fields) in tops:
                lhits[o] += 1
    runner = lambda c: c.most_common(2)[1][1] if len(c) > 1 else 0   # noqa: E731
    layout = {"o_sp": o_sp, "o_sp_votes": counters[o_sp], "o_sp_runner_up": runner(counters),
              "o_p": o_p, "stride": stride, "stride_votes": n_hit,
              "stride_runner_up": runner(hits), "stride_ties": ties, "grow_steps": len(grows),
              "slot_fields": slot_fields, "_votes": {**votes, "locals": lhits}}
    if lhits:
        o_q, nl = lhits.most_common(1)[0]
        layout.update(o_q=o_q, locals_stride=stride, locals_votes=nl,
                      locals_runner_up=runner(lhits), operand_steps=lsteps)
    return layout


def pick_stride(hits: Counter) -> tuple[int, int]:
    """(o_p, stride) with the most votes. Ties (a run whose stack never grows beyond two values
    cannot tell 24 from 32 or 40): the smallest stride wins, i.e. slots are assumed packed."""
    return max(hits.items(), key=lambda kv: (kv[1], -kv[0][1], -abs(kv[0][0])))[0]


def learn_decoding(slots: list[tuple]) -> dict:
    """S7: tag field and payload field per tag value from the observed slot contents."""
    if not slots:
        return {}
    nf = len(slots[0])
    distinct = [len({s[i] for s in slots}) for i in range(nf)]
    tag_i = int(np.argmin(distinct))
    payload = {}
    for t in sorted({s[tag_i] for s in slots}):
        sub = [s for s in slots if s[tag_i] == t]
        var = [(len({s[i] for s in sub}), i) for i in range(nf) if i != tag_i]
        payload[t] = max(var)[1]
    return {"tag_field": tag_i, "payload_field": payload}


def render(slot: tuple, dec: dict, sizes: list[int]):
    t = slot[dec["tag_field"]]
    i = dec["payload_field"].get(t)
    if i is None:
        i = max(dec["payload_field"].values(), default=0)
    v = slot[i]
    return bool(v) if sizes[i] == 1 and v in (0, 1) else int(np.int64(np.uint64(v)))


# ----------------------------------------------------------------------------------------- S9

def find_relocations(rec: np.ndarray, min_words: int = 32, window: int = 16) -> list[tuple]:
    """Bulk copies: bursts of 8-byte stores, each writing a value that one of the last ``window``
    8-byte loads read, at a constant distance delta. Returns (record index of the burst end, lo,
    hi, delta) for bursts of at least ``min_words`` words, lo/hi bounding the source range."""
    out = []
    recent: list[tuple[int, int]] = []
    cur = None                                     # [delta, count, lo, hi, last index]
    for c0 in range(0, len(rec), Replay.CHUNK):
        ch = np.asarray(rec[c0:c0 + Replay.CHUNK])
        m = np.nonzero(ch["size"] == 8)[0]
        ch = ch[m]
        for i, t, a8, v8 in zip((m + c0).tolist(), ch["tag"].tolist(),
                                ch["addr"].tolist(), ch["val"].tolist()):
            if t == TAG_L:
                recent.append((a8, v8))
                if len(recent) > window:
                    recent.pop(0)
                continue
            deltas = [a8 - a for a, v in recent if v == v8 and a8 != a]
            if cur is not None and cur[0] in deltas:
                a = a8 - cur[0]
                cur[1] += 1
                cur[2], cur[3], cur[4] = min(cur[2], a), max(cur[3], a + 8), i
                continue
            if cur is not None and cur[1] >= min_words:
                out.append((cur[4], cur[2], cur[3], cur[0]))
            if deltas:
                a = a8 - deltas[-1]
                cur = [deltas[-1], 1, a, a + 8, i]
            else:
                cur = None
    if cur is not None and cur[1] >= min_words:
        out.append((cur[4], cur[2], cur[3], cur[0]))
    return out


# ----------------------------------------------------------------------------------------- S10

def build_events(steps: list[dict], opened: list[bool], closed: list[list[int]],
                 operands: list[int | None], entry_args: list | None, fid_of_entry: dict) -> list[dict]:
    """Interleave call and return events with the recovered steps (dataset schema).

    Return values: the last step of a frame is its return instruction; its operand is taken as the
    number n of returned values, which are the top n stack values before it. Arguments of a nested
    call: the caller's depth drops by argc - n over the call, so argc = d(call step) - d(next
    caller step) + n and the arguments are the top argc values before the call step. The entry
    call's arguments are the input the analyst chose (attacker assumption A3)."""
    n = len(steps)
    nret = [0] * n
    events: list[dict] = []
    open_at: list[int] = []                        # step index that opened each live frame
    call_ev: list[dict] = []                       # call event of each live frame

    def close(k_next: int):
        k0, ce = open_at.pop(), call_ev.pop()
        last = k_next - 1
        r = operands[last] if operands[last] is not None and operands[last] <= 8 else 0
        st = steps[last]["stack"]
        res = st[len(st) - r:] if r else []
        events.append({"type": "return", "fid": ce["fid"], "depth": ce["depth"], "result": res})
        if k0 > 0 and k_next < n:                  # nested call: arguments from the caller's stack
            before = steps[k0 - 1]["stack"]
            argc = len(before) - len(steps[k_next]["stack"]) + len(res)
            ce["args"] = before[len(before) - argc:] if argc > 0 else []

    for k, st in enumerate(steps):
        for _ in closed[k]:
            close(k)
        if opened[k]:
            ce = {"type": "call", "fid": st["fid"], "depth": st["depth"],
                  "args": list(entry_args or []) if k == 0 else []}
            events.append(ce)
            open_at.append(k)
            call_ev.append(ce)
        events.append(st)
    while open_at:
        close(n)
    return events


# ----------------------------------------------------------------------------------------- run

def typed(v):
    return ("b", bool(v)) if isinstance(v, bool) else ("i", int(v))


def numeric(v):
    return int(v)


def prepare(native: Path, fetch_site: int | None = None, vpc_site: int | None = None) -> dict:
    """S1, S3 and S4 for one trace: step starts, fetch addresses, opcode bytes, operands, raw
    operand strings, virtual-PC site, code base and context cell per step. The fetch and
    virtual-PC sites are properties of the binary; when given (``calibrate``) they are not
    searched again, which also covers runs too short to show the fetch (pilot limitation)."""
    rec = np.memmap(native, dtype=DT, mode="r")      # traces can be several GB
    if fetch_site is None:
        f = find_fetch(rec)
        if f is None:
            return {"rec": rec, "starts": None}
        fetch_site = f[0]
    starts = segment(rec, fetch_site)
    if len(starts) == 0:
        return {"rec": rec, "starts": None}
    # S3 operand bytes (pilot procedure), operand as a big-endian integer
    addrs, ops = rec["addr"][starts], rec["val"][starts].astype(np.int64)
    lens = operand_lengths(rec, starts, addrs, ops)
    img = bytecode_image(rec, int(addrs.min()), int(addrs.max()) + 8)
    operands: list[int | None] = []
    raws: list[str] = []
    for a, o in zip(addrs.tolist(), ops.tolist()):
        L = lens.get(o, 1) - 1
        bs = [img.get(a + 1 + j) for j in range(L)]
        operands.append(int.from_bytes(bytes(bs), "big") if L and None not in bs else None)
        raws.append("".join("??" if b is None else f"{b:02x}" for b in bs))
    site, base, cov, ctx = find_vpc(rec, starts, vpc_site)
    return {"fetch_site": int(fetch_site), "rec": rec, "starts": starts, "addrs": addrs, "ops": ops, "operands": operands,
            "raws": raws, "site": site, "base": base, "cov": cov, "ctx": ctx}


def calibrate(paths: list[Path]) -> dict:
    """Learn the layout and the value decoding *once per binary*, pooling the votes of several
    runs stage by stage (S5, S6 pointer + stride, S6 fields, S8, S7); the result is applied
    unchanged to every run of that binary (``analyse_run(..., frozen=...)``)."""
    preps = [pr for pr in map(prepare, paths) if pr["starts"] is not None]
    args = lambda pr: (pr["rec"], pr["starts"], pr["ctx"], pr["operands"])   # noqa: E731
    fixed: dict = {}
    pooled: Counter = Counter()
    for pr in preps:
        pooled += learn_layout(*args(pr)).get("_votes", {}).get("o_sp", Counter())
    fixed["o_sp"] = pooled.most_common(1)[0][0]
    hits: Counter = Counter()
    for pr in preps:
        hits += learn_layout(*args(pr), fixed=fixed)["_votes"].get("stride", Counter())
    fixed["o_p"], fixed["stride"] = pick_stride(hits)
    n_hit = hits[(fixed["o_p"], fixed["stride"])]
    fields: Counter = Counter()
    grows = 0
    for pr in preps:
        v = learn_layout(*args(pr), fixed=fixed)["_votes"]
        fields += v["fields"]
        grows += v["grows"]
    fixed["slot_fields"] = sorted(f for f, c in fields.items() if c >= 0.5 * grows)
    lhits: Counter = Counter()
    for pr in preps:
        lhits += learn_layout(*args(pr), fixed=fixed)["_votes"]["locals"]
    layout = {**fixed, "locals_stride": fixed["stride"], "calibration_runs": [Path(p).name for p in paths],
              "fetch_site": max(preps, key=lambda pr: len(pr["starts"]))["fetch_site"],
              "vpc_site": max(preps, key=lambda pr: len(pr["starts"]))["site"],
              "grow_steps": grows, "stride_votes": n_hit,
              "stride_ties": sorted(st for (o, st), c in hits.items()
                                    if c == n_hit and o == fixed["o_p"])}
    if lhits:
        layout["o_q"] = lhits.most_common(1)[0][0]
        layout["locals_votes"] = lhits[layout["o_q"]]
    slots: list[tuple] = []
    for pr in preps:
        slots += recover(pr, layout)[1]
    dec = learn_decoding(slots)
    layout["decoding"] = {"tag_field": dec["tag_field"],
                          "payload_field": {str(k): v for k, v in dec["payload_field"].items()}}
    return layout


def snapshot(mem: dict, fc: int | None, lay: dict, raw_slots: list | None = None) -> dict:
    """VM state before a step, read from the shadow memory with a layout: context cell, depth,
    raw stack slots, raw locals slots and the number of never-observed cells read as 0."""
    fields = [tuple(f) for f in lay["slot_fields"]]
    stride = lay["stride"]

    def read_slot(a):
        out, miss = [], 0
        for off, sz in fields:
            e = mem.get(a + off)
            if e is None:
                miss += 1
                out.append(0)
            else:
                out.append(e[1] & ((1 << (8 * sz)) - 1))
        return tuple(out), miss

    snap = {"ctx": fc, "fallback": 0}
    if fc is None:
        return snap
    d = cell(mem, fc + lay["o_sp"], None)
    if d is None:
        d, snap["fallback"] = 0, 1
    p = cell(mem, fc + lay["o_p"], None)
    st = []
    if d > 4096 or (d and p is None):
        d, snap["fallback"] = 0, 1
    for j in range(d):
        slot, miss = read_slot(p + stride * j)
        snap["fallback"] += miss
        st.append(slot)
        if raw_slots is not None:
            raw_slots.append(slot)
    snap["depth"], snap["stack"] = d, st
    if "o_q" in lay:
        q = cell(mem, fc + lay["o_q"], None)
        nl = cell(mem, fc + lay["o_q"] + 8, None)
        snap["locals_n"] = nl
        loc = []
        if q is not None and nl is not None and 0 <= nl <= 4096:
            for j in range(nl):
                slot, miss = read_slot(q + lay["locals_stride"] * j)
                snap["fallback"] += miss
                loc.append(slot)
        snap["locals"] = loc
    return snap


def recover(pr: dict, lay: dict) -> tuple[list[dict], list[tuple]]:
    """Replay one trace with a layout: per step the snapshot (``snapshot``) before it, and every
    raw stack slot seen (for S7)."""
    snaps: list[dict] = []
    raw_slots: list[tuple] = []
    Replay(pr["rec"], pr["starts"]).run(
        lambda k, mem: snaps.append(snapshot(mem, pr["ctx"][k], lay, raw_slots)))
    return snaps, raw_slots


def analyse_run(native: Path, labels: dict, events_out: Path | None = None,
                entry_args: list | None = None, frozen: dict | None = None,
                vm_path: Path | None = None) -> dict:
    """Recover L2/L3 for one run and score it; optionally write the recovered events (S10).
    ``frozen``: a per-binary layout from :func:`calibrate` (otherwise learned on this run).
    ``vm_path``: the VM trace of the run (default: ``vm_input=<i>.jsonl`` beside the trace)."""
    vm_path = vm_path or native.parent / ("vm_input=" + native.stem.split("=")[1] + ".jsonl")
    vm = read_vm(vm_path)
    with open(vm_path, "r", encoding="utf-8") as fh:
        vm_calls = sum('"type":"call"' in line for line in fh)
    pr = (prepare(native, frozen["fetch_site"], frozen["vpc_site"]) if frozen is not None
          else prepare(native))
    rec, starts = pr["rec"], pr["starts"]
    row: dict = {"vm_steps": len(vm), "native_records": int(len(rec)),
                 "records_per_step": float(len(rec) / max(len(vm), 1))}
    if starts is None:
        return {**row, "fetch_found": False}
    row["segmentation_exact"] = bool(len(starts) == len(vm))
    if len(starts) != len(vm):
        return row
    addrs, ops, operands, raws = pr["addrs"], pr["ops"], pr["operands"], pr["raws"]
    site, base, ctx = pr["site"], pr["base"], pr["ctx"]
    row.update(vpc_site=hex(site), vpc_coverage=pr["cov"])
    lay = frozen if frozen is not None else learn_layout(rec, starts, ctx, operands)
    row["layout"] = {k: v for k, v in lay.items() if not k.startswith("_")} if frozen is None \
        else "frozen"
    if "stride" not in lay:
        return row
    sizes = [sz for _, sz in lay["slot_fields"]]
    snaps, raw_slots = recover(pr, lay)
    if frozen is not None:
        dec = {"tag_field": lay["decoding"]["tag_field"],
               "payload_field": {int(k): v for k, v in lay["decoding"]["payload_field"].items()}}
    else:
        dec = learn_decoding(raw_slots)
        row["decoding"] = {"tag_field": dec.get("tag_field"),
                           "payload_field": {str(k): v for k, v in dec.get("payload_field", {}).items()}}
    relocs = find_relocations(rec)
    return finish(row, snaps, dec, sizes, addrs, ops, operands, raws, base, starts, relocs,
                  labels, vm, vm_path, vm_calls, entry_args, events_out)


def finish(row: dict, snaps: list[dict], dec: dict, sizes: list[int], addrs, ops, operands,
           raws: list[str], base: int, starts, relocs: list[tuple], labels: dict, vm: list[dict],
           vm_path: Path, vm_calls: int, entry_args: list | None, events_out: Path | None) -> dict:
    """S9 (calls), S10 (events) and the scoring against the VM trace, shared by the batch
    (``analyse_run``) and the streaming (``analyse_stream``) recovery."""
    # S9 calls: frame stack over context cells, corrected for stack relocations
    row["relocations"] = len(relocs)
    frames: list[int] = []
    entry_of: dict[int, int] = {}
    call_depth: list[int] = []
    func_of: list[int] = []
    opened: list[bool] = []                        # step k opens a new frame
    closed: list[list[int]] = []                   # entries of the frames closed before step k
    ri = 0
    for k, sn in enumerate(snaps):
        while ri < len(relocs) and relocs[ri][0] < starts[k]:
            _, lo, hi, delta = relocs[ri]
            moved = {f: f + delta for f in frames if lo <= f < hi}
            frames = [moved.get(f, f) for f in frames]
            entry_of.update({moved[f]: entry_of[f] for f in moved})
            ri += 1
        c = sn["ctx"]
        if c in frames:
            closed.append([entry_of[f] for f in reversed(frames[frames.index(c) + 1:])])
            del frames[frames.index(c) + 1:]
            opened.append(False)
        else:
            closed.append([])
            frames.append(c)
            entry_of[c] = int(addrs[k]) - base
            opened.append(True)
        call_depth.append(len(frames) - 1)
        func_of.append(entry_of[c])

    # ------------------------------------------------------------------ scoring (VM trace)
    sem = {int(k): v for k, v in labels["opcode_permutation"].items()}
    ok_d, ok_s, ok_top, ok_loc, ok_cd = [], [], [], [], []
    ok_s_num, ok_loc_num = [], []
    slot_tot = slot_ok = 0
    by_op: dict[str, list] = defaultdict(lambda: [0, 0, 0, 0, 0])
    fid_pairs: set = set()
    fb = 0
    ok_vis = []
    steps_rec: list[dict] = []
    # S10 events in the dataset schema. fid: the analyst names a function by its entry offset;
    # it is translated to the VM's function index through the labels only so that the events can
    # be joined with the labels like the VM traces (an alignment for scoring, not a recovered fact)
    fid_of_entry = {f["offset"]: f["func_id"] for f in labels["functions"]}
    for k, (sn, ev) in enumerate(zip(snaps, vm)):
        rs = [render(s, dec, sizes) for s in sn.get("stack", [])]
        ts = ev["stack"] or []
        d_ok = sn.get("depth") == len(ts)
        s_ok = [typed(v) for v in rs] == [typed(v) for v in ts]
        ok_d.append(d_ok)
        ok_s.append(s_ok)
        ok_s_num.append([numeric(v) for v in rs] == [numeric(v) for v in ts])
        if ts:
            ok_top.append(bool(rs) and typed(rs[-1]) == typed(ts[-1]))
        slot_tot += len(ts)
        slot_ok += sum(typed(a) == typed(b) for a, b in zip(rs, ts))
        l_ok = True
        if "locals" in sn:
            rl = [render(s, dec, sizes) for s in sn["locals"]]
            tl = ev["locals"] or []
            l_ok = [typed(v) for v in rl] == [typed(v) for v in tl]
            ok_loc.append(l_ok)
            ok_loc_num.append([numeric(v) for v in rl] == [numeric(v) for v in tl])
        ok_cd.append(call_depth[k] == ev["depth"])
        fid_pairs.add((func_of[k], ev["fid"]))
        rl_vis = [render(s, dec, sizes) for s in sn.get("locals", [])]
        step = {"type": "step", "fid": fid_of_entry.get(func_of[k], -1),
                "ip": int(addrs[k]) - base - func_of[k], "op": int(ops[k]), "raw": raws[k],
                "stack": rs, "locals": rl_vis, "depth": call_depth[k]}
        vis = ("fid", "ip", "op", "raw", "depth")
        ok_vis.append(all(step[f] == ev[f] for f in vis)
                      and [typed(v) for v in rs] == [typed(v) for v in ts]
                      and [typed(v) for v in rl_vis] == [typed(v) for v in (ev["locals"] or [])])
        steps_rec.append(step)
        fb += sn["fallback"]
        b = by_op[sem.get(ev["op"], "?")]
        b[0] += 1
        b[1] += int(not d_ok)
        b[2] += int(not s_ok)
        b[3] += int(not l_ok)
        b[4] += int(not ok_vis[-1])
    fun = defaultdict(set)
    for a, b in fid_pairs:
        fun[a].add(b)
    row.update(
        depth_acc=float(np.mean(ok_d)), stack_exact_acc=float(np.mean(ok_s)),
        stack_numeric_acc=float(np.mean(ok_s_num)),
        top_acc=float(np.mean(ok_top)) if ok_top else None,
        slot_acc=float(slot_ok / slot_tot) if slot_tot else None,
        locals_exact_acc=float(np.mean(ok_loc)) if ok_loc else None,
        locals_numeric_acc=float(np.mean(ok_loc_num)) if ok_loc_num else None,
        call_depth_acc=float(np.mean(ok_cd)),
        visible_step_match=float(np.mean(ok_vis)),
        calls_recovered=int(sum(opened)), vm_calls=vm_calls,
        functions_consistent=bool(all(len(v) == 1 for v in fun.values())
                                  and len(fun) == len({b for _, b in fid_pairs})),
        steps_without_ctx=int(sum(s["ctx"] is None for s in snaps)),
        fallback_cells=int(fb),
        by_op={o: dict(zip(("steps", "depth_err", "stack_err", "locals_err", "visible_err"), v))
               for o, v in sorted(by_op.items())},
    )
    events = build_events(steps_rec, opened, closed, operands, entry_args, fid_of_entry)
    vm_ev = []
    with open(vm_path, "r", encoding="utf-8") as fh:
        for line in fh:
            e = json.loads(line)
            if e["type"] in ("call", "return"):
                vm_ev.append(e)
    rc = [e for e in events if e["type"] != "step"]
    row["callret_events_match"] = bool(
        len(rc) == len(vm_ev) and all(
            a["type"] == b["type"] and a["fid"] == b["fid"] and a["depth"] == b["depth"]
            and [typed(v) for v in a.get("args", a.get("result", []))]
            == [typed(v) for v in (b.get("args") if a["type"] == "call" else
                                   ([] if b.get("result") is None else [b["result"]]))]
            for a, b in zip(rc, vm_ev)))
    if events_out is not None:
        events_out.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if events_out.suffix == ".gz" else open
        with opener(events_out, "wt", encoding="utf-8") as fh:
            for e in events:
                fh.write(json.dumps(e, separators=(",", ":")) + "\n")
    return row


def analyse_stream(fh, frozen: dict, labels: dict, vm_path: Path,
                   events_out: Path | None = None, entry_args: list | None = None,
                   chunk: int = 1 << 16) -> dict:
    """The recovery of ``analyse_run`` in ONE pass over a record stream (e.g. the plugin writing
    into a pipe), so that no trace touches the disk. Needs a per-binary layout from
    ``calibrate``: fetch and virtual-PC sites, layout and decoding are fixed, everything else
    (steps, context cells, code base, operand lengths and bytes, snapshots, relocations) is
    computed on the fly exactly as in the batch functions."""
    fetch_site, vpc_site = frozen["fetch_site"], frozen["vpc_site"]
    vm = read_vm(vm_path)
    with open(vm_path, "r", encoding="utf-8") as f2:
        vm_calls = sum('"type":"call"' in line for line in f2)
    mem: dict[int, tuple[int, int]] = {}
    snaps: list[dict] = []
    starts: list[int] = []
    addrs: list[int] = []
    ops: list[int] = []
    steplen: list[int] = []                         # S3: furthest operand byte loaded per step
    img: dict[int, int] = {}                        # operand bytes loaded inside their step
    base_votes: Counter = Counter()
    vpc_found = 0
    last_vpc: tuple[int, int] | None = None         # vpc-site load since the previous fetch
    ctx: int | None = None
    cur_a = None
    recent: list[tuple[int, int]] = []              # S9 relocation bursts (find_relocations)
    burst = None
    relocs: list[tuple] = []
    i = 0
    buf = b""
    while True:
        data = fh.read(DT.itemsize * chunk)
        if not data:
            break
        buf += data
        n = len(buf) // DT.itemsize
        if n == 0:
            continue
        r = np.frombuffer(buf[:n * DT.itemsize], dtype=DT)
        buf = buf[n * DT.itemsize:]
        for t, sz, pc, a, v in zip(r["tag"].tolist(), r["size"].tolist(), r["pc"].tolist(),
                                   r["addr"].tolist(), r["val"].tolist()):
            if t == TAG_B:
                i += 1
                continue
            if t == TAG_L:
                if sz == 1 and pc == fetch_site:     # S1: a step starts
                    if last_vpc is not None:
                        ctx = last_vpc[0]
                        base_votes[a - last_vpc[1]] += 1
                        vpc_found += 1
                    last_vpc = None
                    snaps.append(snapshot(mem, ctx, frozen))
                    starts.append(i)
                    addrs.append(a)
                    ops.append(v)
                    steplen.append(1)
                    cur_a = a
                elif sz == 8 and pc == vpc_site:
                    last_vpc = (a, v)
                if cur_a is not None and cur_a < a < cur_a + 8:
                    steplen[-1] = max(steplen[-1], a + sz - cur_a)
                    for k in range(sz):
                        img[a + k] = (v >> (8 * k)) & 0xFF
            if sz == 8:                             # relocation bursts, as find_relocations
                if t == TAG_L:
                    recent.append((a, v))
                    if len(recent) > 16:
                        recent.pop(0)
                else:
                    deltas = [a - x for x, y in recent if y == v and a != x]
                    if burst is not None and burst[0] in deltas:
                        x = a - burst[0]
                        burst[1] += 1
                        burst[2], burst[3], burst[4] = min(burst[2], x), max(burst[3], x + 8), i
                    else:
                        if burst is not None and burst[1] >= 32:
                            relocs.append((burst[4], burst[2], burst[3], burst[0]))
                        burst = ([deltas[-1], 1, a - deltas[-1], a - deltas[-1] + 8, i]
                                 if deltas else None)
            mem[a] = (sz, v)
            i += 1
    if burst is not None and burst[1] >= 32:
        relocs.append((burst[4], burst[2], burst[3], burst[0]))
    row: dict = {"vm_steps": len(vm), "native_records": i,
                 "records_per_step": float(i / max(len(vm), 1)), "streamed": True,
                 "segmentation_exact": bool(len(starts) == len(vm))}
    if len(starts) != len(vm):
        return row
    base = base_votes.most_common(1)[0][0]
    row.update(vpc_site=hex(vpc_site), vpc_coverage=vpc_found / len(starts), layout="frozen")
    lens_by_op: dict[int, Counter] = defaultdict(Counter)
    for o, L in zip(ops, steplen):
        lens_by_op[o][L] += 1
    lens = {o: c.most_common(1)[0][0] for o, c in lens_by_op.items()}
    operands: list[int | None] = []
    raws: list[str] = []
    for a, o in zip(addrs, ops):
        L = lens.get(o, 1) - 1
        bs = [img.get(a + 1 + j) for j in range(L)]
        operands.append(int.from_bytes(bytes(bs), "big") if L and None not in bs else None)
        raws.append("".join("??" if b is None else f"{b:02x}" for b in bs))
    dec = {"tag_field": frozen["decoding"]["tag_field"],
           "payload_field": {int(k): v for k, v in frozen["decoding"]["payload_field"].items()}}
    sizes = [sz for _, sz in frozen["slot_fields"]]
    return finish(row, snaps, dec, sizes, np.array(addrs, dtype=np.uint64),
                  np.array(ops, dtype=np.int64), operands, raws, base, starts, relocs, labels,
                  vm, vm_path, vm_calls, entry_args, events_out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="native_pilot/out/e6")
    ap.add_argument("--builds", default="native_pilot/out/builds")
    ap.add_argument("--out", default="ml/results/analysis/native_stack_e6.json")
    ap.add_argument("--events-dir", default=None,
                    help="also write the recovered events as <dir>/<program>/<config>/seed=0/"
                         "<target>_input=<i>.jsonl (S10)")
    args = ap.parse_args()
    root, rows = Path(args.root), []
    for p in sorted(root.glob("traces/*/*/seed=*/*_input=*.bin")):
        rel = p.parent.relative_to(root / "traces")
        with open(Path(args.builds) / rel / "labels.json", "r", encoding="utf-8") as fh:
            labels = json.load(fh)
        r = {"program": rel.parts[0], "config": rel.parts[1], "target": p.name.split("_input")[0],
             "input": int(p.stem.split("=")[1])}
        ev_out = (Path(args.events_dir) / rel / (p.stem + ".jsonl")) if args.events_dir else None
        with open(Path(args.builds) / rel / "build.json", "r", encoding="utf-8") as fh:
            entry_args = json.load(fh)["inputs"][r["input"]]
        r.update(analyse_run(p, labels, ev_out, entry_args))
        rows.append(r)
        show = {k: v for k, v in r.items() if k not in ("layout", "by_op", "decoding")}
        print(json.dumps(show), flush=True)
        print("    layout", json.dumps(r.get("layout")), "decoding", json.dumps(r.get("decoding")))
        err = {o: v for o, v in r.get("by_op", {}).items() if any(v[k] for k in v if k != "steps")}
        if err:
            print("    errors", json.dumps(err))
    write_json(Path(args.out), {"runs": rows})


if __name__ == "__main__":
    main()
