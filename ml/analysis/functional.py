"""E9 (ADR-035 follow-up): functional recovery -- does the attacker get back a *working function*?

T1 scores token similarity on 64-step windows. E9 asks the question an analyst cares about: does
the code the attacker reconstructs from the traces compute the same outputs as the original program
on inputs it has not observed? Design (docs/11, E9):

* **Observation.** The analyst runs the protected build on a set of observation inputs and records
  the trace (level L3: ip, opcode byte, operand bytes, stack, locals, call/return events).
* **Reconstruction** (per function, from the observation traces only):
  - *removal*: drop every site the attacker's T3 random forest flags as inserted (``is_noise``,
    threshold 0.5 as in E3); oracle: the label;
  - *naming*: name each opcode byte with the attacker's T2 random forest; oracle: the label.
    Without ``permute`` the canonical byte assignment is public (assumption A2), so naming is the
    oracle by construction;
  - *operands*: read off the trace (template): the constant of ``VM_IMM`` is the value it leaves
    on the stack, slots/callee/arity/return count are decoded from the operand bytes; oracle: the
    operands of the site's label record;
  - *control flow* (always from the trace, no oracle arm): every kept site is a node; its
    successors are the next kept sites of the same activation. A site named ``VM_BRT``/``VM_BRF``
    branches on the condition it pops (value seen on the stack before the step); a site with
    other names but several observed successors gets an inferred branch on the value it leaves on
    the stack (the removed code -- e.g. the state selection of flattening -- consumed it), which is
    popped. Directions that were never observed fall back to the static jump target from the
    operand bytes if that address is an observed kept site; otherwise they trap. This dynamic
    deflattening needs no dispatcher model: removed dispatcher steps are simply skipped.
  - Constant-decode and substitution spans are *not* folded: executing the decode sequence
    computes the same value, so folding is not needed for function.
* **Execution.** The recovered program is run by a Python interpreter with the exact minivm
  semantics (int64 wrap-around, Go division, kinded equality). The interpreter is validated on
  ``ir_true`` of every scored function against the trace outputs (must be 100 %), and the
  all-oracle cell on the observation inputs must reproduce every observed output.
* **Protocols** (input indices of a build, fixed random partition into four folds of three):
  ``all`` -- observe all 12, test the same 12 (stage errors only); ``heldout`` -- observe 9, test
  the 3 others (per fold); ``few`` -- observe 3, test the 9 others. Models: matched training on the
  training programs of the config (assumption A4), seeds 1-3; their features are computed on the
  observation runs only.
* **Repair arm** (added after the first full run, see docs/11 E9): the attacker runs the recovered
  program on each observation input in lockstep with its trace (site, stack depth and top before
  every kept step -- all visible at L3) and, at the first divergence, tries single changes near it
  (keep a removed site or two adjacent ones, drop the preceding kept site, keep the last removed
  store to a slot a diverging load read, rename a byte to its next T2 candidates); a change is
  accepted when the divergence moves later. Budget ``REPAIR_TRIALS`` rebuilds per build and fold.
  No labels are used.
* **Metrics** per config, protocol and cell (removal x naming x operands): share of correct
  outputs, share of builds whose every test output is correct, failure causes (unobserved path,
  missing function, runtime error, step budget, wrong output), Shapley attribution of the output
  accuracy over the three stages; coverage of the original instructions by the observation runs;
  mnemonic edit similarity of the recovered listing (address order, control ops removed) to
  ``ir_true``.
* **Correctness x cleanliness** (design revision 4, docs/11 E9): keeping every executed site is
  correct by construction, so output accuracy alone measures the damage of imperfect removal, not
  protection. Every label-free arm is also scored for *cleanliness* (labels, evaluation only:
  share of executed inserted sites kept, share of needed sites removed), and the headline is the
  *clean-correct accuracy*: correct outputs of reconstructions keeping at most ``CLEAN_X`` of the
  inserted sites (fixed before the rerun; ``CLEAN_SENS`` as sensitivity). Arms (``tradeoff``):
  the naive T3 threshold sweep ``SWEEP`` (keep-all .. 0.5), the repair arm, and the *verifying
  attacker* -- the repaired reconstruction if it is in lockstep with every observation run,
  otherwise keep-all with repaired names, then pruned with verification (:func:`prune`).

    PYTHONPATH=. python -m ml.analysis.functional --visibility L3 [--split val]
    # or sharded (identical results): --shard k/n per process, then --merge-shards n

Writes ``<results-dir>/analysis/functional_<level>[_<split>].json``.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations, product
from math import factorial
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from ml.data import visibility
from ml.data.behavior import BuildBehavior, build_behavior
from ml.data.features import SEMANTIC_OPS, extract, t2_build_table, t3_build_table
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs, is_noise, read_trace
from ml.eval.metrics import mean_std
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

SEEDS = (1, 2, 3)
STAGES = ("removal", "naming", "operands")
OPTIONS = {"removal": ("pred", "oracle"), "naming": ("pred", "oracle"),
           "operands": ("template", "oracle")}
BRANCHES = ("VM_BRT", "VM_BRF")
CONTROL = ("VM_GOTO", "VM_BRT", "VM_BRF", "VM_IDLE")
# config -> dataset holding it (builds are identical across datasets: build seeds do not depend on
# the config, ADR-032); the flattening configs are generated for E9 (dataset_func).
DATASETS = {"plain": "dataset_dose", "permute": "dataset_ladder", "junk": "dataset_ladder",
            "junk+opaque": "dataset_dose", "flatten": "dataset_func",
            "junk+opaque+flatten": "dataset_func", "junk+opaque+flatten+encode": "dataset_func",
            "full": "dataset_ladder", "full_extended": "dataset_ladder"}
PERMUTED = {"permute", "full", "full_extended"}
FOLD_SEED = 20261207
N_FOLDS = 4
REPAIR_TRIALS = 400     # cap of program rebuilds of the repair loop per build, protocol fold and seed
                        # (revision 5: the loop runs to a fixpoint; the cap is a safety net)
REPAIR_SEGMENT = 8      # removed sites tried per divergence
REPAIR_NAMES = 3        # T2 candidates per byte (first = the prediction)
REPAIR_SPANS = True     # also keep/drop whole decode spans as one change (revision 5: on by default)
SPAN_DECISIONS = True   # removal decisions made per decode span (keep the span if T3 keeps any step)
PRUNE_TRIALS = 200      # rebuilds of the verifying pruner per stage (three stages, revision 5)
PRUNE_MIN_P = 0.1       # sites with T3 probability below this are never proposed for removal
PRUNE_MAX_BATCH = 64    # largest batch of consecutive units tried as one removal
PRUNE_PASSES = 3        # passes over the units a previous pass skipped
SWEEP = (None, 0.99, 0.9, 0.7, 0.5)   # T3 removal thresholds of the naive sweep (None = keep all)
# Clean-recovery criterion, fixed before the redesigned run (docs/11 E9, revision 4): a
# reconstruction is clean if at most CLEAN_X of the executed inserted sites of the observation runs
# are still in it; CLEAN_SENS are reported as sensitivity.
CLEAN_X = 0.05
CLEAN_SENS = (0.01, 0.10)
DECODE_SHAPES = (["VM_IMM", "VM_IMM", "VM_SUMI"], ["VM_IMM", "VM_IMM", "VM_PRDI", "VM_IMM", "VM_SUMI"])
SITE = 1 << 20          # site code = fid * SITE + ip
END = -1                # successor code of "activation ended"
_M = 1 << 64
_H = 1 << 63


class Trap(Exception):
    """Execution left the recovered program (unobserved path, missing function, ...)."""

    def __init__(self, cause: str):
        super().__init__(cause)
        self.cause = cause


# --------------------------------------------------------------------------- semantics

def wrap(x: int) -> int:
    return ((x + _H) % _M) - _H


def _i(v) -> int:
    return 0 if v is None or type(v) is bool else v


def _b(v) -> bool:
    return v if type(v) is bool else False


def _eq(a, b) -> bool:
    if (a is None) or (b is None):
        return a is None and b is None
    if (type(a) is bool) != (type(b) is bool):
        return False
    return a == b


def go_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return wrap(q if (a < 0) == (b < 0) else -q)


def go_rem(a: int, b: int) -> int:
    return wrap(a - b * go_div(a, b)) if not (a == -_H and b == -1) else 0


BINARY = {
    "VM_SUMI": lambda a, b: wrap(_i(a) + _i(b)),
    "VM_DIFI": lambda a, b: wrap(_i(a) - _i(b)),
    "VM_PRDI": lambda a, b: wrap(_i(a) * _i(b)),
    "VM_TEQ": lambda a, b: _eq(a, b),
    "VM_TNE": lambda a, b: not _eq(a, b),
    "VM_TLT": lambda a, b: _i(a) < _i(b),
    "VM_TLE": lambda a, b: _i(a) <= _i(b),
    "VM_TGT": lambda a, b: _i(a) > _i(b),
    "VM_TGE": lambda a, b: _i(a) >= _i(b),
    "VM_LAND": lambda a, b: _b(a) and _b(b),
    "VM_LOR": lambda a, b: _b(a) or _b(b),
}


def execute(op: str, arg, stack: list, locals_: list, call) -> None:
    """Data effect of one non-control instruction (control flow is handled by the caller).
    ``call(fid, args)`` returns the callee's result list. Raises ``Trap('runtime')`` where minivm
    would fail (stack underflow, bad slot, division by zero)."""
    try:
        if op == "VM_IMM":
            stack.append(arg)
        elif op == "VM_LDL":
            if not 0 <= arg < len(locals_):
                raise Trap("runtime")
            stack.append(locals_[arg])
        elif op == "VM_STL":
            if not 0 <= arg < len(locals_):
                raise Trap("runtime")
            locals_[arg] = stack.pop()
        elif op in BINARY:
            b = stack.pop()
            a = stack.pop()
            stack.append(BINARY[op](a, b))
        elif op == "VM_QUOI" or op == "VM_REMI":
            b = _i(stack.pop())
            a = _i(stack.pop())
            if b == 0:
                raise Trap("runtime")
            stack.append(go_div(a, b) if op == "VM_QUOI" else go_rem(a, b))
        elif op == "VM_NEGI":
            stack.append(wrap(-_i(stack.pop())))
        elif op == "VM_LNOT":
            stack.append(not _b(stack.pop()))
        elif op == "VM_DROP":
            stack.pop()
        elif op == "VM_COPY":
            stack.append(stack[-1])
        elif op == "VM_INVK":
            fid, argc = arg
            if argc > len(stack):
                raise Trap("runtime")
            args = stack[len(stack) - argc:] if argc else []
            del stack[len(stack) - argc:]
            stack.extend(call(fid, args))
        # VM_IDLE, VM_STOP, VM_GOTO: no data effect
    except IndexError:
        raise Trap("runtime") from None


# ------------------------------------------------------------------ ir_true interpreter

class Budget:
    def __init__(self, n: int):
        self.left = n

    def tick(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise Trap("budget")


def run_ir(funcs: dict, fid: int, args: list, budget: Budget, depth: int = 0) -> list:
    """Run ``ir_true`` of function ``fid``. ``funcs[fid] = (ir_list, n_locals, n_returns)``."""
    if fid not in funcs or depth > 5000:
        raise Trap("missing")
    ir, n_locals, _ = funcs[fid]
    labels = {e["operands"][0]: k for k, e in enumerate(ir) if e["op"] == "VM_IDLE" and e.get("operands")}
    locals_ = list(args) + [0] * max(0, n_locals - len(args))
    stack: list = []
    pc = 0

    def call(f, a):
        return run_ir(funcs, f, a, budget, depth + 1)

    while pc < len(ir):
        budget.tick()
        e = ir[pc]
        op, ops = e["op"], e.get("operands") or []
        if op == "VM_BACK":
            n = ops[0] if ops else 0
            if n > len(stack):
                raise Trap("runtime")
            return stack[len(stack) - n:] if n else []
        if op == "VM_STOP":
            return []
        if op == "VM_GOTO":
            pc = labels[ops[0]]
            continue
        if op in BRANCHES:
            if not stack:
                raise Trap("runtime")
            c = _b(stack.pop())
            if c == (op == "VM_BRT"):
                pc = labels[ops[0]]
                continue
            pc += 1
            continue
        arg = (e.get("imm") if op == "VM_IMM" else ops[0] if op in ("VM_LDL", "VM_STL")
               else (ops[0], ops[1] if len(ops) > 1 else 0) if op == "VM_INVK" else None)
        execute(op, arg, stack, locals_, call)
        pc += 1
    return []


def ir_funcs(build) -> dict:
    out = {}
    for f in build.labels.raw.get("functions") or []:
        ir = f.get("ir_true") or []
        slots = [(e.get("operands") or [0])[0] for e in ir if e["op"] in ("VM_LDL", "VM_STL")]
        n = max([int(f.get("locals") or 0), int(f.get("params") or 0)] + [s + 1 for s in slots])
        out[int(f["func_id"])] = (ir, n, int(f.get("returns") or 0))
    return out


# ------------------------------------------------------------------------ run parsing

def enc(v) -> tuple[int, int]:
    if v is None:
        return 2, 0
    if type(v) is bool:
        return 1, int(v)
    return 0, int(v)


def dec(kind: int, val: int):
    return None if kind == 2 else bool(val) if kind == 1 else int(val)


@dataclass
class RunData:
    """Per-step arrays of one run (visible fields only) plus per-activation metadata."""
    site: np.ndarray
    op: np.ndarray
    raw: np.ndarray       # operand bytes as unsigned int (-1: none)
    act: np.ndarray       # activation index of the step
    tb: np.ndarray        # [n, 2] (kind, value) of the stack top before the step
    ta: np.ndarray        # [n, 2] stack top before the next step of the same activation
    sp: np.ndarray        # stack depth before the step
    nxt: np.ndarray       # next step of the same activation (-1: none)
    act_fid: np.ndarray
    act_nlocals: np.ndarray
    act_returns: np.ndarray
    args: list
    result: list
    n_steps: int


def parse_run(events: list[dict]) -> RunData:
    n = sum(1 for e in events if e["type"] == "step")
    site = np.zeros(n, np.int64)
    op = np.zeros(n, np.int32)
    raw = np.full(n, -1, np.int64)
    act = np.zeros(n, np.int32)
    tb = np.zeros((n, 2), np.int64)
    ta = np.zeros((n, 2), np.int64)
    ta[:, 0] = 2
    nxt = np.full(n, -1, np.int64)
    sp = np.zeros(n, np.int64)
    afid, anl, aret = [], [], []
    stack_ids: list[int] = []
    last: dict[int, int] = {}
    args, result = None, []
    k = 0
    for e in events:
        t = e["type"]
        if t == "call":
            a = len(afid)
            afid.append(int(e["fid"]))
            anl.append(0)
            aret.append(0)
            stack_ids.append(a)
            if args is None:
                args = list(e["args"])
        elif t == "return":
            if stack_ids:
                a = stack_ids.pop()
                aret[a] = len(e["result"])
                if not stack_ids:
                    result = list(e["result"])
        else:
            if not stack_ids:  # step outside any call (should not happen)
                stack_ids.append(len(afid))
                afid.append(int(e["fid"]))
                anl.append(0)
                aret.append(0)
            a = stack_ids[-1]
            st = e["stack"]
            top = enc(st[-1]) if st else (2, 0)
            p = last.get(a)
            if p is not None:
                ta[p] = top
                nxt[p] = k
            last[a] = k
            site[k] = int(e["fid"]) * SITE + int(e["ip"])
            op[k] = int(e["op"])
            r = e["raw"]
            raw[k] = int(r, 16) if r else -1
            act[k] = a
            tb[k] = top
            sp[k] = len(st)
            anl[a] = max(anl[a], len(e["locals"]))
            k += 1
    return RunData(site, op, raw, act, tb, ta, sp, nxt, np.array(afid, np.int64), np.array(anl, np.int64),
                   np.array(aret, np.int64), args or [], result, n)


# ----------------------------------------------------------------- observation graph

@dataclass
class Observation:
    """What the analyst saw of the kept sites in a set of observation runs."""
    edges: dict = field(default_factory=dict)    # src site -> Counter{(dst, tbk, tbv, tak, tav): n}
    entries: dict = field(default_factory=dict)  # fid -> Counter{site: n}
    imm: dict = field(default_factory=dict)      # site -> Counter{(kind, val): n}
    phys: dict = field(default_factory=dict)     # site -> (opcode byte, raw operand)
    nlocals: dict = field(default_factory=dict)  # fid -> max locals
    returns: dict = field(default_factory=dict)  # fid -> number of returned values
    after: dict = field(default_factory=dict)    # site -> Counter{byte of a removed step at its result depth}


def observe(runs: list[RunData], kept: np.ndarray) -> Observation:
    """``kept``: sorted array of kept site codes."""
    ob = Observation()
    for r in runs:
        for a, f in enumerate(r.act_fid.tolist()):
            ob.nlocals[f] = max(ob.nlocals.get(f, 0), int(r.act_nlocals[a]))
            ob.returns[f] = max(ob.returns.get(f, 0), int(r.act_returns[a]))
        if r.n_steps == 0:
            continue
        m = np.isin(r.site, kept)
        idx = np.nonzero(m)[0]
        if len(idx) == 0:
            continue
        a = r.act[idx]
        order = np.lexsort((idx, a))
        idx, a = idx[order], a[order]
        same = np.zeros(len(idx), bool)
        same[:-1] = a[1:] == a[:-1]
        first = np.ones(len(idx), bool)
        first[1:] = ~same[:-1]
        dst = np.full(len(idx), END, np.int64)
        dst[same] = r.site[idx[1:][same[:-1]]]
        rows = np.column_stack([r.site[idx], dst, r.tb[idx], r.ta[idx]])
        u, cnt = np.unique(rows, axis=0, return_counts=True)
        for row, c in zip(u.tolist(), cnt.tolist()):
            ob.edges.setdefault(row[0], Counter())[tuple(row[1:])] += c
        ent = np.column_stack([r.act_fid[a[first]], r.site[idx[first]]])
        u, cnt = np.unique(ent, axis=0, return_counts=True)
        for (f, s), c in zip(u.tolist(), cnt.tolist()):
            ob.entries.setdefault(f, Counter())[s] += c
        # immediate values (value left on the stack) and physical bytes per kept site
        sv = np.column_stack([r.site[idx], r.ta[idx]])
        u, cnt = np.unique(sv, axis=0, return_counts=True)
        for (s, k, v), c in zip(u.tolist(), cnt.tolist()):
            ob.imm.setdefault(s, Counter())[(k, v)] += c
        # Removed steps between a kept site and the next kept site of the activation that run at
        # the stack depth the site's result occupies, with that result on top: a removed branch
        # there decides on that value
        # (e.g. the state selection of flattening, possibly after a spill-fill pair). Each removed
        # step is owned by the last kept step before it in its activation.
        order_all = np.lexsort((np.arange(r.n_steps), r.act))
        kept_sorted = m[order_all]
        pos = np.where(kept_sorted, np.arange(r.n_steps), -1)
        owner_pos = np.maximum.accumulate(pos)
        act_sorted = r.act[order_all]
        own = owner_pos >= 0
        own[own] &= act_sorted[own] == act_sorted[owner_pos[own]]
        cand = own & ~kept_sorted
        if cand.any():
            j = order_all[cand]
            o = order_all[owner_pos[cand]]
            post = np.where(r.nxt[o] >= 0, r.sp[np.maximum(r.nxt[o], 0)], -1)
            # same depth and the same value: the branch tests the site's result (a value moved
            # through a spill-fill pair keeps both; an unrelated value reusing the slot rarely does)
            hit = (r.sp[j] == post) & np.all(r.tb[j] == r.ta[o], axis=1)
            if hit.any():
                u, cnt = np.unique(np.column_stack([r.site[o[hit]], r.op[j[hit]]]), axis=0,
                                   return_counts=True)
                for (si, oo), c in zip(u.tolist(), cnt.tolist()):
                    ob.after.setdefault(si, Counter())[oo] += c
        us, first_k = np.unique(r.site[idx], return_index=True)
        for s, j in zip(us.tolist(), first_k.tolist()):
            if s not in ob.phys:
                ob.phys[s] = (int(r.op[idx[j]]), int(r.raw[idx[j]]))
    return ob


# ------------------------------------------------------------------ recovered program

@dataclass
class Node:
    op: str
    arg: object
    kind: str              # seq | branch | infer | ret | end
    succ: int = END        # seq
    cmap: dict = field(default_factory=dict)   # branch/infer: encoded value -> successor
    taken: int | None = None    # branch fallback: static target (kept site) or None
    fall: int | None = None     # branch fallback: fall-through (kept site) or None


@dataclass
class Program:
    funcs: dict            # fid -> (entry site, nlocals, nreturns, {site: Node})


def _template_arg(op: str, raw: int, imm: Counter):
    if op == "VM_IMM":
        if not imm:
            return None
        (k, v), _ = imm.most_common(1)[0]
        return dec(k, v)
    r = max(raw, 0)
    if op in ("VM_LDL", "VM_STL"):
        return r
    if op == "VM_INVK":
        return (r >> 8, r & 0xFF)
    if op == "VM_BACK":
        return r & 0xFF
    return None


def _oracle_arg(op: str, ins: dict | None):
    if ins is None:
        return None
    o = ins.get("operands") or []
    if op == "VM_IMM":
        return ins.get("imm")
    if op in ("VM_LDL", "VM_STL"):
        return int(o[0]) if o else 0
    if op == "VM_INVK":
        return (int(o[0]) if o else 0, int(o[1]) if len(o) > 1 else 0)
    if op == "VM_BACK":
        return int(o[0]) if o else 0
    return None


def build_program(ob: Observation, names: dict, labels, operands: str) -> Program:
    """``names``: opcode byte -> mnemonic (the naming stage); ``operands``: template | oracle."""
    kept_by_fid: dict[int, set] = {}
    for s in ob.phys:
        kept_by_fid.setdefault(s // SITE, set()).add(s)
    funcs = {}
    for fid, entries in ob.entries.items():
        nodes = {}
        for s in kept_by_fid.get(fid, ()):
            byte, raw = ob.phys[s]
            op = names.get(byte, "VM_IDLE")
            if operands == "oracle":
                arg = _oracle_arg(op, labels.site(fid, s % SITE))
            else:
                arg = _template_arg(op, raw, ob.imm.get(s, Counter()))
            ed = ob.edges.get(s, Counter())
            dsts = Counter()
            for (d, *_), c in ed.items():
                dsts[d] += c
            if op == "VM_BACK":
                nodes[s] = Node(op, arg, "ret")
                continue
            if op in BRANCHES:
                cmap: dict = {}
                for (d, tbk, tbv, _, _), c in ed.items():
                    cmap.setdefault((tbk, tbv), Counter())[d] += c
                node = Node(op, arg, "branch",
                            cmap={k: v.most_common(1)[0][0] for k, v in cmap.items()})
                if raw >= 0:  # static fallback from the rel16 operand
                    rel = raw - 0x10000 if raw & 0x8000 else raw
                    ip = s % SITE
                    tgt, ft = fid * SITE + ip + 3 + rel, fid * SITE + ip + 3
                    node.taken = tgt if tgt in nodes or tgt in ob.phys else None
                    node.fall = ft if ft in ob.phys else None
                nodes[s] = node
                continue
            removed_branch = any(names.get(o) in BRANCHES for o in ob.after.get(s, ()))
            if len(dsts) <= 1 and not removed_branch:
                d = next(iter(dsts)) if dsts else END
                nodes[s] = Node(op, arg, "seq" if d != END else "end", succ=d)
                continue
            cmap = {}
            for (d, _, _, tak, tav), c in ed.items():
                cmap.setdefault((tak, tav), Counter())[d] += c
            nodes[s] = Node(op, arg, "infer", cmap={k: v.most_common(1)[0][0] for k, v in cmap.items()})
        entry = entries.most_common(1)[0][0]
        funcs[fid] = (entry, ob.nlocals.get(fid, 0), ob.returns.get(fid, 0), nodes)
    return Program(funcs)


class Lockstep:
    """Compares a recovered execution with the kept steps of an observation trace (site, stack
    depth and top of stack before each step); used by the attacker's repair loop."""

    def __init__(self, r: RunData, kept: np.ndarray):
        self.idx = np.nonzero(np.isin(r.site, kept))[0]
        self.site = r.site[self.idx].tolist()
        self.sp = r.sp[self.idx].tolist()
        self.tb = [tuple(x) for x in r.tb[self.idx].tolist()]
        self.i = 0

    def check(self, s: int, stack: list) -> None:
        i = self.i
        if (i >= len(self.site) or s != self.site[i] or len(stack) != self.sp[i]
                or enc(stack[-1] if stack else None) != (self.tb[i] if stack else (2, 0))):
            raise Trap("diverge")
        self.i += 1


def run_program(prog: Program, fid: int, args: list, budget: Budget, depth: int = 0,
                check: Lockstep | None = None) -> list:
    if fid not in prog.funcs or depth > 5000:
        raise Trap("missing")
    entry, n_locals, n_ret, nodes = prog.funcs[fid]
    locals_ = list(args) + [0] * max(0, n_locals - len(args))
    stack: list = []
    s = entry

    def call(f, a):
        return run_program(prog, f, a, budget, depth + 1, check)

    while True:
        budget.tick()
        if check is not None:
            check.check(s, stack)
        node = nodes.get(s)
        if node is None:
            raise Trap("unobserved")
        k = node.kind
        if k == "ret":
            n = node.arg if isinstance(node.arg, int) else 0
            if n > len(stack):
                raise Trap("runtime")
            return stack[len(stack) - n:] if n else []
        if k == "branch":
            if not stack:
                raise Trap("runtime")
            c = stack.pop()
            nxt = node.cmap.get(enc(c))
            if nxt is None:  # direction never observed: static fallback
                tk = _b(c) == (node.op == "VM_BRT")
                nxt = node.taken if tk else node.fall
                if nxt is None:
                    raise Trap("unobserved")
            if nxt == END:
                return stack[len(stack) - n_ret:] if n_ret and len(stack) >= n_ret else []
            s = nxt
            continue
        execute(node.op, node.arg, stack, locals_, call)
        if k == "seq":
            s = node.succ
        elif k == "end":
            return stack[len(stack) - n_ret:] if n_ret and len(stack) >= n_ret else []
        else:  # inferred branch on the value the instruction left
            if not stack:
                raise Trap("runtime")
            nxt = node.cmap.get(enc(stack.pop()))
            if nxt is None:
                raise Trap("unobserved")
            if nxt == END:
                return stack[len(stack) - n_ret:] if n_ret and len(stack) >= n_ret else []
            s = nxt


# ----------------------------------------------------------------------- repair loop

def decode_spans(runs: list[RunData], names: dict) -> list[tuple]:
    """Executed decode spans recognised from visible information only: consecutive steps of one
    activation whose T2 names form an encode template (:data:`DECODE_SHAPES`, visible in the
    attacker's training builds). Returns the static site tuples, deduplicated."""
    seen: dict = {}
    for r in runs:
        ops = [names.get(int(b)) for b in r.op.tolist()]
        acts, sites = r.act.tolist(), r.site.tolist()
        for pat in DECODE_SHAPES:
            n = len(pat)
            for i in range(r.n_steps - n + 1):
                if ops[i] == pat[0] and ops[i:i + n] == pat and acts[i] == acts[i + n - 1]:
                    u = tuple(sites[i:i + n])
                    seen.setdefault(frozenset(u), u)
    return list(seen.values())


def span_consistent(runs: list[RunData], kept: np.ndarray, names: dict) -> np.ndarray:
    """Removal decided per decode span instead of per step (attacker-side constant folding, no
    labels): a recognised span is kept whole if T3 keeps any of its steps. A partly removed span of
    a real constant computes a wrong value; a whole kept span of an inserted constant is removed
    later by the verifying pruner as one statement."""
    kp = set(kept.tolist())
    for u in decode_spans(runs, names):
        if kp.intersection(u):
            kp.update(u)
    return np.array(sorted(kp), np.int64)


def lockstep_failure(prog: Program, r: RunData, kept: np.ndarray) -> int | None:
    """``None`` if the recovered program follows the observation trace and returns its output;
    otherwise the trace index of the first kept step where it diverges (``n_steps`` if only the
    output is wrong)."""
    ls = Lockstep(r, kept)
    top = int(r.act_fid[0]) if len(r.act_fid) else 0
    try:
        out = run_program(prog, top, list(r.args), Budget(r.n_steps + 1000), 0, ls)
    except Trap:
        return int(ls.idx[ls.i]) if ls.i < len(ls.idx) else r.n_steps
    except RecursionError:
        return r.n_steps
    return None if same_result(out, r.result) else r.n_steps


def repair(obs_runs: list[RunData], kept0: np.ndarray, names0: dict, p_noise: dict,
           name_alts: dict, labels, max_trials: int | None = None,
           snaps: dict | None = None) -> tuple[np.ndarray, dict, int]:
    """Attacker's repair loop (no labels): run the recovered program on each observation input in
    lockstep with its trace; at the first divergence, try single changes near it -- keep a removed
    site of the preceding segment (most uncertain T3 decision first) or two adjacent ones, remove
    the preceding kept site or the diverging step itself, keep the last removed store to the slot a
    diverging load read, keep or drop a whole decode span (``REPAIR_SPANS``), or rename the opcode byte of the two steps around
    it to the next T2 candidates. A change is accepted when the divergence of this run moves later
    and no other observation run diverges earlier than before (revision 5; before, a fix for one run
    could break an earlier one). Passes over the runs repeat until a pass accepts nothing (fixpoint)
    or ``max_trials`` rebuilds are spent. Returns the repaired kept set, names, trials.
    With ``snaps`` (a dict whose keys are rebuild counts c < max_trials), ``snaps[c]`` is set to the
    (kept array, names) state after c rebuilds -- exactly what a run with ``max_trials=c`` returns,
    since the loop is deterministic and the cap only truncates it (budget curve, revision 6)."""
    max_trials = REPAIR_TRIALS if max_trials is None else max_trials
    names = dict(names0)
    if SPAN_DECISIONS:
        kept0 = span_consistent(obs_runs, kept0, names)
    kept = set(kept0.tolist())
    trials = 0

    def program(kp, nm):
        arr = np.array(sorted(kp), np.int64)
        return arr, build_program(observe(obs_runs, arr), nm, labels, "template")

    arr, prog = program(kept, names)
    base = lockstep_profile(prog, obs_runs, arr)
    progress = True
    while progress and trials < max_trials:
        progress = False
        for ri, r in enumerate(obs_runs):
            pos = None if base[ri] == float("inf") else int(base[ri])
            while pos is not None and trials < max_trials:
                kidx = np.nonzero(np.isin(r.site, arr))[0]
                before = kidx[kidx < pos]
                prev = int(before[-1]) if len(before) else -1
                lo = prev + 1
                seg = np.arange(lo, min(pos, r.n_steps))
                seg_sites = sorted({int(x) for x in r.site[seg].tolist()} - kept,
                                   key=lambda q: p_noise.get(q, 1.0))
                cands = [("keep", q) for q in seg_sites[:REPAIR_SEGMENT]]
                # two adjacent removed steps (e.g. VM_IMM; VM_STL of one statement) as one change
                seq = [int(x) for x in r.site[seg].tolist() if int(x) not in kept]
                pairs = []
                for u, v in zip(seq, seq[1:]):
                    if u != v and (u, v) not in pairs:
                        pairs.append((u, v))
                cands += [("keep2", u, v) for u, v in pairs[:REPAIR_SEGMENT]]
                # a wrong value read from a local: the last removed store to that slot before the
                # read (with the step before it, typically the value it stores) may be original code
                if prev >= 0 and names.get(int(r.op[prev])) == "VM_LDL":
                    slot = int(r.raw[prev])
                    for j in range(prev - 1, -1, -1):
                        if r.act[j] != r.act[prev]:
                            continue
                        sj = int(r.site[j])
                        if names.get(int(r.op[j])) == "VM_STL" and int(r.raw[j]) == slot:
                            if sj in kept:
                                break
                            cands.insert(0, ("keep", sj))
                            if j > 0 and int(r.site[j - 1]) not in kept:
                                cands.insert(0, ("keep2", int(r.site[j - 1]), sj))
                            break
                if REPAIR_SPANS:
                    # whole decode spans (review fix): a removed span of a real constant can only be
                    # restored as a unit -- keeping one or two of its steps leaves the divergence
                    # where it is, so the single changes above never accept it. Likewise a kept span
                    # of an inserted constant right before the divergence is dropped as a unit. The
                    # span shapes are the encode templates (visible in the attacker's training
                    # builds); the steps are matched by their T2 names, no labels.
                    rem = [j for j in seg.tolist() if int(r.site[j]) not in kept]
                    ops = [names.get(int(r.op[j])) for j in rem]
                    spans = []
                    for pat in DECODE_SHAPES:
                        n = len(pat)
                        for i in range(len(rem) - n + 1):
                            if ops[i:i + n] == pat and rem[i + n - 1] - rem[i] == n - 1:
                                spans.append((rem[i + n - 1], ("keepn", *[int(r.site[j]) for j in rem[i:i + n]])))
                    spans.sort(key=lambda x: -x[0])    # nearest to the divergence first
                    cands = [c for _, c in spans[:REPAIR_SEGMENT]] + cands
                    kb = [int(j) for j in before[-5:]]
                    kops = [names.get(int(r.op[j])) for j in kb]
                    for pat in DECODE_SHAPES:
                        n = len(pat)
                        if len(kb) >= n and kops[-n:] == pat and kb[-1] - kb[-n] == n - 1:
                            cands.append(("dropn", *[int(r.site[j]) for j in kb[-n:]]))
                if prev >= 0:
                    cands.append(("drop", int(r.site[prev])))
                # the diverging step itself, if kept: an inserted instruction whose operands were
                # removed (e.g. the remainder of an opaque predicate) fails right there
                if pos < r.n_steps and int(r.site[pos]) in kept:
                    cands.append(("drop", int(r.site[pos])))
                for k in (prev, pos):
                    if 0 <= k < r.n_steps:
                        byte = int(r.op[k])
                        cands += [("name", byte, alt) for alt in name_alts.get(byte, [])
                                  if alt != names.get(byte)]
                improved = False
                for c in cands:
                    if trials >= max_trials:
                        break
                    if snaps is not None and trials in snaps and snaps[trials] is None:
                        snaps[trials] = (arr, dict(names))
                    trials += 1
                    kp, nm = set(kept), dict(names)
                    if c[0] == "keep":
                        kp.add(c[1])
                    elif c[0] in ("keep2", "keepn"):
                        kp.update(c[1:])
                    elif c[0] == "drop":
                        kp.discard(c[1])
                    elif c[0] == "dropn":
                        kp.difference_update(c[1:])
                    else:
                        nm[c[1]] = c[2]
                    a2, p2 = program(kp, nm)
                    pos2 = lockstep_failure(p2, r, a2)
                    if not (pos2 is None or pos2 > pos):
                        continue
                    prof = lockstep_profile(p2, obs_runs, a2, base)
                    if prof is None:        # fixes this run but breaks another one earlier
                        continue
                    kept, names, arr, prog, base = kp, nm, a2, p2, prof
                    pos = None if prof[ri] == float("inf") else int(prof[ri])
                    improved = progress = True
                    break
                if not improved:
                    break
    if snaps is not None:   # stopped (fixpoint or cap) before reaching a checkpoint: final state
        for c in snaps:
            if snaps[c] is None:
                snaps[c] = (arr, dict(names))
    return arr, names, trials


# ------------------------------------------------------------------ verifying pruner

def lockstep_profile(prog: Program, runs: list[RunData], kept: np.ndarray,
                     base: list | None = None) -> list | None:
    """Per observation run the trace index of the first divergence (``inf`` = in lockstep and
    output correct). With ``base``, stops and returns ``None`` as soon as one run diverges earlier
    than in ``base`` (the change is rejected; most failing runs are cheap)."""
    # shortest runs first: a rejected change usually diverges there already
    order = sorted(range(len(runs)), key=lambda i: (base[i] if base is not None else 0, runs[i].n_steps))
    prof = [0.0] * len(runs)
    for i in order:
        pos = lockstep_failure(prog, runs[i], kept)
        v = float("inf") if pos is None else float(pos)
        if base is not None and v < base[i]:
            return None
        prof[i] = v
    return prof


def prune_units(runs: list[RunData], cand: set, p: dict) -> list[tuple]:
    """Candidate removal units (visible information only): within every maximal run of consecutive
    candidate steps of one activation, the minimal *stack-neutral* pieces -- from a step at depth d
    up to the first step after which the depth is d again (a statement such as ``IMM; STL``, an
    opaque guard ending in its branch, a dispatcher test) -- or the rest of the run if the depth
    never returns. Units are static site sets (order of first execution), deduplicated, ranked by
    their mean T3 probability (most confidently inserted first)."""
    seen: dict = {}
    for r in runs:
        if r.n_steps == 0:
            continue
        order = np.lexsort((np.arange(r.n_steps), r.act)).tolist()
        post = np.where(r.nxt >= 0, r.sp[np.maximum(r.nxt, 0)], -1).tolist()
        sites, acts, sp = r.site.tolist(), r.act.tolist(), r.sp.tolist()
        cur: list = []
        d0 = None
        prev_act = None
        for j in order:
            s, a = sites[j], acts[j]
            if s not in cand or (cur and a != prev_act):
                if cur:
                    u = tuple(dict.fromkeys(cur))
                    seen.setdefault(frozenset(u), u)
                cur, d0 = [], None
                if s not in cand:
                    prev_act = a
                    continue
            if not cur:
                d0 = sp[j]
            cur.append(s)
            prev_act = a
            if post[j] == d0:
                u = tuple(dict.fromkeys(cur))
                seen.setdefault(frozenset(u), u)
                cur, d0 = [], None
        if cur:
            u = tuple(dict.fromkeys(cur))
            seen.setdefault(frozenset(u), u)
    units = list(seen.values())
    units.sort(key=lambda u: (-float(np.mean([p.get(s, 0.0) for s in u])), u))
    return units


def slot_groups(runs: list[RunData], units: list[tuple], names: dict, p: dict) -> list[tuple]:
    """Units grouped by the local slots they access (visible: T2 name ``VM_LDL``/``VM_STL`` of the
    opcode byte and the slot in its operand bytes): for each (function, slot) touched by a unit, all
    units touching it, as one site set. Removes a variable with all its uses at once -- the state
    variable of a dispatcher, a scratch local of dummy code -- which no single statement can."""
    acc: dict = {}
    for r in runs:
        for s, b, raw in zip(r.site.tolist(), r.op.tolist(), r.raw.tolist()):
            if s not in acc and names.get(b) in ("VM_LDL", "VM_STL"):
                acc[s] = max(raw, 0)
    groups: dict = {}
    for u in units:
        for s in u:
            if s in acc:
                groups.setdefault((s // SITE, acc[s]), []).append(u)
    out: dict = {}
    for us in groups.values():
        if len(us) < 2:
            continue
        g = tuple(dict.fromkeys(x for u in us for x in u))
        out.setdefault(frozenset(g), g)
    res = list(out.values())
    res.sort(key=lambda g: (-float(np.mean([p.get(x, 0.0) for x in g])), g))
    return res


def prune(obs_runs: list[RunData], kept0: np.ndarray, names: dict, p: dict, labels,
          max_trials: int | None = None, min_p: float | None = None) -> tuple[np.ndarray, int, int]:
    """Verifying pruner (no labels): start from ``kept0`` (keep-everything, after the repair loop
    has fixed what it can) and remove candidate units, keeping a removal only if the rebuilt
    program stays in lockstep with every observation trace (no run diverges earlier than before).
    Stages: (1) statements (:func:`prune_units`, sites with T3 probability ``>= min_p``) one after
    another in descending order of that probability -- consecutive units are tried as one batch
    whose size doubles after an accepted removal and halves after a rejected one, a rejected single
    unit is skipped, and skipped units get further passes while a pass removes something;
    (2) the skipped statements grouped by the local slot they access (:func:`slot_groups`), one
    group at a time; (3) stage 1 again on what is still skipped. Each stage has its own budget of
    ``max_trials`` rebuilds (revision 5: with one shared budget, stage 1 spent it on the
    dispatcher's statements and stage 2, which removes the dispatcher's state variable as a unit,
    never ran). Returns the kept set, rebuilds used, the number of candidate statements, and
    whether a stage ran out of budget."""
    max_trials = PRUNE_TRIALS if max_trials is None else max_trials
    min_p = PRUNE_MIN_P if min_p is None else min_p
    kept = set(kept0.tolist())
    cand = {s for s in kept if p.get(s, 0.0) >= min_p}
    units = prune_units(obs_runs, cand, p)

    def program(kp):
        arr = np.array(sorted(kp), np.int64)
        return arr, build_program(observe(obs_runs, arr), names, labels, "template")

    arr, prog = program(kept)
    st = {"kept": kept, "base": lockstep_profile(prog, obs_runs, arr), "trials": 0, "limit": 0,
          "hit": False}

    def greedy(queue: list[tuple], passes: int, batch: bool) -> list[tuple]:
        for _ in range(passes):
            skipped: list[tuple] = []
            removed_any = False
            i, size = 0, 1
            while i < len(queue) and st["trials"] < st["limit"]:
                part = queue[i:i + size]
                rem = {x for u in part for x in u} & st["kept"]
                if not rem:
                    i += len(part)
                    continue
                st["trials"] += 1
                a2, p2 = program(st["kept"] - rem)
                prof = lockstep_profile(p2, obs_runs, a2, st["base"])
                if prof is not None:
                    st["kept"] = st["kept"] - rem
                    st["base"] = prof
                    removed_any = True
                    i += len(part)
                    size = min(2 * size, PRUNE_MAX_BATCH) if batch else 1
                elif size > 1:
                    size //= 2
                else:
                    skipped.append(queue[i])
                    i += 1
            skipped += queue[i:]
            if i < len(queue):
                st["hit"] = True
            if not removed_any or not skipped or st["trials"] >= st["limit"]:
                return skipped
            queue = skipped
        return queue

    st["limit"] = st["trials"] + max_trials
    left = greedy(units, PRUNE_PASSES, True)
    left = [u for u in left if set(u) & st["kept"]]
    if left:
        st["limit"] = st["trials"] + max_trials
        greedy(slot_groups(obs_runs, left, names, p), 1, False)
        left = [u for u in left if set(u) & st["kept"]]
        if left:
            st["limit"] = st["trials"] + max_trials
            greedy(left, PRUNE_PASSES, True)
    return np.array(sorted(st["kept"]), np.int64), st["trials"], len(units), st["hit"]


def dead_sinks(obs_runs: list[RunData], kept: set, names: dict, p: dict) -> list[tuple]:
    """Revision 8 (no labels): dead sinks of the *reconstruction* with their producers. A sink is a
    kept ``VM_STL`` to a (function, slot) that no kept ``VM_LDL`` reads, or a kept ``VM_DROP``; its
    unit is the sink plus the kept steps before it in the same activation, walking back along the
    kept subsequence of the first run that executes it until the step whose depth before equals the
    depth after the sink (the statement that computes the discarded value, e.g. a decode span and its
    store). Unlike :func:`prune_units`, the walk skips steps already removed, so a statement split by
    removed dispatcher code becomes one unit. Ranked by T3 probability of the sink, then site."""
    slot_of: dict = {}
    for r in obs_runs:
        for s, b, raw in zip(r.site.tolist(), r.op.tolist(), r.raw.tolist()):
            if s in kept and s not in slot_of and names.get(b) in ("VM_LDL", "VM_STL", "VM_DROP"):
                slot_of[s] = (names.get(b), s // SITE, max(raw, 0))
    read = {(f, sl) for op, f, sl in slot_of.values() if op == "VM_LDL"}
    sinks = [s for s, (op, f, sl) in slot_of.items()
             if op == "VM_DROP" or (op == "VM_STL" and (f, sl) not in read)]
    sinks.sort(key=lambda s: (-p.get(s, 0.0), s))
    units: dict = {}
    for sink in sinks:
        unit = [sink]
        for r in obs_runs:
            idx = np.flatnonzero(r.site == sink)
            if not len(idx):
                continue
            j = int(idx[0])
            act, d_after = int(r.act[j]), int(r.sp[j]) - 1
            ks = [k for k in np.flatnonzero(r.act[:j] == act).tolist() if int(r.site[k]) in kept]
            for k in reversed(ks):
                unit.append(int(r.site[k]))
                if int(r.sp[k]) == d_after:
                    break
            break
        u = tuple(dict.fromkeys(unit))
        units.setdefault(frozenset(u), u)
    return list(units.values())


def prune_dead(obs_runs: list[RunData], kept0: np.ndarray, names: dict, p: dict, labels,
               max_trials: int | None = None) -> tuple[np.ndarray, int, int, bool]:
    """Revision 8, stage 4 of the verifying pruner (no labels): dead-store and dead-value
    elimination on the reconstruction. Each unit of :func:`dead_sinks` is removed if no observation
    run then diverges earlier than before (lockstep, as :func:`prune`); passes repeat on the new
    reconstruction while one removes something (a removal can make another store dead). Budget
    ``max_trials`` rebuilds. Returns the kept set, rebuilds, sites removed, and whether the budget
    ran out with untried units."""
    max_trials = PRUNE_TRIALS if max_trials is None else max_trials
    kept = set(kept0.tolist())

    def program(kp):
        arr = np.array(sorted(kp), np.int64)
        return arr, build_program(observe(obs_runs, arr), names, labels, "template")

    arr, prog = program(kept)
    base = lockstep_profile(prog, obs_runs, arr)
    trials, hit, changed = 0, False, True
    while changed and not hit:
        changed = False
        for u in dead_sinks(obs_runs, kept, names, p):
            rem = set(u) & kept
            if not rem:
                continue
            if trials >= max_trials:
                hit = True
                break
            trials += 1
            a2, p2 = program(kept - rem)
            prof = lockstep_profile(p2, obs_runs, a2, base)
            if prof is not None:
                kept, base, changed = kept - rem, prof, True
    return np.array(sorted(kept), np.int64), trials, len(kept0) - len(kept), hit


def cleanliness(err: Counter) -> dict:
    """Label-based cleanliness of a removal (evaluation only) from :func:`removal_errors` counts:
    executed inserted sites kept and needed sites removed, as counts."""
    def tot(prefix):
        return sum(v for k, v in err.items() if k.startswith(prefix))
    return {"inserted": tot("inserted:"), "inserted_kept": tot("inserted_kept:"),
            "needed": tot("needed:"), "needed_removed": tot("needed_removed:"),
            **{k: err.get(k, 0) for k in ("steps_inserted", "steps_inserted_kept", "steps_needed",
                                          "steps_needed_removed")}}


def same_result(a: list, b: list) -> bool:
    return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))


def test_run(prog: Program, r: RunData) -> str:
    """``ok`` or the failure cause of the recovered program on one input run."""
    if not r.args and r.n_steps == 0:
        return "ok"
    top = int(r.act_fid[0]) if len(r.act_fid) else 0
    try:
        out = run_program(prog, top, list(r.args), Budget(r.n_steps + 1000))
    except Trap as t:
        return t.cause
    except RecursionError:
        return "budget"
    return "ok" if same_result(out, r.result) else "wrong"


# ------------------------------------------------------------------ structural measures

def listing_similarity(prog: Program, build) -> float:
    """Mnemonic edit similarity of the recovered listing (address order, control ops removed) to
    ``ir_true`` (labels; evaluation only), averaged over the functions of the program."""
    sims = []
    for f in build.labels.raw.get("functions") or []:
        fid = int(f["func_id"])
        truth = [e["op"] for e in f.get("ir_true") or [] if e["op"] not in CONTROL]
        rec = []
        if fid in prog.funcs:
            nodes = prog.funcs[fid][3]
            rec = [nodes[s].op for s in sorted(nodes) if nodes[s].op not in CONTROL]
        m = max(len(truth), len(rec))
        sims.append(1.0 if m == 0 else 1.0 - Levenshtein.distance(rec, truth) / m)
    return float(np.mean(sims)) if sims else float("nan")


def original_coverage(build, runs: list[RunData]) -> float:
    """Share of the original instructions (``ir_true`` uids, labels markers excluded) that at least
    one observation run executes (labels; evaluation only)."""
    want, seen = set(), set()
    for f in build.labels.functions:
        want |= {(f.func_id, e["uid"]) for e in f.ir_true if e["op"] != "VM_IDLE"}
    sites = np.unique(np.concatenate([r.site for r in runs])) if runs else np.zeros(0, np.int64)
    for s in sites.tolist():
        ins = build.labels.site(s // SITE, s % SITE)
        if ins is not None and ins.get("origin_uid") is not None:
            seen.add((s // SITE, ins["origin_uid"]))
    return len(seen & want) / len(want) if want else float("nan")


# ----------------------------------------------------------------------------- driver

def folds(n_inputs: int) -> list[list[int]]:
    perm = np.random.default_rng(FOLD_SEED).permutation(n_inputs)
    return [sorted(perm[k::N_FOLDS].tolist()) for k in range(N_FOLDS)]


def protocols(n_inputs: int) -> list[tuple[str, list[int], list[int]]]:
    """(protocol, observation inputs, test inputs)."""
    allx = list(range(n_inputs))
    out = [("all", allx, allx)]
    for f in folds(n_inputs):
        rest = [i for i in allx if i not in f]
        out.append(("heldout", rest, f))
        out.append(("few", f, rest))
    return out


def subst_encode_sites(build) -> set:
    """Sites of constant-decode spans that replace a ``VM_IMM`` of a substitution span.

    Label inconsistency (``full_extended``, subst before encode; root cause in the label writer
    ``minivm/tools/datagen/backend_minivm.go``): an encode span inherits the provenance of the
    ``VM_IMM`` it replaces (``ref = src``); a substitution ``VM_IMM`` is itself pass-inserted, so
    the span gets ``origin_uid = null`` (``is_noise``) and no ``subst_id`` although the
    substitution needs its value. The substitution group still lists the replaced ``VM_IMM`` uid,
    which no longer exists; its decode span sits right after the preceding (or right before the
    following) member of the group. Review fix: this replaces a neighbour heuristic that missed
    the ``mul_neg1`` scheme (``VM_IMM`` first in its span; 22 executed sites, training builds only)."""
    out = set()
    raw = {int(f["func_id"]): f for f in build.labels.raw.get("functions") or []}
    for f in build.labels.functions:
        ins = sorted(f.instructions, key=lambda x: x["byte_offset"])
        pos = {x["uid"]: k for k, x in enumerate(ins)}
        for g in raw.get(f.func_id, {}).get("substitutions") or []:
            span = g.get("span_uids") or []
            for k, u in enumerate(span):
                if u in pos:
                    continue
                if k > 0 and span[k - 1] in pos and pos[span[k - 1]] + 1 < len(ins):
                    x = ins[pos[span[k - 1]] + 1]
                elif k + 1 < len(span) and span[k + 1] in pos and pos[span[k + 1]] > 0:
                    x = ins[pos[span[k + 1]] - 1]
                else:
                    continue
                ei = x.get("encoded_immediate") or {}
                if x.get("origin") != "encode" or x.get("origin_uid") is not None:
                    continue
                for v in ei.get("span_uids") or []:
                    if v in pos:
                        out.add(f.func_id * SITE + int(ins[pos[v]]["byte_offset"]))
    return out


def oracle_kept(build, runs: list[RunData]) -> np.ndarray:
    """Oracle removal: keep every executed site that is not inserted code (``is_noise`` corrected
    for the decode spans of substitution constants, see :func:`subst_encode_sites`)."""
    sites = np.unique(np.concatenate([r.site for r in runs])) if runs else np.zeros(0, np.int64)
    fix = subst_encode_sites(build)
    keep = []
    for s in sites.tolist():
        ins = build.labels.site(s // SITE, s % SITE)
        if ins is not None and (not is_noise(ins) or s in fix):
            keep.append(s)
    return np.array(sorted(keep), np.int64)


def removal_errors(build, runs: list[RunData], okept: np.ndarray, kept: np.ndarray,
                   steps: dict | None = None) -> Counter:
    """Stage-error breakdown of a removal (labels; evaluation only): over the executed sites of
    ``runs``, needed sites (oracle kept) that are removed and inserted sites that are kept, by the
    label field ``origin``; decode spans of needed constants removed completely vs. partly. With
    ``steps`` (site -> executed steps in ``runs``) also the step-weighted totals ``steps_*``."""
    sites = np.unique(np.concatenate([r.site for r in runs])) if runs else np.zeros(0, np.int64)
    need, kp = set(okept.tolist()), set(kept.tolist())
    out: Counter = Counter()
    spans: dict = {}
    for s in sites.tolist():
        ins = build.labels.site(s // SITE, s % SITE)
        if ins is None:
            continue
        o = str(ins.get("origin", "?"))
        w = steps.get(s, 0) if steps is not None else 0
        if s in need:
            out[f"needed:{o}"] += 1
            out["steps_needed"] += w
            if s not in kp:
                out[f"needed_removed:{o}"] += 1
                out["steps_needed_removed"] += w
            ei = ins.get("encoded_immediate") or {}
            if o == "encode" and ei.get("span_uids"):
                spans.setdefault((s // SITE, tuple(ei["span_uids"])), []).append(s in kp)
        else:
            out[f"inserted:{o}"] += 1
            out["steps_inserted"] += w
            if s in kp:
                out[f"inserted_kept:{o}"] += 1
                out["steps_inserted_kept"] += w
    for ks in spans.values():
        out["needed_decode_spans"] += 1
        out["needed_decode_spans_removed_whole"] += not any(ks)
        out["needed_decode_spans_removed_part"] += any(ks) and not all(ks)
    return out


def oracle_names(build) -> dict:
    out = {}
    for f in build.labels.functions:
        for ins in f.instructions:
            out.setdefault(int(ins["physical_opcode"]), ins["semantic_op"])
    return out


def canonical_names(build) -> dict:
    """Without opcode remapping the byte assignment is the public canonical one (A2)."""
    return oracle_names(build)


def ir_validation(build, runs: list[RunData]) -> tuple[int, int]:
    funcs = ir_funcs(build)
    ok = 0
    for r in runs:
        top = int(r.act_fid[0]) if len(r.act_fid) else 0
        try:
            out = run_ir(funcs, top, list(r.args), Budget(10 * r.n_steps + 10_000))
            ok += same_result(out, r.result)
        except (Trap, RecursionError):
            pass
    return ok, len(runs)


def shapley(values: dict) -> dict:
    m = len(STAGES)
    out = {}
    for s in STAGES:
        rest = [t for t in STAGES if t != s]
        phi = 0.0
        for k in range(m):
            w = factorial(k) * factorial(m - k - 1) / factorial(m)
            for sub in combinations(rest, k):
                on = frozenset(sub)
                phi += w * (values[on | {s}] - values[on])
        out[s] = phi
    return out


def cell_key(cell: dict) -> str:
    return ",".join(f"{s}={cell[s]}" for s in STAGES)


def clean_share(r: dict) -> float:
    """Share of the executed inserted sites kept (0 if no inserted site executed: nothing to remove;
    reported separately as ``no_inserted``)."""
    return r["inserted_kept"] / r["inserted"] if r["inserted"] else 0.0


def purity_share(r: dict) -> float:
    """Share of inserted sites among the kept sites (review S1: the share of inserted sites kept is
    taken over a denominator that grows with the protection; this one does not)."""
    kept = r["inserted_kept"] + r["needed"] - r["needed_removed"]
    return r["inserted_kept"] / kept if kept else 0.0


def step_share(r: dict) -> float:
    """Step-weighted share of inserted code kept (review M2: a hot dispatcher kept at a few sites)."""
    return r["steps_inserted_kept"] / r["steps_inserted"] if r["steps_inserted"] else 0.0


def aggregate_clean(clean: dict, seeds: list[int], programs: list[str]) -> dict:
    """Per arm and protocol (mean +- std over seeds): output accuracy; pooled share of executed
    inserted sites kept and of needed sites removed; clean-correct accuracy at CLEAN_X and
    CLEAN_SENS (correct outputs of reconstructions whose inserted share is at most x, over all test
    outputs); share of clean and of verified reconstructions; per program; pruner statistics."""
    out: dict = {}
    for arm, proto in sorted({(a, p) for a, p, _ in clean}):
        per = [clean[(arm, proto, s)] for s in seeds]
        def m(f):
            return mean_std([float(f(rs)) for rs in per])
        e = {"output_accuracy": m(lambda rs: sum(r["ok"] for r in rs) / sum(r["n"] for r in rs)),
             "inserted_kept": m(lambda rs: sum(r["inserted_kept"] for r in rs)
                                / max(sum(r["inserted"] for r in rs), 1)),
             "needed_removed": m(lambda rs: sum(r["needed_removed"] for r in rs)
                                 / max(sum(r["needed"] for r in rs), 1)),
             "n_reconstructions": len(per[0])}
        if all(r["verified"] is not None for rs in per for r in rs):
            e["verified"] = m(lambda rs: np.mean([r["verified"] for r in rs]))
        for x in (CLEAN_X, *CLEAN_SENS):
            e[f"clean_correct@{x}"] = m(lambda rs: sum(r["ok"] for r in rs if clean_share(r) <= x)
                                        / sum(r["n"] for r in rs))
            e[f"clean@{x}"] = m(lambda rs: np.mean([clean_share(r) <= x for r in rs]))
        # sensitivity of the cleanliness measure (review S1/M2), at CLEAN_X
        e["inserted_share_of_kept"] = m(lambda rs: sum(r["inserted_kept"] for r in rs) / max(sum(
            r["inserted_kept"] + r["needed"] - r["needed_removed"] for r in rs), 1))
        e["steps_inserted_kept"] = m(lambda rs: sum(r["steps_inserted_kept"] for r in rs)
                                     / max(sum(r["steps_inserted"] for r in rs), 1))
        e[f"clean_correct_purity@{CLEAN_X}"] = m(lambda rs: sum(r["ok"] for r in rs if purity_share(r) <= CLEAN_X)
                                                 / sum(r["n"] for r in rs))
        e[f"clean_correct_steps@{CLEAN_X}"] = m(lambda rs: sum(r["ok"] for r in rs if step_share(r) <= CLEAN_X)
                                                / sum(r["n"] for r in rs))
        e["no_inserted"] = m(lambda rs: np.mean([r["inserted"] == 0 for r in rs]))
        e["rowless_sites"] = m(lambda rs: np.mean([r.get("rowless", 0) for r in rs]))
        if all("trials" in r for rs in per for r in rs):
            tr = [r["trials"] for rs in per for r in rs]
            e["trials_quantiles"] = [float(np.percentile(tr, q)) for q in (50, 90, 100)]
            e["trials_mean"] = m(lambda rs: np.mean([r["trials"] for r in rs]))
            e["trials_at_limit"] = m(lambda rs: np.mean([bool(r.get("at_limit")) for r in rs]))
        e["per_program"] = {p: {"output_accuracy": float(np.mean([
            sum(r["ok"] for r in rs if r["program"] == p) / max(sum(r["n"] for r in rs if r["program"] == p), 1)
            for rs in per])), f"clean_correct@{CLEAN_X}": float(np.mean([
            sum(r["ok"] for r in rs if r["program"] == p and clean_share(r) <= CLEAN_X)
            / max(sum(r["n"] for r in rs if r["program"] == p), 1) for rs in per])),
            "inserted_kept": float(np.mean([sum(r["inserted_kept"] for r in rs if r["program"] == p)
                                            / max(sum(r["inserted"] for r in rs if r["program"] == p), 1)
                                            for rs in per]))} for p in programs}
        for x in CLEAN_SENS:   # purity sensitivity (revision 8, review A3)
            e[f"clean_correct_purity@{x}"] = m(lambda rs: sum(r["ok"] for r in rs if purity_share(r) <= x)
                                               / sum(r["n"] for r in rs))
        if arm.split("@")[0] in ("verify", "verify_dse"):
            e["start_repair"] = m(lambda rs: np.mean([r["start"] == "repair" for r in rs]))
            e["units_mean"] = m(lambda rs: np.mean([r["units"] for r in rs]))
            e["repair_trials_mean"] = m(lambda rs: np.mean([r["repair_trials"] for r in rs]))
        out.setdefault(arm, {})[proto] = e
    return out


def collect(config: str, ds: Dataset, hp: dict, seeds: list[int], split: str, jobs: int,
            limit: int = 0, shard: tuple[int, int] = (0, 1)) -> dict:
    """Run every arm on the builds of ``split`` (or shard ``k`` of ``n`` of them) and return the raw
    accumulators; :func:`merge_acc` combines shards, :func:`summarize` aggregates."""
    builds = {s: ds.builds(s, [config]) for s in SPLITS}
    if limit:  # smoke runs only (--limit-builds); stored results use every build
        builds[split] = builds[split][:limit]
    programs = sorted({b.program for b in builds[split]})
    n_builds = len(builds[split])
    k, n_shards = shard
    builds[split] = builds[split][k::n_shards]
    assert_disjoint_programs(builds["train"], builds["val"], builds["test"])
    tr2 = extract(builds["train"], "t2", CACHE_DIR, ds.content_hash)
    tr3 = extract(builds["train"], "t3", CACHE_DIR, ds.content_hash)
    models = {}
    for seed in seeds:
        set_seed(seed)
        t2 = (ClassicalModel("random_forest", seed=seed, n_jobs=jobs, **hp).fit(
            tr2.X, tr2.y["semantic_op"]) if config in PERMUTED else None)
        t3 = ClassicalModel("random_forest", seed=seed, n_jobs=jobs, **hp).fit(tr3.X, tr3.y["is_noise"])
        models[seed] = (t2, t3)
    cells = [dict(zip(STAGES, v)) for v in product(*(OPTIONS[s] for s in STAGES))]
    # per (cell, seed, protocol): list of outcome strings; per build exactness
    outcomes: dict = {}
    exact: dict = {}
    struct: dict = {}
    cover: dict = {}
    ir_ok = ir_n = 0
    sanity_fail = 0
    per_prog: dict = {}
    trials_used: dict = {}
    rerr: dict = {}
    clean: dict = {}
    for b in builds[split]:
        t_build = time.time()
        bb = build_behavior(b, CACHE_DIR, ds.content_hash)
        runs = [parse_run(ev) for ev in b.traces()]
        assert len(runs) == len(bb.runs), b.key
        ok, n = ir_validation(b, runs)
        ir_ok += ok
        ir_n += n
        onames = oracle_names(b)
        okept_all = oracle_kept(b, runs)
        for proto_i, (proto, obs, test) in enumerate(protocols(len(runs))):
            obs_runs = [runs[i] for i in obs]
            sub = BuildBehavior([bb.runs[i] for i in obs])
            tab2 = t2_build_table(b, sub) if config in PERMUTED else None
            tab3 = t3_build_table(b, sub)
            cover.setdefault(proto, []).append(original_coverage(b, obs_runs))
            okept = okept_all[np.isin(okept_all, np.unique(np.concatenate([r.site for r in obs_runs])))]
            variants = {}
            for seed in seeds:
                t2, t3 = models[seed]
                alts: dict = {}
                if config in PERMUTED and len(tab2):
                    pr = t2.predict_proba(tab2.X)
                    top = np.argsort(-pr, axis=1)[:, :REPAIR_NAMES]
                    cls = [SEMANTIC_OPS[int(k)] for k in t2.classes_]
                    bytes_ = tab2.meta["byte"].tolist()
                    pn = dict(zip(bytes_, [cls[int(t[0])] for t in top]))
                    alts = {bt: [cls[int(k)] for k in t[1:]] for bt, t in zip(bytes_, top)}
                else:
                    pn = canonical_names(b)
                if len(tab3):
                    pz = t3.positive_proba(tab3.X)
                    z = pz >= 0.5
                    s3 = (tab3.meta["fid"].astype(np.int64) * SITE + tab3.meta["ip"].astype(np.int64))
                    pk = np.array(sorted(s3[~z].tolist()), np.int64)
                    pmap = dict(zip(s3.tolist(), np.abs(pz - 0.5).tolist()))
                    praw = dict(zip(s3.tolist(), pz.tolist()))
                else:
                    pk = np.zeros(0, np.int64)
                    pmap, praw = {}, {}
                variants[seed] = (pn, pk, alts, pmap, praw)
                if proto != "few":
                    rerr.setdefault((proto, "pred", seed), Counter()).update(
                        removal_errors(b, obs_runs, okept, pk))
            obs_cache: dict = {}
            for cell in cells:
                ck = cell_key(cell)
                for seed in seeds:
                    pn, pk = variants[seed][:2]
                    rem = "oracle" if cell["removal"] == "oracle" else f"pred{seed}"
                    if rem not in obs_cache:
                        obs_cache[rem] = observe(obs_runs, okept if rem == "oracle" else pk)
                    ob = obs_cache[rem]
                    names = onames if cell["naming"] == "oracle" else pn
                    prog = build_program(ob, names, b.labels, cell["operands"])
                    res = [test_run(prog, runs[i]) for i in test]
                    outcomes.setdefault((ck, seed, proto), []).extend(res)
                    ex = exact.setdefault((ck, seed, proto), {})
                    ex[b.key] = ex.get(b.key, True) and all(x == "ok" for x in res)
                    pp = per_prog.setdefault((ck, seed, proto), {}).setdefault(b.program, [0, 0])
                    pp[0] += sum(x == "ok" for x in res)
                    pp[1] += len(res)
                    if proto == "all":
                        struct.setdefault((ck, seed), []).append(listing_similarity(prog, b))
                        if ck == "removal=oracle,naming=oracle,operands=oracle":
                            sanity_fail += sum(x != "ok" for x in res)
            # cleanliness of a reconstruction (labels; evaluation only) next to its correctness
            def verified(prog_, kept_):
                return all(lockstep_failure(prog_, r, kept_) is None
                           for r in sorted(obs_runs, key=lambda x: x.n_steps))

            u_s, u_n = np.unique(np.concatenate([r.site for r in obs_runs]), return_counts=True)
            steps_w = dict(zip(u_s.tolist(), u_n.tolist()))
            # review M3: executed sites without a T3 feature row are invisible to keep-all
            rowless = len(set(steps_w) - set((tab3.meta["fid"].astype(np.int64) * SITE
                                              + tab3.meta["ip"].astype(np.int64)).tolist())) if len(tab3) else len(steps_w)

            def record(arm, proto_, seed_, res_, kept_, prog_, ver=None, **extra):
                c = cleanliness(removal_errors(b, obs_runs, okept, kept_, steps_w))
                extra.setdefault("rowless", rowless)
                if ver is None and prog_ is not None:
                    ver = verified(prog_, kept_)
                clean.setdefault((arm, proto_, seed_), []).append(
                    {"ok": sum(x == "ok" for x in res_), "n": len(res_), "verified": None if ver is None else bool(ver),
                     "program": b.program, **c, **extra})
            repaired: dict = {}
            used_r: dict = {}
            # attacker's repair loop (no labels): removal and, with remapping, naming
            for arm in (("pred", "oracle") if config in PERMUTED else ("pred",)):
                ck = f"removal=repair,naming={arm},operands=template"
                for seed in seeds:
                    pn, pk, alts, pmap, _ = variants[seed]
                    names0 = pn if arm == "pred" else onames
                    kp, nm, used = repair(obs_runs, pk, names0, pmap,
                                          alts if arm == "pred" else {}, b.labels)
                    prog = build_program(observe(obs_runs, kp), nm, b.labels, "template")
                    res = [test_run(prog, runs[i]) for i in test]
                    if arm == "pred" and proto != "all":
                        ok_r = verified(prog, kp)
                        repaired[seed] = (kp, nm, ok_r)
                        used_r[seed] = used
                        record("repair", proto, seed, res, kp, None, ver=ok_r, trials=used,
                               at_limit=used >= REPAIR_TRIALS)
                    outcomes.setdefault((ck, seed, proto), []).extend(res)
                    ex = exact.setdefault((ck, seed, proto), {})
                    ex[b.key] = ex.get(b.key, True) and all(x == "ok" for x in res)
                    pp = per_prog.setdefault((ck, seed, proto), {}).setdefault(b.program, [0, 0])
                    pp[0] += sum(x == "ok" for x in res)
                    pp[1] += len(res)
                    trials_used.setdefault((ck, proto), []).append(used)
                    if proto != "few":
                        rerr.setdefault((proto, f"repair,naming={arm}", seed), Counter()).update(
                            removal_errors(b, obs_runs, okept, kp))
                    if proto == "all":
                        struct.setdefault((ck, seed), []).append(listing_similarity(prog, b))
            if proto == "all":
                continue
            for seed in seeds:
                pn, pk, alts, pmap, praw = variants[seed]
                sites = np.array(sorted(praw), np.int64)
                pz = np.array([praw[x] for x in sites.tolist()])
                # naive threshold sweep (keep-all .. operating point), names from T2, no verification
                for t in SWEEP:
                    kt = sites if t is None else sites[pz < t]
                    prog = build_program(observe(obs_runs, kt), pn, b.labels, "template")
                    record(f"sweep:{'keep_all' if t is None else t}", proto, seed,
                           [test_run(prog, runs[i]) for i in test], kt, None)   # not verified (naive)
                # verifying attacker (no labels): the repaired reconstruction if it is in lockstep
                # with every observation run, otherwise keep-all with names repaired; then pruned
                kr, nr, ok_r = repaired[seed]
                used_k = 0
                if ok_r:
                    start, k0, n0 = "repair", kr, nr
                else:
                    k0, n0, used_k = repair(obs_runs, sites, pn, pmap, alts, b.labels)
                    start = "keep_all"
                kv, used, nu, hit = prune(obs_runs, k0, n0, praw, b.labels)
                prog = build_program(observe(obs_runs, kv), n0, b.labels, "template")
                record("verify", proto, seed, [test_run(prog, runs[i]) for i in test], kv, prog,
                       start=start, trials=used, units=nu, at_limit=hit,
                       repair_trials=used_r[seed] + used_k)   # verification re-checked on the result
        print(f"[e9] {config} {b.key}: ir {ok}/{n} ({time.time() - t_build:.0f}s)", flush=True)
    return {"config": config, "seeds": list(seeds), "n_builds": n_builds, "programs": programs,
            "builds": [b.key for b in builds[split]], "ir_ok": ir_ok, "ir_n": ir_n,
            "sanity_fail": sanity_fail, "cover": cover, "outcomes": outcomes, "exact": exact,
            "per_prog": per_prog, "struct": struct, "trials_used": trials_used, "rerr": rerr,
            "clean": clean}


def merge_acc(accs: list[dict]) -> dict:
    """Combine the accumulators of build shards (disjoint builds, same config and seeds)."""
    out = {k: accs[0][k] for k in ("config", "seeds", "n_builds", "programs")}
    out["builds"] = sorted(x for a in accs for x in a["builds"])
    assert len(out["builds"]) == len(set(out["builds"])) == out["n_builds"], "shards incomplete or overlapping"
    for k in ("ir_ok", "ir_n", "sanity_fail"):
        out[k] = sum(a[k] for a in accs)
    for k in ("cover", "outcomes", "struct", "trials_used", "clean"):
        out[k] = {}
        for a in accs:
            for key, v in a[k].items():
                out[k].setdefault(key, []).extend(v)
    out["exact"] = {}
    out["per_prog"] = {}
    for a in accs:
        for key, v in a["exact"].items():
            out["exact"].setdefault(key, {}).update(v)
        for key, v in a["per_prog"].items():
            d = out["per_prog"].setdefault(key, {})
            for p, (o, n) in v.items():
                c = d.setdefault(p, [0, 0])
                c[0] += o
                c[1] += n
    out["rerr"] = {}
    for a in accs:
        for key, v in a["rerr"].items():
            out["rerr"].setdefault(key, Counter()).update(v)
    return out


def summarize(acc: dict) -> dict:
    config, seeds = acc["config"], acc["seeds"]
    cells = [dict(zip(STAGES, v)) for v in product(*(OPTIONS[s] for s in STAGES))]
    outcomes, exact, per_prog, struct = acc["outcomes"], acc["exact"], acc["per_prog"], acc["struct"]
    trials_used, rerr, clean, cover = acc["trials_used"], acc["rerr"], acc["clean"], acc["cover"]
    res: dict = {"n_builds": acc["n_builds"], "programs": acc["programs"],
                 "ir_true_validation": {"ok": acc["ir_ok"], "n": acc["ir_n"]},
                 "oracle_all_sanity_failures": acc["sanity_fail"],
                 "coverage_original": {p: mean_std(v) for p, v in cover.items()}, "cells": {}}
    protos = ["all", "heldout", "few"]
    for cell in cells:
        ck = cell_key(cell)
        entry = {}
        for proto in protos:
            acc = [np.mean([x == "ok" for x in outcomes[(ck, s, proto)]]) for s in seeds]
            exa = [np.mean(list(exact[(ck, s, proto)].values())) for s in seeds]
            causes = Counter()
            for s in seeds:
                causes.update(outcomes[(ck, s, proto)])
            tot = sum(causes.values())
            entry[proto] = {"output_accuracy": mean_std(acc), "build_exact": mean_std(exa),
                            "values": [float(a) for a in acc],
                            "causes": {k: v / tot for k, v in sorted(causes.items())},
                            "per_program": {p: float(np.mean([per_prog[(ck, s, proto)][p][0]
                                                              / per_prog[(ck, s, proto)][p][1] for s in seeds]))
                                            for p in res["programs"]}}
        entry["listing_similarity"] = mean_std([float(np.mean(struct[(ck, s)])) for s in seeds])
        res["cells"][ck] = entry
    repair_keys = [f"removal=repair,naming={a}" for a in (("pred", "oracle") if config in PERMUTED else ("pred",))]
    for rk in repair_keys:
        ck = rk + ",operands=template"
        entry = {}
        for proto in protos:
            acc = [np.mean([x == "ok" for x in outcomes[(ck, s, proto)]]) for s in seeds]
            exa = [np.mean(list(exact[(ck, s, proto)].values())) for s in seeds]
            causes = Counter()
            for s in seeds:
                causes.update(outcomes[(ck, s, proto)])
            tot = sum(causes.values())
            entry[proto] = {"output_accuracy": mean_std(acc), "build_exact": mean_std(exa),
                            "values": [float(a) for a in acc],
                            "causes": {k: v / tot for k, v in sorted(causes.items())},
                            "trials_mean": float(np.mean(trials_used[(ck, proto)])),
                            "trials_at_limit": float(np.mean([t >= REPAIR_TRIALS for t in trials_used[(ck, proto)]])),
                            "per_program": {p: float(np.mean([per_prog[(ck, s, proto)][p][0]
                                                              / per_prog[(ck, s, proto)][p][1] for s in seeds]))
                                            for p in res["programs"]}}
        entry["listing_similarity"] = mean_std([float(np.mean(struct[(ck, s)])) for s in seeds])
        res.setdefault("repair", {})[ck] = entry
    # stage errors of the removal (counts summed over builds and folds, mean over seeds)
    res["removal_errors"] = {}
    for (proto, arm, _), _c in rerr.items():
        if arm in res["removal_errors"].get(proto, {}):
            continue
        per = [rerr[(proto, arm, sd)] for sd in seeds]
        keys = sorted(set().union(*per))
        res["removal_errors"].setdefault(proto, {})[arm] = {k: float(np.mean([c[k] for c in per]))
                                                           for k in keys}
    idx = {tuple(c[s] for s in STAGES): cell_key(c) for c in cells}
    res["attribution"] = {}
    for proto in protos:
        sh = {s: [] for s in STAGES}
        for si in range(len(seeds)):
            v = {}
            for bits in product((0, 1), repeat=len(STAGES)):
                on = frozenset(s for s, x in zip(STAGES, bits) if x)
                key = tuple(OPTIONS[s][1] if s in on else OPTIONS[s][0] for s in STAGES)
                v[on] = res["cells"][idx[key]][proto]["values"][si]
            for s, x in shapley(v).items():
                sh[s].append(x)
        res["attribution"][proto] = {s: mean_std(x) for s, x in sh.items()}
    res["tradeoff"] = aggregate_clean(clean, seeds, res["programs"])
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--configs", default=",".join(DATASETS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--jobs", type=int, default=3, help="random-forest threads (results do not depend on it)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--repair-trials", type=int, default=None, help=f"default {REPAIR_TRIALS}")
    ap.add_argument("--limit-builds", type=int, default=0, help="smoke runs: first n builds of the split")
    ap.add_argument("--repair-spans", action=argparse.BooleanOptionalAction, default=REPAIR_SPANS,
                    help="repair also keeps/drops whole decode spans (encode templates) as one change "
                         f"(default {REPAIR_SPANS}; a store_true flag here silently turned the "
                         "revision-5 default off in the first revision-5 run)")
    ap.add_argument("--shard", default="", help="k/n: run shard k of n of the builds, write raw accumulators")
    ap.add_argument("--merge-shards", default="",
                    help="n or config=n,...: merge the shards written by --shard per config and write the "
                         "result JSON")
    ap.add_argument("--dataset", default="",
                    help="read every config from this dataset (default: per-config map DATASETS)")
    return ap


def main() -> None:
    global REPAIR_TRIALS, REPAIR_SPANS
    args = build_parser().parse_args()
    sys.setrecursionlimit(50_000)
    visibility.set_level(args.visibility)
    seeds = [int(s) for s in args.seeds.split(",")]
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    REPAIR_TRIALS = args.repair_trials or REPAIR_TRIALS
    REPAIR_SPANS = args.repair_spans
    out: dict = {"level": args.visibility, "split": args.split, "seeds": seeds, "threshold": 0.5,
                 "repair": {"trials": REPAIR_TRIALS, "segment": REPAIR_SEGMENT, "names": REPAIR_NAMES,
                            "spans": REPAIR_SPANS},
                 "prune": {"trials": PRUNE_TRIALS, "min_p": PRUNE_MIN_P, "max_batch": PRUNE_MAX_BATCH,
                           "passes": PRUNE_PASSES},
                 "sweep": [t for t in SWEEP], "clean_x": CLEAN_X, "clean_sens": list(CLEAN_SENS),
                 "fold_seed": FOLD_SEED, "n_folds": N_FOLDS, "datasets": {}, "configs": {}}
    shard_dir = Path(args.results_dir) / "analysis" / "functional_shards"
    n_merge: dict = {}
    if args.merge_shards:
        spec = args.merge_shards
        n_merge = ({c: int(spec) for c in args.configs.split(",")} if "=" not in spec
                   else {c: int(n) for c, n in (x.split("=") for x in spec.split(","))})
    for config in args.configs.split(","):
        ds_name = args.dataset or DATASETS[config]
        ds = Dataset(ds_name)
        out["datasets"][config] = {"name": Path(ds_name).name, "hash": ds.content_hash}
        stem = f"{args.visibility}_{args.split}_{config}"
        if args.shard:
            k, n = (int(x) for x in args.shard.split("/"))
            acc = collect(config, ds, hp, seeds, args.split, args.jobs, args.limit_builds, (k, n))
            shard_dir.mkdir(parents=True, exist_ok=True)
            with open(shard_dir / f"{stem}_{k}of{n}.pkl", "wb") as fh:
                pickle.dump({"acc": acc, "meta": {kk: out[kk] for kk in out if kk not in ("configs",)}}, fh)
            continue
        if args.merge_shards:
            accs = []
            n_sh = n_merge[config]
            for k in range(n_sh):
                with open(shard_dir / f"{stem}_{k}of{n_sh}.pkl", "rb") as fh:
                    d = pickle.load(fh)
                assert d["meta"]["datasets"][config]["hash"] == ds.content_hash and d["acc"]["seeds"] == seeds
                assert {kk: v for kk, v in d["meta"].items() if kk != "datasets"} == \
                    {kk: v for kk, v in out.items() if kk not in ("configs", "datasets")}, "shard parameters differ"
                accs.append(d["acc"])
            acc = merge_acc(accs)
        else:
            acc = collect(config, ds, hp, seeds, args.split, args.jobs, args.limit_builds)
        out["configs"][config] = summarize(acc)
        to = out["configs"][config]["tradeoff"]
        print(f"[e9] {config} trade-off (heldout): " + " ".join(
            f"{a}={v['heldout']['output_accuracy'][0]:.2f}/{v['heldout']['inserted_kept'][0]:.3f}"
            f"/{v['heldout'][f'clean_correct@{CLEAN_X}'][0]:.2f}" for a, v in to.items()), flush=True)
        c = out["configs"][config]["cells"]
        print(f"[e9] {config}: " + " ".join(
            f"{k.replace('removal=', 'r=').replace('naming=', 'n=').replace('operands=', 'o=')}:"
            f"{v['all']['output_accuracy'][0]:.2f}/{v['heldout']['output_accuracy'][0]:.2f}"
            f"/{v['few']['output_accuracy'][0]:.2f}" for k, v in c.items()), flush=True)
    if args.shard:
        return
    suffix = f"_{args.tag}" if args.tag else ""
    split = "" if args.split == "test" else f"_{args.split}"
    write_json(Path(args.results_dir) / "analysis" / f"functional_{args.visibility}{split}{suffix}.json", out)


if __name__ == "__main__":
    main()
