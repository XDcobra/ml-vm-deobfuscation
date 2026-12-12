"""MOCK dataset generator -- test fixture only, NOT the real dataset.

The real dataset comes from ``minivm/tools/datagen`` (Go). Until that exists, this module
produces a small stand-in so the ML pipeline can be smoke-tested end to end. Trace lines use
exactly the Go tracer's format (``minivm/runtime/jsontrace.go``: ``type``/``fn``/``fid``/``ip``/
``op``/``raw``/``args``/``stack``/``locals``/``depth``, no ``sp``, no ``end`` line); labels
follow ``minivm-labels/1`` (docs/03). It is a toy re-implementation written from the docs:

  * a tiny compiler from a Python subset to the 27-op stack ISA,
  * three toy passes: junk (J), control-flow flattening (F), opcode permutation (P),
  * an interpreter with a pre-execution JSONL tracer.

Deliberate limitations: no opaque predicates (O) and no constant encoding (E); the mock
config named ``full`` is therefore only J+F+P. Numbers obtained on this data say nothing about
the real obfuscator.

Usage:  python -m ml.tests.mockgen --out ml/tests/_mock_dataset [--seeds 2] [--inputs 4]
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import random
import shutil
from pathlib import Path

OPS = ["VM_IDLE", "VM_STOP", "VM_IMM", "VM_DROP", "VM_COPY", "VM_SUMI", "VM_DIFI", "VM_PRDI",
       "VM_QUOI", "VM_REMI", "VM_NEGI", "VM_TEQ", "VM_TNE", "VM_TLT", "VM_TLE", "VM_TGT",
       "VM_TGE", "VM_LAND", "VM_LOR", "VM_LNOT", "VM_LDL", "VM_STL", "VM_GOTO", "VM_BRT",
       "VM_BRF", "VM_INVK", "VM_BACK"]
LENGTH = {"VM_IMM": 4, "VM_LDL": 4, "VM_STL": 4, "VM_GOTO": 3, "VM_BRT": 3, "VM_BRF": 3,
          "VM_INVK": 4, "VM_BACK": 2}
JUMPS = ("VM_GOTO", "VM_BRT", "VM_BRF")
CANONICAL = {op: 33 + 7 * i for i, op in enumerate(OPS)}  # arbitrary non-sequential bytes

BINOPS = {ast.Add: "VM_SUMI", ast.Sub: "VM_DIFI", ast.Mult: "VM_PRDI", ast.FloorDiv: "VM_QUOI",
          ast.Mod: "VM_REMI"}
CMPOPS = {ast.Eq: "VM_TEQ", ast.NotEq: "VM_TNE", ast.Lt: "VM_TLT", ast.LtE: "VM_TLE",
          ast.Gt: "VM_TGT", ast.GtE: "VM_TGE"}

# program id -> (family, split, source, inputs). First function is the entry; inputs >= 0.
PROGRAMS: dict[str, tuple[str, str, str, list[list[int]]]] = {
    "gcd": ("F3", "train", """
def gcd(a, b):
    while b != 0:
        t = a % b
        a = b
        b = t
    return a
""", [[48, 36], [17, 5], [1071, 462], [9, 0], [270, 192], [13, 13]]),
    "pow_mod": ("F3", "train", """
def pow_mod(b, e, m):
    r = 1
    b = b % m
    while e > 0:
        if e % 2 == 1:
            r = mulmod(r, b, m)
        b = mulmod(b, b, m)
        e = e // 2
    return r
def mulmod(x, y, m):
    return (x * y) % m
""", [[2, 10, 1000], [3, 7, 13], [5, 0, 7], [7, 20, 101], [10, 9, 97], [2, 31, 257]]),
    "mulmod_peasant": ("F3", "test", """
def mulmod_peasant(a, b, m):
    r = 0
    a = a % m
    while b > 0:
        if b % 2 == 1:
            r = (r + a) % m
        a = (a * 2) % m
        b = b // 2
    return r
""", [[7, 9, 13], [123, 456, 1000], [0, 5, 7], [99, 99, 100], [5, 1, 3], [250, 37, 251]]),
    "factorial_rec": ("F1", "train", """
def factorial_rec(n):
    if n <= 1:
        return 1
    return n * factorial_rec(n - 1)
""", [[0], [1], [5], [8], [3], [10]]),
    "ackermann": ("F1", "train", """
def ackermann(m, n):
    if m == 0:
        return n + 1
    if n == 0:
        return ackermann(m - 1, 1)
    return ackermann(m - 1, ackermann(m, n - 1))
""", [[0, 0], [1, 2], [2, 1], [2, 2], [1, 0], [2, 3]]),
    "fib_rec": ("F1", "test", """
def fib_rec(n):
    if n < 2:
        return n
    return fib_rec(n - 1) + fib_rec(n - 2)
""", [[0], [1], [5], [8], [3], [9]]),
    "fib_iter": ("F2", "train", """
def fib_iter(n):
    a = 0
    b = 1
    i = 0
    while i < n:
        t = a + b
        a = b
        b = t
        i += 1
    return a
""", [[0], [1], [10], [25], [5], [40]]),
    "collatz_len": ("F2", "train", """
def collatz_len(n):
    c = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        c += 1
    return c
""", [[1], [6], [27], [97], [8], [19]]),
    "isqrt_newton": ("F2", "val", """
def isqrt_newton(n):
    if n < 2:
        return n
    x = n
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + n // x) // 2
    return x
""", [[0], [1], [16], [1000], [99], [123456]]),
    "sum_digits": ("F4", "train", """
def sum_digits(n):
    s = 0
    while n > 0:
        s += n % 10
        n = n // 10
    return s
""", [[0], [7], [12345], [99999], [1000], [8642]]),
    "reverse_digits": ("F4", "train", """
def reverse_digits(n):
    r = 0
    while n > 0:
        r = r * 10 + n % 10
        n = n // 10
    return r
""", [[0], [5], [1234], [9070], [100], [987654]]),
    "digital_root": ("F4", "val", """
def digital_root(n):
    while n >= 10:
        s = 0
        while n > 0:
            s += n % 10
            n = n // 10
        n = s
    return n
""", [[0], [9], [12345], [99999], [38], [987654321]]),
    "popcount": ("F5", "train", """
def popcount(n):
    c = 0
    while n > 0:
        c += n % 2
        n = n // 2
    return c
""", [[0], [1], [255], [1023], [6], [43690]]),
    "bit_length": ("F5", "train", """
def bit_length(n):
    c = 0
    while n > 0:
        n = n // 2
        c += 1
    return c
""", [[0], [1], [255], [4096], [7], [100000]]),
    "bit_reverse8": ("F5", "test", """
def bit_reverse8(n):
    r = 0
    i = 0
    while i < 8:
        r = r * 2 + n % 2
        n = n // 2
        i += 1
    return r
""", [[0], [1], [170], [255], [18], [77]]),
    "is_prime": ("F6", "train", """
def is_prime(n):
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True
""", [[0], [2], [97], [91], [1], [221]]),
    "count_divisors": ("F6", "train", """
def count_divisors(n):
    c = 0
    d = 1
    while d <= n:
        if n % d == 0:
            c += 1
        d += 1
    return c
""", [[1], [12], [36], [17], [2], [60]]),
    "largest_prime_factor": ("F6", "val", """
def largest_prime_factor(n):
    f = 2
    best = 1
    while n > 1:
        while n % f == 0:
            best = f
            n = n // f
        f += 1
    return best
""", [[1], [2], [84], [97], [30], [1001]]),
    "tri_classify": ("F8", "train", """
def tri_classify(a, b, c):
    if not (a + b > c and a + c > b and b + c > a):
        return 0
    if a == b and b == c:
        return 3
    if a == b or b == c or a == c:
        return 2
    return 1
""", [[3, 4, 5], [2, 2, 2], [2, 2, 3], [1, 2, 9], [5, 3, 5], [7, 7, 20]]),
    "lcg_prng": ("F7", "train", """
def lcg_prng(seed, n):
    x = seed
    i = 0
    while i < n:
        x = (1103515245 * x + 12345) % 2147483648
        i += 1
    return x
""", [[1, 0], [1, 1], [42, 5], [7, 20], [0, 3], [99, 12]]),
    "fletcher16": ("F7", "val", """
def fletcher16(n):
    s1 = 0
    s2 = 0
    while n > 0:
        s1 = (s1 + n % 256) % 255
        s2 = (s2 + s1) % 255
        n = n // 256
    return s2 * 256 + s1
""", [[0], [1], [65535], [123456789], [256], [4095]]),
    "crc_mix": ("F7", "test", """
def crc_mix(n):
    c = 0
    while n > 0:
        c = step8(c + n % 256)
        n = n // 256
    return c
def step8(v):
    i = 0
    while i < 8:
        v = (v * 2) % 256
        if v >= 128:
            v = v - 7
        i += 1
    return v
""", [[0], [1], [65535], [123456], [300], [77777]]),
}

MOCK_CONFIGS: dict[str, tuple[str, ...]] = {
    "plain": (), "J": ("junk",), "P": ("permute",), "F": ("flatten",),
    "P+J": ("junk", "permute"), "J+F": ("junk", "flatten"),
    "full": ("junk", "flatten", "permute"),  # mock: O and E are not implemented
}


# --------------------------------------------------------------------------------------
# compiler: Python subset -> IR
# --------------------------------------------------------------------------------------

class Func:
    def __init__(self, name: str, func_id: int, params: list[str]):
        self.name, self.func_id, self.params = name, func_id, params
        self.locals = {p: i for i, p in enumerate(params)}
        self.n_locals = len(params)
        self.code: list[dict] = []
        self.consts: list = []
        self.ir_true: list[dict] = []
        self.cfg_true: list[dict] = []
        self.flattened = False
        self.scratch: list[int] = []
        self.state_local = None

    def const(self, v) -> int:
        for i, c in enumerate(self.consts):
            if type(c) is type(v) and c == v:
                return i
        self.consts.append(v)
        return len(self.consts) - 1


class Compiler:
    def __init__(self, source: str):
        tree = ast.parse(source)
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.func_ids = {d.name: i for i, d in enumerate(defs)}
        self.uid = 0
        self.funcs = [self._func(d) for d in defs]

    def _func(self, d: ast.FunctionDef) -> Func:
        f = Func(d.name, self.func_ids[d.name], [a.arg for a in d.args.args])
        self.f, self.items, self.nlabel = f, [], 0
        self._emit("VM_IDLE")
        for s in d.body:
            self._stmt(s)
        self._emit("VM_IMM", [f.const(0)], imm=0)
        self._emit("VM_BACK", [1])
        pending: list[str] = []
        where: dict[str, int] = {}
        for it in self.items:
            if "label" in it:
                pending.append(it["label"])
            else:
                for name in pending:
                    where[name] = it["uid"]
                pending = []
                f.code.append(it)
        for ins in f.code:
            if ins["op"] in JUMPS:
                ins["target"] = where[ins.pop("label_ref")]
        f.ir_true = [{"uid": i["uid"], "semantic_op": i["op"],
                      "operands": [f"@uid:{i['target']}"] if i["op"] in JUMPS else list(i["operands"]),
                      "imm": i["imm"]} for i in f.code]
        f.cfg_true = cfg_of(f.code)
        for blk in f.cfg_true:
            for u in blk["instr_uids"]:
                next(i for i in f.code if i["uid"] == u)["src_block"] = blk["block_id"]
        return f

    def _emit(self, op, operands=(), imm=None, label_ref=None):
        self.uid += 1
        ins = {"uid": self.uid, "op": op, "operands": list(operands), "imm": imm,
               "origin": "orig", "origin_uid": self.uid, "is_dummy": False, "dummy_group": None,
               "dummy_kind": None, "src_block": None, "obs_block": None, "target": None}
        if label_ref is not None:
            ins["label_ref"] = label_ref
        self.items.append(ins)

    def _label(self) -> str:
        self.nlabel += 1
        return f"L{self.nlabel}"

    def _slot(self, name: str) -> int:
        f = self.f
        if name not in f.locals:
            f.locals[name] = f.n_locals
            f.n_locals += 1
        return f.locals[name]

    def _stmt(self, s):
        if isinstance(s, ast.Assign):
            self._expr(s.value)
            self._emit("VM_STL", [self._slot(s.targets[0].id)])
        elif isinstance(s, ast.AugAssign):
            self._emit("VM_LDL", [self._slot(s.target.id)])
            self._expr(s.value)
            self._emit(BINOPS[type(s.op)])
            self._emit("VM_STL", [self._slot(s.target.id)])
        elif isinstance(s, ast.While):
            top, end = self._label(), self._label()
            self.items.append({"label": top})
            self._expr(s.test)
            self._emit("VM_BRF", label_ref=end)
            for b in s.body:
                self._stmt(b)
            self._emit("VM_GOTO", label_ref=top)
            self.items.append({"label": end})
        elif isinstance(s, ast.If):
            els, end = self._label(), self._label()
            self._expr(s.test)
            self._emit("VM_BRF", label_ref=els)
            for b in s.body:
                self._stmt(b)
            if s.orelse:
                self._emit("VM_GOTO", label_ref=end)
            self.items.append({"label": els})
            for b in s.orelse:
                self._stmt(b)
            self.items.append({"label": end})
        elif isinstance(s, ast.Return):
            self._expr(s.value)
            self._emit("VM_BACK", [1])
        else:
            raise NotImplementedError(ast.dump(s))

    def _expr(self, e):
        if isinstance(e, ast.Constant):
            self._emit("VM_IMM", [self.f.const(e.value)], imm=e.value)
        elif isinstance(e, ast.Name):
            self._emit("VM_LDL", [self._slot(e.id)])
        elif isinstance(e, ast.BinOp):
            self._expr(e.left)
            self._expr(e.right)
            self._emit(BINOPS[type(e.op)])
        elif isinstance(e, ast.UnaryOp):
            self._expr(e.operand)
            self._emit("VM_LNOT" if isinstance(e.op, ast.Not) else "VM_NEGI")
        elif isinstance(e, ast.Compare):
            self._expr(e.left)
            self._expr(e.comparators[0])
            self._emit(CMPOPS[type(e.ops[0])])
        elif isinstance(e, ast.BoolOp):
            self._expr(e.values[0])
            for v in e.values[1:]:
                self._expr(v)
                self._emit("VM_LAND" if isinstance(e.op, ast.And) else "VM_LOR")
        elif isinstance(e, ast.Call):
            for a in e.args:
                self._expr(a)
            self._emit("VM_INVK", [self.func_ids[e.func.id], len(e.args)])
        else:
            raise NotImplementedError(ast.dump(e))


def cfg_of(code: list[dict]) -> list[dict]:
    """Basic blocks of an instruction list: ``[{block_id, instr_uids, succ, role, src_block}]``."""
    pos = {ins["uid"]: k for k, ins in enumerate(code)}
    leaders = {0}
    for k, ins in enumerate(code):
        if ins["op"] in JUMPS:
            leaders.add(pos[ins["target"]])
        if ins["op"] in JUMPS or ins["op"] == "VM_BACK":
            if k + 1 < len(code):
                leaders.add(k + 1)
    starts = sorted(leaders)
    block_at = {s: b for b, s in enumerate(starts)}
    blocks = []
    for b, s in enumerate(starts):
        e = starts[b + 1] if b + 1 < len(starts) else len(code)
        body = code[s:e]
        last = body[-1]
        succ = []
        if last["op"] in JUMPS:
            succ.append(block_at[pos[last["target"]]])
        if last["op"] not in ("VM_GOTO", "VM_BACK") and e < len(code):
            succ.append(block_at[e])
        src = next((i["src_block"] for i in body if i.get("src_block") is not None), None)
        role = "dispatcher" if all(i["origin"] == "flatten" for i in body) else "body"
        blocks.append({"block_id": b, "instr_uids": [i["uid"] for i in body],
                       "succ": sorted(set(succ)), "role": role, "src_block": src})
    return blocks


# --------------------------------------------------------------------------------------
# passes
# --------------------------------------------------------------------------------------

class Uids:
    def __init__(self):
        self.n = 1_000_000

    def new(self) -> int:
        self.n += 1
        return self.n


def _new(uids: Uids, op, origin, operands=(), imm=None, target=None, **kw) -> dict:
    ins = {"uid": uids.new(), "op": op, "operands": list(operands), "imm": imm, "origin": origin,
           "origin_uid": None, "is_dummy": False, "dummy_group": None, "dummy_kind": None,
           "src_block": None, "obs_block": None, "target": target}
    ins.update(kw)
    return ins


def pass_junk(f: Func, rng: random.Random, uids: Uids, density: float = 0.3) -> None:
    f.scratch = [f.n_locals, f.n_locals + 1]
    f.n_locals += 2
    out, group = [], 0
    for ins in f.code:
        if rng.random() < density:
            k = rng.randint(-50, 300)
            kind = rng.choice(["net_zero", "dead_store"])
            kw = {"is_dummy": True, "dummy_group": group, "dummy_kind": kind}
            out.append(_new(uids, "VM_IMM", "junk", [f.const(k)], imm=k, **kw))
            if kind == "net_zero":
                out.append(_new(uids, "VM_DROP", "junk", **kw))
            else:
                out.append(_new(uids, "VM_STL", "junk", [rng.choice(f.scratch)], **kw))
            group += 1
        out.append(ins)
    f.code = out


def pass_flatten(f: Func, rng: random.Random, uids: Uids) -> None:
    code = f.code
    pos = {ins["uid"]: k for k, ins in enumerate(code)}
    leaders = {0}
    for k, ins in enumerate(code):
        if ins["op"] in JUMPS:
            leaders.add(pos[ins["target"]])
        if (ins["op"] in JUMPS or ins["op"] == "VM_BACK") and k + 1 < len(code):
            leaders.add(k + 1)
    starts = sorted(leaders)
    blocks = [code[s:(starts[b + 1] if b + 1 < len(starts) else len(code))]
              for b, s in enumerate(starts)]
    if len(blocks) < 3:
        return
    f.flattened = True
    f.state_local = f.n_locals
    f.n_locals += 1
    ids = rng.sample(range(1000, 999_999), len(blocks))
    blk_of = {b[0]["uid"]: k for k, b in enumerate(blocks)}

    def imm(v):
        return _new(uids, "VM_IMM", "flatten", [f.const(v)], imm=v)

    disp: list[dict] = []
    for k, b in enumerate(blocks):
        disp += [_new(uids, "VM_LDL", "flatten", [f.state_local]), imm(ids[k]),
                 _new(uids, "VM_TEQ", "flatten"),
                 _new(uids, "VM_BRT", "flatten", target=b[0]["uid"])]
    disp.append(_new(uids, "VM_GOTO", "flatten", target=disp[0]["uid"]))

    def trans(k):
        return [imm(ids[k]), _new(uids, "VM_STL", "flatten", [f.state_local]),
                _new(uids, "VM_GOTO", "flatten", target=disp[0]["uid"])]

    out = [imm(ids[0]), _new(uids, "VM_STL", "flatten", [f.state_local])] + disp
    for k, b in enumerate(blocks):
        last = b[-1]
        if last["op"] == "VM_GOTO":
            t = trans(blk_of[last["target"]])
            last["target"] = disp[0]["uid"]
            out += b[:-1] + t[:2] + [last]
        elif last["op"] in ("VM_BRT", "VM_BRF"):
            stub = trans(blk_of[last["target"]])
            last["target"] = stub[0]["uid"]
            out += b + trans(k + 1) + stub
        elif last["op"] == "VM_BACK":
            out += b
        else:
            out += b + trans(k + 1)
    f.code = out


def make_permutation(rng: random.Random) -> dict[str, list[int]]:
    """semantic op -> list of physical bytes (aliases = handler duplication)."""
    pool = rng.sample(range(16, 256), len(OPS) + 6)
    table = {op: [pool[i]] for i, op in enumerate(OPS)}
    extra = pool[len(OPS):]
    for i, op in enumerate(["VM_LDL", "VM_IMM", "VM_STL"]):
        table[op] += extra[2 * i:2 * i + 2]
    return table


# --------------------------------------------------------------------------------------
# assemble + interpret
# --------------------------------------------------------------------------------------

def assemble(f: Func, table: dict[str, list[int]], rng: random.Random) -> None:
    off = 0
    for ins in f.code:
        ins["byte_offset"] = off
        ins["length"] = LENGTH.get(ins["op"], 1)
        ins["physical_opcode"] = rng.choice(table[ins["op"]]) if len(table[ins["op"]]) > 1 \
            else table[ins["op"]][0]
        off += ins["length"]
    by_uid = {ins["uid"]: ins for ins in f.code}
    for ins in f.code:
        op, o = ins["op"], ins["operands"]
        if op in JUMPS:
            rel = by_uid[ins["target"]]["byte_offset"] - (ins["byte_offset"] + 3)
            ins["operands"] = [rel]
            ins["raw"] = format(rel & 0xFFFF, "04x")
        elif op in ("VM_IMM", "VM_LDL", "VM_STL"):
            ins["raw"] = format(o[0], "06x")
        elif op == "VM_INVK":
            ins["raw"] = format(o[0], "04x") + format(o[1], "02x")
        elif op == "VM_BACK":
            ins["raw"] = format(o[0], "02x")
        else:
            ins["raw"] = ""
    f.index = {ins["uid"]: k for k, ins in enumerate(f.code)}
    f.length = off


def _tdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def run(funcs: list[Func], args: list[int], max_steps: int = 50_000):
    """Execute the entry function; returns ``(result, trace_lines)``."""
    lines: list[dict] = []
    n_steps = 0

    emit = lines.append

    def call(fid: int, argv: list, depth: int) -> list:
        nonlocal n_steps
        f = funcs[fid]
        emit({"type": "call", "fn": f.name, "fid": fid, "args": list(argv), "depth": depth})
        loc = list(argv) + [0] * (f.n_locals - len(argv))
        st: list = []
        pc = 0
        while True:
            ins = f.code[pc]
            op, o = ins["op"], ins["operands"]
            n_steps += 1
            if n_steps > max_steps:
                raise RuntimeError("max steps exceeded")
            emit({"type": "step", "fn": f.name, "fid": fid, "ip": ins["byte_offset"],
                  "op": ins["physical_opcode"], "raw": ins["raw"], "args": list(o),
                  "stack": list(st), "locals": list(loc), "depth": depth})
            pc += 1
            if op == "VM_IMM":
                st.append(ins["imm"])
            elif op == "VM_LDL":
                st.append(loc[o[0]])
            elif op == "VM_STL":
                loc[o[0]] = st.pop()
            elif op == "VM_DROP":
                st.pop()
            elif op == "VM_COPY":
                st.append(st[-1])
            elif op in ("VM_SUMI", "VM_DIFI", "VM_PRDI", "VM_QUOI", "VM_REMI"):
                b, a = st.pop(), st.pop()
                st.append({"VM_SUMI": lambda: a + b, "VM_DIFI": lambda: a - b,
                           "VM_PRDI": lambda: a * b, "VM_QUOI": lambda: _tdiv(a, b),
                           "VM_REMI": lambda: a - b * _tdiv(a, b)}[op]())
            elif op == "VM_NEGI":
                st.append(-st.pop())
            elif op in CMP:
                b, a = st.pop(), st.pop()
                st.append(CMP[op](a, b))
            elif op == "VM_LAND":
                b, a = st.pop(), st.pop()
                st.append(bool(a and b))
            elif op == "VM_LOR":
                b, a = st.pop(), st.pop()
                st.append(bool(a or b))
            elif op == "VM_LNOT":
                st.append(not st.pop())
            elif op == "VM_GOTO":
                pc = f.index[ins["target"]]
            elif op in ("VM_BRT", "VM_BRF"):
                if st.pop() == (op == "VM_BRT"):
                    pc = f.index[ins["target"]]
            elif op == "VM_INVK":
                argc = o[1]
                a = st[len(st) - argc:]
                del st[len(st) - argc:]
                st.extend(call(o[0], a, depth + 1))
            elif op == "VM_BACK":
                res = st[len(st) - o[0]:] if o[0] else []
                emit({"type": "return", "fn": f.name, "fid": fid,
                      "result": res[0] if len(res) == 1 else res, "depth": depth})
                return res
            elif op == "VM_STOP":
                raise RuntimeError("VM_STOP")

    result = call(0, list(args), 0)
    return result, lines


CMP = {"VM_TEQ": lambda a, b: a == b, "VM_TNE": lambda a, b: a != b, "VM_TLT": lambda a, b: a < b,
       "VM_TLE": lambda a, b: a <= b, "VM_TGT": lambda a, b: a > b, "VM_TGE": lambda a, b: a >= b}


# --------------------------------------------------------------------------------------
# build + write
# --------------------------------------------------------------------------------------

def build(program: str, passes: tuple[str, ...], build_seed: int):
    """Compile one build; returns ``(funcs, labels_dict)``."""
    source = PROGRAMS[program][2]
    comp = Compiler(source)
    uids = Uids()

    def rng(name: str) -> random.Random:  # one independent stream per pass (docs/03)
        return random.Random(f"{build_seed}/{name}")

    table = {op: [b] for op, b in CANONICAL.items()}
    if "permute" in passes:
        table = make_permutation(rng("permute"))
    for f in comp.funcs:
        if "junk" in passes:
            pass_junk(f, random.Random(f"{build_seed}/junk/{f.func_id}"), uids)
        if "flatten" in passes:
            pass_flatten(f, random.Random(f"{build_seed}/flatten/{f.func_id}"), uids)
        assemble(f, table, random.Random(f"{build_seed}/alias/{f.func_id}"))
    functions = []
    used = set()
    for f in comp.funcs:
        cfg_obs = cfg_of(f.code)
        by_uid = {i["uid"]: i for i in f.code}
        for blk in cfg_obs:
            for u in blk["instr_uids"]:
                by_uid[u]["obs_block"] = blk["block_id"]
        instrs = []
        for i in f.code:
            used.add(i["physical_opcode"])
            instrs.append({"uid": i["uid"], "byte_offset": i["byte_offset"], "length": i["length"],
                           "physical_opcode": i["physical_opcode"], "semantic_op": i["op"],
                           "operands": i["operands"], "imm": i["imm"], "origin": i["origin"],
                           "origin_uid": i["origin_uid"], "is_dummy": i["is_dummy"],
                           "dummy_group": i["dummy_group"], "dummy_kind": i["dummy_kind"],
                           "opaque_id": None, "encoded_immediate": None,
                           "src_block": i["src_block"], "obs_block": i["obs_block"]})
        functions.append({"name": f.name, "func_id": f.func_id, "offset": 0, "length": f.length,
                          "params": len(f.params), "locals": f.n_locals, "returns": 1,
                          "scratch_locals": f.scratch, "state_local": f.state_local,
                          "flattened": f.flattened, "ir_true": f.ir_true,
                          "cfg_true": f.cfg_true, "cfg_observed": cfg_obs,
                          "opaque_predicates": [], "dummy_groups": [], "instructions": instrs})
    perm = {str(b): op for op, bs in table.items() for b in bs if b in used}
    labels = {"schema": "minivm-labels/1", "mock": True, "build_seed": build_seed,
              "tier": "T2" if passes else "T1", "passes": list(passes),
              "opcode_permutation": perm, "functions": functions}
    return comp.funcs, labels


def native(program: str, args: list[int]):
    ns: dict = {}
    exec(PROGRAMS[program][2], ns)  # noqa: S102 - trusted fixture source defined above
    return ns[program](*args)


def generate(out: Path | str, n_seeds: int = 2, n_inputs: int = 4, master_seed: int = 20261115,
             programs: list[str] | None = None, configs: list[str] | None = None,
             gzip_traces: bool = True) -> Path:
    """Write a mock dataset to ``out`` (the directory is replaced). Returns ``out``."""
    out = Path(out)
    if out.exists():
        # Only ever replace a directory that this generator wrote (never a real dataset).
        man = out / "manifest.json"
        is_mock = man.exists() and json.loads(man.read_text()).get("mock") is True
        if not is_mock and any(out.iterdir()):
            raise FileExistsError(f"{out} exists and is not a mock dataset; refusing to replace it")
        shutil.rmtree(out)
    (out / "splits").mkdir(parents=True)
    programs = programs or list(PROGRAMS)
    configs = configs or list(MOCK_CONFIGS)
    splits = {"train": [], "val": [], "test": []}
    for p in programs:
        splits[PROGRAMS[p][1]].append(p)
    for s, names in splits.items():
        (out / "splits" / f"{s}.txt").write_text("".join(n + "\n" for n in names))
    (out / "splits" / "families.json").write_text(
        json.dumps({p: PROGRAMS[p][0] for p in programs}, indent=1))
    digest = hashlib.sha256()
    n_builds = n_traces = total_steps = 0
    for p in programs:
        inputs = PROGRAMS[p][3][:n_inputs]
        for cfg in configs:
            for k in range(1 if cfg == "plain" else n_seeds):
                h = hashlib.sha256(f"mock/{master_seed}/{p}/{k}".encode()).digest()
                build_seed = int.from_bytes(h[:8], "big")
                funcs, labels = build(p, MOCK_CONFIGS[cfg], build_seed)
                labels["config"] = cfg
                bdir = out / "data" / p / cfg / f"seed={k}"
                bdir.mkdir(parents=True)
                text = json.dumps(labels)
                (bdir / "labels.json").write_text(text)
                digest.update(text.encode())
                n_builds += 1
                for i, args in enumerate(inputs):
                    result, lines = run(funcs, args)
                    expect = native(p, args)
                    if not (type(result[0]) is type(expect) and result[0] == expect):
                        raise AssertionError(f"mock VM != native for {p}{args} at {cfg}/seed={k}: "
                                             f"{result} vs {expect}")
                    idir = bdir / f"input={i}"
                    idir.mkdir()
                    body = "".join(json.dumps(ln, separators=(",", ":")) + "\n" for ln in lines)
                    digest.update(body.encode())
                    if gzip_traces:
                        with gzip.GzipFile(idir / "trace.jsonl.gz", "wb", mtime=0) as fh:
                            fh.write(body.encode())
                    else:
                        (idir / "trace.jsonl").write_text(body)
                    n_steps = sum(ln["type"] == "step" for ln in lines)
                    (idir / "meta.json").write_text(json.dumps({
                        "program": p, "family": PROGRAMS[p][0], "split": PROGRAMS[p][1],
                        "config": cfg, "seed_index": k, "input_index": i, "input": args,
                        "result": result, "n_steps": n_steps}))
                    n_traces += 1
                    total_steps += n_steps
    manifest = {"schema": "minivm-dataset/1", "mock": True, "master_seed": master_seed,
                "note": "MOCK data from ml/tests/mockgen.py; mock 'full' = J+F+P only",
                "splits": {"unit": "program", **splits},
                "configs": [{"id": c, "passes": list(MOCK_CONFIGS[c])} for c in configs],
                "counts": {"programs": len(programs), "builds": n_builds, "traces": n_traces,
                           "steps": total_steps},
                "content_sha256": "mock-" + digest.hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).parent / "_mock_dataset"))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--inputs", type=int, default=4)
    args = ap.parse_args()
    out = generate(args.out, args.seeds, args.inputs)
    print(json.dumps(json.loads((out / "manifest.json").read_text())["counts"]), "->", out)


if __name__ == "__main__":
    main()
