"""Vocabularies for the sequence models.

Source side (:class:`TraceTokenizer`): trace events -> integer tokens. Because the opcode
permutation is redrawn per build, an opcode token is **not** the raw
byte value but its *within-trace relative id* (order of first appearance: ``op:0``, ``op:1``,
...). ``mode="class"`` emits the coarse behavior class instead.

Target side (:class:`IRTokenizer`): the normalized IR of T1 (docs/05): mnemonics, local slots,
small constants, jump directions, function ids, arity tokens.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from . import behavior as bh

PAD, UNK, BOS, EOS, SEP = "<pad>", "<unk>", "<bos>", "<eos>", "<sep>"
SPECIALS = [PAD, UNK, BOS, EOS, SEP]
MAX_REL_IDS = 256


class Vocab:
    """Fixed token <-> id mapping with the five special tokens at ids 0..4."""

    def __init__(self, tokens: Iterable[str]):
        self.itos: list[str] = list(SPECIALS)
        for t in tokens:
            if t not in self.itos[:len(SPECIALS)]:
                self.itos.append(t)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        if len(self.stoi) != len(self.itos):
            raise ValueError("duplicate tokens in vocabulary")
        self.pad_id, self.unk_id = self.stoi[PAD], self.stoi[UNK]
        self.bos_id, self.eos_id, self.sep_id = self.stoi[BOS], self.stoi[EOS], self.stoi[SEP]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str], add_bos_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        return [self.bos_id] + ids + [self.eos_id] if add_bos_eos else ids

    def decode(self, ids: Sequence[int], strip_special: bool = True) -> list[str]:
        out = []
        for i in ids:
            i = int(i)
            if strip_special and i == self.eos_id:
                break
            if strip_special and i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return out


class TraceTokenizer(Vocab):
    """Trace events -> tokens: ``op:<rel id>`` (or ``cls:<name>``), ``<call>``, ``<ret>``."""

    CALL, RET = "<call>", "<ret>"

    def __init__(self, mode: str = "rel_id"):
        if mode not in ("rel_id", "class"):
            raise ValueError(mode)
        self.mode = mode
        ops = ([f"op:{i}" for i in range(MAX_REL_IDS)] if mode == "rel_id"
               else [f"cls:{c}" for c in bh.CLASSES])
        super().__init__(ops + [self.CALL, self.RET])

    def tokens(self, events: list[dict[str, Any]]) -> list[str]:
        """Token strings for a visible-only event list (one token per event)."""
        out: list[str] = []
        if self.mode == "class":
            cls = iter(bh.compute_behavior(events).cls)
        first_seen: dict[int, int] = {}
        for ev in events:
            if ev["type"] == "call":
                out.append(self.CALL)
            elif ev["type"] == "return":
                out.append(self.RET)
            elif self.mode == "class":
                out.append(f"cls:{bh.CLASSES[int(next(cls))]}")
            else:
                rel = first_seen.setdefault(int(ev["op"]), len(first_seen))
                out.append(f"op:{rel}" if rel < MAX_REL_IDS else UNK)
        return out

    def encode_events(self, events: list[dict[str, Any]], add_bos_eos: bool = True) -> list[int]:
        return self.encode(self.tokens(events), add_bos_eos)


# ---------------------------------------------------------------------------- IR target

_MNEMONICS = ["VM_IDLE", "VM_STOP", "VM_IMM", "VM_DROP", "VM_COPY", "VM_SUMI", "VM_DIFI",
              "VM_PRDI", "VM_QUOI", "VM_REMI", "VM_NEGI", "VM_TEQ", "VM_TNE", "VM_TLT", "VM_TLE",
              "VM_TGT", "VM_TGE", "VM_LAND", "VM_LOR", "VM_LNOT", "VM_LDL", "VM_STL", "VM_GOTO",
              "VM_BRT", "VM_BRF", "VM_INVK", "VM_BACK"]
BIG, FWD, BACK, UNK_OP = "<big>", "<fwd>", "<back>", "<unk-op>"
N_SLOTS, N_FUNCS, N_ARITY = 16, 4, 5
CONST_MIN, CONST_MAX = -16, 255


def const_token(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int) and CONST_MIN <= v <= CONST_MAX:
        return str(v)
    return BIG


def slot_token(k: int) -> str:
    return f"L{min(max(int(k), 0), N_SLOTS - 1)}"


def func_token(k: int) -> str:
    return f"F{min(max(int(k), 0), N_FUNCS - 1)}"


def arity_token(k: int) -> str:
    return f"A{min(max(int(k), 0), N_ARITY - 1)}"


def ir_instr_tokens(entry: dict[str, Any], forward: bool | None = None) -> list[str]:
    """Tokens of one ``ir_true`` entry: mnemonic + 0..2 normalized operand tokens.

    ``forward`` is the jump direction resolved from the label position in ``ir_true``
    (``FuncLabels.jump_forward``, ADR-037); without it the direction is read from the operand,
    which is only correct for ``@uid:`` targets and signed offsets."""
    # datagen writes "op"; the mock dataset generator writes "semantic_op"
    op = entry["op"] if "op" in entry else entry["semantic_op"]
    ops = entry.get("operands") or []
    if op == "VM_IMM":
        return [op, const_token(entry.get("imm"))]
    if op in ("VM_LDL", "VM_STL"):
        return [op, slot_token(ops[0])]
    if op in ("VM_GOTO", "VM_BRT", "VM_BRF"):
        tgt = ops[0] if ops else 0
        if forward is not None:
            return [op, FWD if forward else BACK]
        if isinstance(tgt, str) and tgt.startswith("@uid:"):
            forward = int(tgt[5:]) > int(entry["uid"])
        else:
            forward = int(tgt) >= 0
        return [op, FWD if forward else BACK]
    if op == "VM_INVK":
        return [op, func_token(ops[0]), arity_token(ops[1] if len(ops) > 1 else 0)]
    if op == "VM_BACK":
        return [op, arity_token(ops[0] if ops else 0)]
    return [op]


class IRTokenizer(Vocab):
    """Target vocabulary of T1 (no ``<copy:i>`` pointer tokens yet: large constants -> ``<big>``)."""

    def __init__(self):
        toks = (_MNEMONICS + [UNK_OP] + [f"L{i}" for i in range(N_SLOTS)]
                + [str(v) for v in range(CONST_MIN, CONST_MAX + 1)] + ["true", "false", BIG, FWD, BACK]
                + [f"F{i}" for i in range(N_FUNCS)] + [f"A{i}" for i in range(N_ARITY)])
        super().__init__(toks)
        self.mnemonics = set(_MNEMONICS) | {UNK_OP}

    def split_instructions(self, tokens: Sequence[str]) -> list[tuple[str, ...]]:
        """Group a token sequence into instructions (mnemonic + operands)."""
        out: list[list[str]] = []
        for t in tokens:
            if t in self.mnemonics or not out:
                out.append([t])
            else:
                out[-1].append(t)
        return [tuple(i) for i in out]
