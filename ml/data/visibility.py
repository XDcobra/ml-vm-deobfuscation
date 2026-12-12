"""Attacker capability levels (ADR-032): which visible trace fields an analyst has recovered.

The main study assumes level ``L3``: the analyst observes, for every VM instruction, the
instruction pointer, the opcode byte, the operand bytes, the operand stack and the locals
(attacker model A1). An analyst who reverse-engineers a protected binary may obtain only part of
this view. The levels below mask the trace *before* any feature is computed, so every task sees
the same restriction:

=================  ==========================================================================
level              what the analyst observes in addition to ``fid``, ``depth``, call/return
=================  ==========================================================================
``L0``             handler sequence: opcode byte and instruction pointer per step
``L1``             L0 + operand bytes
``L2``             L1 + stack depth (how many values the stack holds, not the values)
``L3``             L2 + stack values + locals (the full VM-level view, = A1)
``L3-raw``         L3 without operand bytes
``L3-stackvals``   L3 without stack values (stack depth kept)
``L3-locals``      L3 without locals
=================  ==========================================================================

The operand *length* stays visible at every level: within a build an opcode byte always has the
same length, and the analyst reads it off the instruction-pointer delta of any fall-through step.
Hidden values are replaced by :data:`HIDDEN`, which equals only itself, so a stack of hidden
values still shows how many values are pushed or popped and nothing else.
"""
from __future__ import annotations

from typing import Any

FULL = "L3"


class _Hidden:
    __slots__ = ()

    def __repr__(self) -> str:
        return "HIDDEN"


HIDDEN = _Hidden()

# level -> (operand bytes, stack depth, stack values, locals)
LEVELS: dict[str, tuple[bool, bool, bool, bool]] = {
    "L0": (False, False, False, False),
    "L1": (True, False, False, False),
    "L2": (True, True, False, False),
    "L3": (True, True, True, True),
    "L3-raw": (False, True, True, True),
    "L3-stackvals": (True, True, False, True),
    "L3-locals": (True, True, True, False),
}

_current = FULL


def set_level(level: str) -> None:
    """Select the capability level for every later behavior computation in this process."""
    global _current
    if level not in LEVELS:
        raise ValueError(f"unknown visibility level {level!r} (known: {sorted(LEVELS)})")
    _current = level


def current_level() -> str:
    return _current


def mask_events(events: list[dict[str, Any]], level: str | None = None) -> list[dict[str, Any]]:
    """Return ``events`` restricted to ``level`` (default: the current level). ``L3`` is the
    identity and returns the input list unchanged."""
    level = level or _current
    raw_v, sp_v, stack_v, loc_v = LEVELS[level]
    if all((raw_v, sp_v, stack_v, loc_v)):
        return events
    out = []
    for ev in events:
        ev = dict(ev)
        if ev["type"] == "step":
            if not raw_v:
                ev["raw"] = "?" * len(ev["raw"])
            if not sp_v:
                ev["stack"] = []
            elif not stack_v:
                ev["stack"] = [HIDDEN] * len(ev["stack"])
            if not loc_v:
                ev["locals"] = []
        elif not stack_v:
            # call arguments and return values travel over the operand stack
            for k in ("args", "result"):
                if k in ev:
                    ev[k] = [HIDDEN] * len(ev[k])
        out.append(ev)
    return out
