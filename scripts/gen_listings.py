"""Generate the before/after listings of report chapter 3 from datagen labels (docs/07: listings are
generated, never hand-written).

    (cd minivm && go run ./tools/datagen -configs plain,junk,opaque,flatten,encode,permute,shuffle,subst,noise,transpose,bogus \
        -seeds 1 -output <DS> -clean -max-steps 1000000)
    python3 scripts/gen_listings.py <DS> report/listings

Listings of the running example ``gcd`` (build seed index 0) and, for a pass that leaves ``gcd``
unchanged, of the first function of the fixed list ``EXAMPLES`` it changes: every instruction in address order with
its physical opcode byte, its semantic operation and operands (the constant's value for ``VM_IMM``,
whose operand is a pool index), and the label fields that mark it (origin, dummy, opaque predicate,
encoded constant, source block). ``plain`` of ``gcd`` is written in full; for each pass an excerpt
starts two instructions before the first instruction that differs from ``plain`` of the same
function and spans ``WINDOW`` instructions (a function of at most ``WHOLE`` instructions is listed in
full). For the passes in ``LAYOUT_KEPT`` each line names the byte or operand it had before. ``listings.tex`` holds the function name per pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXAMPLES = ("gcd", "sum_digits", "pow_by_squaring", "collatz_len", "popcount", "fib_iter", "factorial_rec",
            "reverse_digits", "fletcher16", "lcg_prng", "count_divisors", "tri_classify", "ackermann")
PASSES = ("junk", "opaque", "flatten", "encode", "permute", "shuffle", "subst", "noise", "transpose", "bogus")
WINDOW = 14
WHOLE = 20                          # functions up to this length are listed in full
LAYOUT_KEPT = {"permute", "shuffle"}  # passes that keep every instruction in place


def instructions(ds: Path, cfg: str, prog: str = "gcd") -> list[dict]:
    lab = json.loads((ds / "data" / prog / cfg / "seed=0" / "input=0" / "labels.json").read_text())
    fn = next(f for f in lab["functions"] if f["name"] == prog)
    return sorted(fn["instructions"], key=lambda x: x["byte_offset"])


def mark(i: dict) -> str:
    out = [i.get("origin") or "?"]
    if i.get("is_dummy"):
        out.append(f"dummy:{i['dummy_kind']}" if i.get("dummy_kind") else "dummy")
    if i.get("opaque_id") is not None:
        out.append(f"opaque#{i['opaque_id']}")
    ei = i.get("encoded_immediate")
    if ei:
        out.append(f"enc:{ei.get('scheme')}={ei.get('original')}")
    if i.get("src_block") is not None:
        out.append(f"blk{i['src_block']}")
    return " ".join(out)


def operands(i: dict) -> str:
    if i["semantic_op"] == "VM_IMM" and i.get("imm") is not None:
        return f"={i['imm']}"
    return ",".join(str(o) for o in i.get("operands") or [])


def line(i: dict, before: dict | None = None) -> str:
    """``before``: the instruction at the same position without the pass (passes that keep the
    layout, e.g. opcode remapping and slot shuffling); its byte / operands are shown where they differ."""
    was = ""
    if before is not None and before["semantic_op"] == i["semantic_op"]:
        d = []
        if before["physical_opcode"] != i["physical_opcode"]:
            d.append(f"byte was {before['physical_opcode']:02x}")
        if operands(before) != operands(i):
            d.append(f"operand was {operands(before)}")
        was = f" ({', '.join(d)})" if d else ""
    return (f"{i['byte_offset']:04x}  {i['physical_opcode']:02x}  {i['semantic_op']:<9} {operands(i):<9}"
            f" ; {mark(i)}{was}")


def key(i: dict) -> tuple:
    return (i["physical_opcode"], i["semantic_op"], tuple(i.get("operands") or []), i.get("origin"),
            i.get("src_block"))


def first_change(ins: list[dict], base: list[dict]) -> int | None:
    k = next((k for k, i in enumerate(ins) if k >= len(base) or key(i) != key(base[k])), None)
    if k is None and len(ins) != len(base):
        k = len(base)
    return k


def main(ds: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plain = instructions(ds, "plain")
    head = "addr  op  operation operands  ; labels"
    (out / "gcd_plain.txt").write_text("\n".join([head] + [line(i) for i in plain]) + "\n")
    macros = []
    for p in PASSES:
        for prog in EXAMPLES:
            base, ins = instructions(ds, "plain", prog), instructions(ds, p, prog)
            first = first_change(ins, base)
            if first is not None:
                break
        else:
            raise SystemExit(f"{p}: no example function changes")
        a = max(0, first - 2)
        aligned = p in LAYOUT_KEPT
        if len(ins) <= WHOLE:
            a, w = 0, len(ins)
        else:
            w = WINDOW
        lines = [head] + [line(i, base[a + k] if aligned else None) for k, i in enumerate(ins[a:a + w])]
        if a + w < len(ins):
            lines.append(f"... ({len(ins)} instructions; without the pass {len(base)})")
        (out / f"pass_{p}.txt").write_text("\n".join(lines) + "\n")
        macros.append(f"\\newcommand{{\\LstFunc{p.title()}}}{{{prog.replace('_', chr(92) + '_')}}}")
        print(f"{p}: {prog}, {len(ins)} instructions (plain {len(base)}), first change at {first}")
    (out / "listings.tex").write_text("% generated by scripts/gen_listings.py\n" + "\n".join(macros) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
