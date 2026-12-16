"""Generate the E12 prompt using the packed trace header and the minivm ISA."""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ISA_FILE = HERE.parent / "minivm" / "isa" / "isa.go"
CONFIG_FILE = HERE.parent / "minivm" / "tools" / "datagen" / "backend.go"
PASS_DESCRIPTIONS = {
    "shuffle": "Slot shuffling changes where local variables are stored.",
    "junk": "Junk adds computations whose results are unused.",
    "bogus": "Bogus loops add iterations that preserve the function result.",
    "noise": "Stack noise adds operations that preserve the effective stack state.",
    "opaque": "Opaque predicates add branches whose outcomes are predetermined.",
    "subst": "Instruction substitution replaces operations with equivalent sequences.",
    "transpose": "Block transposition reorders blocks while preserving control flow.",
    "flatten": "Control-flow flattening routes block transitions through a dispatcher.",
    "encode": "Constant encoding reconstructs constant values at runtime.",
    "permute": "Opcode permutation randomizes byte assignments for each build, and handler duplication can give an operation several aliases.",
}
ISA_ROW = re.compile(
    r'\{\s*(VM_\w+),\s*"(VM_\w+)",\s*0x[0-9A-Fa-f]+,\s*'
    r'(nil|\[\]ArgKind\{[^}]*\}),\s*(-?\d+),\s*(-?\d+),\s*"(\w+)"\s*\},'
)


def parse_isa(path: Path = ISA_FILE) -> list[tuple[str, str, str, int, int]]:
    source = path.read_text(encoding="utf-8")
    table = re.search(r"Table\s*=\s*\[NumOps\]Info\{\s*\n(.*?)^\s*\}", source, re.M | re.S)
    if table is None:
        raise ValueError(f"ISA table not found in {path}")

    rows = []
    for line in table[1].splitlines():
        row = ISA_ROW.fullmatch(line.strip())
        if row is None or row[1] != row[2]:
            raise ValueError(f"unrecognized ISA row in {path}: {line}")
        _, name, kinds, pop, push, op_class = row.groups()
        operands = []
        if kinds != "nil":
            for operand in kinds.removeprefix("[]ArgKind{").removesuffix("}").split(","):
                match = re.fullmatch(r"Arg(U8|U16|U24|Rel16)", operand.strip())
                if match is None:
                    raise ValueError(f"unrecognized operand kind in {path}: {operand}")
                operands.append(match[1])
        rows.append((name, op_class, ", ".join(operands) or "—", int(pop), int(push)))
    if len(rows) != 27 or len({row[0] for row in rows}) != 27:
        raise ValueError(f"expected 27 distinct operations in {path}, parsed {len(rows)} rows")
    return sorted(rows)


def config_passes(config: str, path: Path = CONFIG_FILE) -> list[str]:
    source = path.read_text(encoding="utf-8")
    table = re.search(r"^var allConfigs\s*=\s*\[\]Config\{\s*\n(.*?)^\}", source, re.M | re.S)
    if table is None:
        raise ValueError(f"allConfigs table not found in {path}")
    entries = re.split(r"^[ \t]*\{Name:\s*", table[1], flags=re.M)[1:]
    for entry in entries:
        if not entry.startswith(f'"{config}"'):
            continue
        passes = re.search(r"\bPasses:\s*\[\]string\{([^}]*)\}", entry)
        if passes is None:
            if re.search(r"\bPasses:", entry):
                raise ValueError(f"cannot parse Passes for {config!r} in {path}")
            return []
        return json.loads(f"[{passes[1].strip().removesuffix(',')}]")
    raise ValueError(f"configuration {config!r} not found in allConfigs in {path}")


def make_prompt(pack: Path, config: str | None = None) -> None:
    packed_config = json.loads((pack / "pack.json").read_text(encoding="utf-8"))["config"]
    if config is not None and config != packed_config:
        raise ValueError(f"requested configuration {config!r} differs from pack.json ({packed_config!r})")
    passes = config_passes(packed_config)
    pass_lines = []
    for name in passes:
        if name not in PASS_DESCRIPTIONS:
            raise ValueError(f"missing prompt description for pass {name!r}")
        pass_lines.append(f"- {PASS_DESCRIPTIONS[name]}")
    with (pack / "traces.txt").open(encoding="utf-8") as traces:
        header = []
        for line in traces:
            if line.startswith("# run "):
                break
            if not line.startswith("# "):
                raise ValueError("invalid trace header in traces.txt")
            header.append(line.rstrip("\n"))
        else:
            raise ValueError("no run marker found in traces.txt")
    if not header:
        raise ValueError("missing trace header in traces.txt")

    table = ["| Mnemonic | Class | Operands | Pop | Push |", "| --- | --- | --- | ---: | ---: |"]
    for name, op_class, operands, pop, push in parse_isa():
        table.append(f"| `{name}` | {op_class} | {operands} | {pop} | {push} |")
    template = (HERE / "prompt_template.md").read_text(encoding="utf-8")
    prompt = template.replace("{{TRACE_HEADER}}", "\n".join(header))
    prompt = prompt.replace("{{PASSES}}", "\n".join(pass_lines) or "The build has no enabled passes.")
    prompt = prompt.replace("{{ISA_TABLE}}", "\n".join(table))
    (pack / "prompt.md").write_text(prompt, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--config", help="Configuration to verify against pack.json (defaults to pack.json)")
    make_prompt(**vars(parser.parse_args()))
