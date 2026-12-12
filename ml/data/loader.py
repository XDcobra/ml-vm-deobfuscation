"""Dataset loader: traces + labels, by-function split enforcement, visible-field whitelist.

Trace lines are read in the format the Go tracer actually emits
(``minivm/runtime/jsontrace.go``, ADR-021):

    {"type":"call","fn":"gcd","fid":0,"args":[48,36],"depth":0}
    {"type":"step","fn":"gcd","fid":0,"ip":4,"op":160,"raw":"000000","args":[0],
     "stack":[48,36],"locals":[48,36,0,0,0],"depth":0}
    {"type":"return","fn":"gcd","fid":0,"result":12,"depth":0}

``type`` is the event kind and ``op`` the physical opcode byte. ``sp`` is optional on disk
(only the lite tracer writes it, as the untruncated stack depth); when absent it is
``len(stack)``. Parsed events use the same key names (``type``, ``op``).

Accepted directory layouts:

    dataset/data/<program>/<config>/seed=<k>/labels.json
    dataset/data/<program>/<config>/seed=<k>/input=<i>/trace.jsonl[.gz]

or a ``labels.json`` inside each ``input=<i>/`` directory (flat ``instructions`` list, CFGs
as edge lists). The pre-ADR-021 spelling ``ev``/``phys_op``/``ret`` is still accepted on read.

Rules enforced here:
  * splits are read from ``splits/*.txt``; a function in more than one split raises ``SplitError``;
  * a program directory that is in no split raises ``SplitError``;
  * trace lines are filtered through ``VISIBLE_FIELDS`` -- label fields (``sem_op``, decoded
    ``args``, ``imm``, ``fn``) never leave :func:`read_trace`;
  * the dataset is opened read-only.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Iterator

SPLITS = ("train", "val", "test")

# Attacker-visible fields per event type (docs/04). Everything else is dropped at parse time.
VISIBLE_FIELDS: dict[str, tuple[str, ...]] = {
    "step": ("fid", "depth", "ip", "op", "raw", "sp", "stack", "locals"),
    "call": ("fid", "depth", "args"),
    "return": ("fid", "depth", "result"),
}
# Fields that are supervision only. Listed for the leakage test; never copied into events.
LABEL_FIELDS = frozenset({"sem_op", "imm", "fn"})  # plus step-level "args"

# Legacy (pre-ADR-021) spellings, accepted on read only.
_EVENT_ALIASES = {"ret": "return"}
_KEY_ALIASES = {"phys_op": "op"}


class SplitError(ValueError):
    """Raised when the by-function split contract is violated."""


# --------------------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------------------

def _read_names(path: Path) -> list[str]:
    names = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    return names


def validate_splits(splits: dict[str, list[str]]) -> dict[str, list[str]]:
    """Assert that every function appears in exactly one split. Raises ``SplitError``."""
    seen: dict[str, str] = {}
    for split in SPLITS:
        if split not in splits:
            raise SplitError(f"missing split '{split}'")
        names = splits[split]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise SplitError(f"split '{split}' lists functions more than once: {dup}")
        for n in names:
            if n in seen:
                raise SplitError(f"function '{n}' appears in both '{seen[n]}' and '{split}' "
                                 "(splits must be disjoint by function)")
            seen[n] = split
    return splits


def load_splits(root: Path | str) -> dict[str, list[str]]:
    """Read ``splits/{train,val,test}.txt`` and enforce disjointness."""
    root = Path(root)
    splits = {}
    for split in SPLITS:
        path = root / "splits" / f"{split}.txt"
        if not path.exists():
            raise SplitError(f"split file missing: {path}")
        splits[split] = _read_names(path)
    return validate_splits(splits)


def lofo_folds(root: Path | str) -> list[dict[str, list[str]]]:
    """Leave-one-family-out folds from ``splits/families.json`` (docs/04).

    Fold k: family k is test, the next family (cyclic) is val, the rest is train.
    """
    with open(Path(root) / "splits" / "families.json", "r", encoding="utf-8") as fh:
        prog_family: dict[str, str] = json.load(fh)
    families = sorted(set(prog_family.values()))
    folds = []
    for k, fam in enumerate(families):
        val_fam = families[(k + 1) % len(families)]
        fold = {"train": [], "val": [], "test": []}
        for prog in sorted(prog_family):
            f = prog_family[prog]
            fold["test" if f == fam else "val" if f == val_fam else "train"].append(prog)
        folds.append(validate_splits(fold))
    return folds


def assert_disjoint_programs(*groups: Iterable["Build"]) -> None:
    """Assert that no program occurs in two of the given build collections."""
    sets = [{b.program for b in g} for g in groups]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            common = sets[i] & sets[j]
            if common:
                raise SplitError(f"function leakage between splits: {sorted(common)}")


# --------------------------------------------------------------------------------------
# traces
# --------------------------------------------------------------------------------------

def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def parse_event(obj: dict[str, Any]) -> dict[str, Any] | None:
    """Reduce one raw trace line to its attacker-visible fields (or ``None`` to skip it)."""
    ev = obj.get("type", obj.get("ev"))
    ev = _EVENT_ALIASES.get(ev, ev)
    fields = VISIBLE_FIELDS.get(ev)
    if fields is None:  # "error", unknown
        return None
    out: dict[str, Any] = {"type": ev}
    for key in fields:
        out[key] = obj.get(key)
    for alias, key in _KEY_ALIASES.items():
        if key in fields and out[key] is None:
            out[key] = obj.get(alias)
    if out.get("fid") is None:
        out["fid"] = 0
    if out.get("depth") is None:
        out["depth"] = 0
    if ev == "step":
        out["stack"] = out["stack"] or []
        out["locals"] = out["locals"] or []
        out["raw"] = out["raw"] or ""
        if out["sp"] is None:
            out["sp"] = len(out["stack"])
    elif ev == "return":
        res = out["result"]
        out["result"] = res if isinstance(res, list) else ([] if res is None else [res])
    else:
        out["args"] = out["args"] or []
    return out


def read_trace(path: Path | str) -> list[dict[str, Any]]:
    """Read one trace file; returns visible-only ``step``/``call``/``return`` events in order."""
    events = []
    with _open_text(Path(path)) as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = parse_event(json.loads(line))
            if ev is not None:
                events.append(ev)
    return events


# --------------------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------------------

@dataclass
class FuncLabels:
    name: str
    func_id: int
    instructions: list[dict[str, Any]]
    ir_true: list[dict[str, Any]]
    cfg_true: list[dict[str, Any]]
    cfg_observed: list[dict[str, Any]]
    flattened: bool = False
    by_offset: dict[int, dict[str, Any]] = field(default_factory=dict)
    by_uid: dict[Any, dict[str, Any]] = field(default_factory=dict)
    ir_by_uid: dict[Any, dict[str, Any]] = field(default_factory=dict)
    jump_forward: dict[Any, bool] = field(default_factory=dict)

    def __post_init__(self):
        self.by_offset = {ins["byte_offset"]: ins for ins in self.instructions}
        self.by_uid = {ins["uid"]: ins for ins in self.instructions}
        self.ir_by_uid = {e["uid"]: e for e in self.ir_true}
        # Jump targets in ir_true are label ids; a label is the operand of a VM_IDLE marker entry.
        # The direction of a jump is the position of its label relative to the jump (ADR-037).
        label_pos: dict[Any, int] = {}
        for k, e in enumerate(self.ir_true):
            if _ir_op(e) == "VM_IDLE" and e.get("operands"):
                label_pos.setdefault(e["operands"][0], k)
        for k, e in enumerate(self.ir_true):
            ops = e.get("operands") or []
            if _ir_op(e) in ("VM_GOTO", "VM_BRT", "VM_BRF") and ops and ops[0] in label_pos:
                self.jump_forward[e["uid"]] = label_pos[ops[0]] > k


def _ir_op(e: dict[str, Any]) -> str:
    return e["op"] if "op" in e else e.get("semantic_op", "")


def is_noise(instr: dict[str, Any]) -> bool:
    """T3 secondary label: the instruction has no original counterpart."""
    if "origin_uid" in instr:
        return instr["origin_uid"] is None
    return bool(instr.get("is_dummy", False))


def _norm_cfg(cfg: Any) -> list[dict[str, Any]]:
    """Normalise a CFG to a list of ``{block_id, succ, instr_uids, role, src_block}`` blocks."""
    if not cfg:
        return []
    if isinstance(cfg[0], dict):
        return [{"block_id": b["block_id"], "succ": list(b.get("succ") or []),
                 "instr_uids": list(b.get("instr_uids") or []), "role": b.get("role", "body"),
                 "src_block": b.get("src_block")} for b in cfg]
    nodes = sorted({n for edge in cfg for n in edge})
    succ = {n: [] for n in nodes}
    for u, v in cfg:
        succ[u].append(v)
    return [{"block_id": n, "succ": succ[n], "instr_uids": [], "role": "body", "src_block": None}
            for n in nodes]


class BuildLabels:
    """Parsed ``labels.json`` of one build. Supervision / join keys only -- never model input."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.config = raw.get("config")
        self.perm: dict[int, str] = {int(k): v for k, v in
                                     (raw.get("opcode_permutation") or {}).items()}
        self.functions: list[FuncLabels] = []
        funcs = raw.get("functions") or []
        if isinstance(funcs, dict):  # simplified layout: {"name": {cfg_true, cfg_observed}}
            flat = raw.get("instructions") or []
            for fid, (name, f) in enumerate(funcs.items()):
                self.functions.append(FuncLabels(
                    name=name, func_id=fid, instructions=flat if fid == 0 else [], ir_true=[],
                    cfg_true=_norm_cfg(f.get("cfg_true")),
                    cfg_observed=_norm_cfg(f.get("cfg_observed"))))
        else:
            for f in funcs:
                self.functions.append(FuncLabels(
                    name=f.get("name", ""), func_id=int(f.get("func_id", len(self.functions))),
                    instructions=f.get("instructions") or [], ir_true=f.get("ir_true") or [],
                    cfg_true=_norm_cfg(f.get("cfg_true")),
                    cfg_observed=_norm_cfg(f.get("cfg_observed")),
                    flattened=bool(f.get("flattened", False))))
        self.by_fid = {f.func_id: f for f in self.functions}

    def site(self, fid: int, ip: int) -> dict[str, Any] | None:
        """Join key ``(func_id, byte_offset)`` -> instruction record."""
        f = self.by_fid.get(fid)
        return None if f is None else f.by_offset.get(ip)

    def semantic_of_byte(self, byte: int) -> str | None:
        if byte in self.perm:
            return self.perm[byte]
        for f in self.functions:
            for ins in f.instructions:
                if ins.get("physical_opcode") == byte:
                    return ins.get("semantic_op")
        return None


# --------------------------------------------------------------------------------------
# builds / dataset
# --------------------------------------------------------------------------------------

@dataclass
class Build:
    """One ``(program, config, seed)`` compile and its input runs."""
    program: str
    config: str
    seed: int
    split: str
    path: Path

    @property
    def key(self) -> str:
        return f"{self.program}/{self.config}/seed={self.seed}"

    @cached_property
    def input_dirs(self) -> list[Path]:
        dirs = [d for d in self.path.iterdir() if d.is_dir() and d.name.startswith("input=")]
        return sorted(dirs, key=lambda d: int(d.name.split("=", 1)[1]))

    @cached_property
    def labels(self) -> BuildLabels:
        path = self.path / "labels.json"
        if not path.exists() and self.input_dirs:
            path = self.input_dirs[0] / "labels.json"
        with open(path, "r", encoding="utf-8") as fh:
            return BuildLabels(json.load(fh))

    def trace_paths(self) -> list[Path]:
        paths = []
        for d in self.input_dirs:
            for name in ("trace.jsonl.gz", "trace.jsonl"):
                if (d / name).exists():
                    paths.append(d / name)
                    break
        return paths

    def traces(self) -> list[list[dict[str, Any]]]:
        """Visible-only event lists, one per input run."""
        return [read_trace(p) for p in self.trace_paths()]


class Dataset:
    """Read-only view of ``dataset/`` with by-function splits enforced at construction."""

    def __init__(self, root: Path | str, splits: dict[str, list[str]] | None = None):
        self.root = Path(root)
        if not (self.root / "data").is_dir():
            raise FileNotFoundError(
                f"dataset not found at {self.root} (expected {self.root / 'data'}); generate it "
                "with minivm/tools/datagen or use ml/tests/mockgen.py for a mock dataset")
        self.splits = validate_splits(splits) if splits is not None else load_splits(self.root)
        self.split_of = {n: s for s in SPLITS for n in self.splits[s]}
        self._builds: list[Build] = []
        for prog_dir in sorted(p for p in (self.root / "data").iterdir() if p.is_dir()):
            program = prog_dir.name
            if program not in self.split_of:
                raise SplitError(f"program '{program}' has data but is in no split")
            for cfg_dir in sorted(p for p in prog_dir.iterdir() if p.is_dir()):
                for seed_dir in sorted(p for p in cfg_dir.iterdir()
                                       if p.is_dir() and p.name.startswith("seed=")):
                    self._builds.append(Build(program, cfg_dir.name,
                                              int(seed_dir.name.split("=", 1)[1]),
                                              self.split_of[program], seed_dir))
        # No function may be visible from two splits (also guards custom LOFO folds).
        assert_disjoint_programs(*(self.builds(s) for s in SPLITS))

    @cached_property
    def manifest(self) -> dict[str, Any]:
        path = self.root / "manifest.json"
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    @property
    def content_hash(self) -> str:
        return str(self.manifest.get("content_sha256") or "nohash")

    def configs(self) -> list[str]:
        return sorted({b.config for b in self._builds})

    def builds(self, split: str | None = None,
               configs: Iterable[str] | None = None) -> list[Build]:
        cfgs = set(configs) if configs is not None else None
        return [b for b in self._builds
                if (split is None or b.split == split) and (cfgs is None or b.config in cfgs)]

    def __iter__(self) -> Iterator[Build]:
        return iter(self._builds)

    def __len__(self) -> int:
        return len(self._builds)
