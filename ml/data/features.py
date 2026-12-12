"""Feature engineering for the classical models (docs/05).

Units (ADR-020):
  * T2 -- one vector per ``(build, physical byte)``, groups G1..G5;
  * T3 -- one vector per executed instruction site ``(build, func_id, byte_offset)``, D1..D4.

Mapping to the feature families of the implementation brief:
  opcode histogram / n-grams  -> G4 (histograms and bigrams over *behavior classes*; raw byte
                                 values are meaningless across builds and are never used)
  stack-effect features       -> G2
  local-variable access       -> G2 (store / read fractions, changed-slot statistics)
  contextual features         -> G1 (frequency, position) + G4 (neighbors), D2 for T3

Inputs come from :mod:`ml.data.behavior` (visible fields only). ``labels.json`` is read only
to attach the targets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import behavior as bh
from .behavior import BuildBehavior, build_behavior
from .loader import Build, is_noise

# The 27 semantic ops of the ISA (docs/02). Index = T2 class id.
SEMANTIC_OPS = ["VM_IDLE", "VM_STOP", "VM_IMM", "VM_DROP", "VM_COPY", "VM_SUMI", "VM_DIFI",
                "VM_PRDI", "VM_QUOI", "VM_REMI", "VM_NEGI", "VM_TEQ", "VM_TNE", "VM_TLT",
                "VM_TLE", "VM_TGT", "VM_TGE", "VM_LAND", "VM_LOR", "VM_LNOT", "VM_LDL", "VM_STL",
                "VM_GOTO", "VM_BRT", "VM_BRF", "VM_INVK", "VM_BACK"]
OP_INDEX = {op: i for i, op in enumerate(SEMANTIC_OPS)}

NC = bh.N_CLASSES
_POP_BINS, _PUSH_BINS = 4, 3


@dataclass
class FeatureTable:
    """Feature matrix + targets + per-row metadata."""
    X: np.ndarray
    y: dict[str, np.ndarray]
    meta: dict[str, np.ndarray]
    names: list[str]
    groups: dict[str, list[int]]
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def select(self, mask: np.ndarray) -> "FeatureTable":
        return FeatureTable(self.X[mask], {k: v[mask] for k, v in self.y.items()},
                            {k: v[mask] for k, v in self.meta.items()}, self.names, self.groups,
                            self.info)

    def where(self, **eq) -> "FeatureTable":
        """Rows whose metadata equal the given values, e.g. ``where(split="train", config="P")``."""
        mask = np.ones(len(self), dtype=bool)
        for k, v in eq.items():
            mask &= self.meta[k] == v
        return self.select(mask)

    def columns(self, drop_groups: Iterable[str] = ()) -> np.ndarray:
        """Column indices with the given feature groups removed (for group ablations)."""
        drop = {i for g in drop_groups for i in self.groups[g]}
        return np.array([i for i in range(self.X.shape[1]) if i not in drop], dtype=int)


def _concat(tables: list[FeatureTable], names, groups) -> FeatureTable:
    if not tables:
        return FeatureTable(np.zeros((0, len(names)), np.float32), {}, {}, names, groups)
    X = np.concatenate([t.X for t in tables])
    y = {k: np.concatenate([t.y[k] for t in tables]) for k in tables[0].y}
    meta = {k: np.concatenate([t.meta[k] for t in tables]) for k in tables[0].meta}
    info: dict = {}
    for t in tables:
        for k, v in t.info.items():
            info[k] = info.get(k, 0) + v
    return FeatureTable(X, y, meta, names, groups, info)


def _neighbors(bb: BuildBehavior):
    """Class of the previous / next step in trace order (``NC`` = none) for the pooled arrays."""
    prev, nxt = [], []
    for r in bb.runs:
        c = r.cls.astype(np.int64)
        prev.append(np.concatenate([[NC], c[:-1]]) if len(c) else c)
        nxt.append(np.concatenate([c[1:], [NC]]) if len(c) else c)
    return np.concatenate(prev), np.concatenate(nxt)


def _rel_pos(fid: np.ndarray, ip: np.ndarray) -> np.ndarray:
    pos = np.zeros(len(ip), dtype=np.float64)
    for f in np.unique(fid):
        m = fid == f
        pos[m] = ip[m] / max(1, ip[m].max())
    return pos


# --------------------------------------------------------------------------------------
# T2
# --------------------------------------------------------------------------------------

def _t2_names():
    g: dict[str, list[str]] = {
        "G1": ["exec_share", "site_share", "pos_mean", "pos_std", "frac_depth_gt0"],
        "G2": ["dsp_mean", "dsp_min", "dsp_max"]
              + [f"pp_{a}_{b}" for a in range(_POP_BINS) for b in range(_PUSH_BINS)]
              + ["frac_loc_changed", "frac_push_eq_local", "frac_push_bool", "frac_store",
                 "frac_local_read", "loc_idx_mean", "n_slots_log"],
        "G3": ["length", "n_opnd_log", "opnd_min", "opnd_max", "opnd_mean", "opnd_std",
               "frac_taken", "jump_abs_mean", "frac_depth_change"],
        "G4": [f"pred_{c}" for c in bh.CLASSES] + [f"succ_{c}" for c in bh.CLASSES]
              + [f"bi_{a}_{b}" for a in bh.CLASSES for b in bh.CLASSES],
        "G5": [f"probe_{p}" for p in bh.PROBES_BIN + bh.PROBES_UN],
    }
    names = [n for v in g.values() for n in v]
    idx = {n: i for i, n in enumerate(names)}
    return names, {k: [idx[n] for n in v] for k, v in g.items()}


T2_NAMES, T2_GROUPS = _t2_names()


def t2_build_table(build: Build, bb: BuildBehavior, step_mask: np.ndarray | None = None) -> FeatureTable:
    """One row per physical byte executed in the build.

    ``step_mask`` (analysis only, ADR-034) restricts the per-byte aggregation to the selected
    steps; neighbours are still taken from the full trace. Without it every step counts."""
    X_all = bb.concat("X")
    if X_all.shape[0] == 0:
        return _concat([], T2_NAMES, T2_GROUPS)
    use = np.ones(X_all.shape[0], dtype=bool) if step_mask is None else step_mask
    n = int(use.sum())
    if n == 0:
        return _concat([], T2_NAMES, T2_GROUPS)
    phys, fid, ip = bb.concat("phys_op"), bb.concat("fid"), bb.concat("ip")
    depth, opnd, length = bb.concat("depth"), bb.concat("opnd"), bb.concat("length")
    dflow = bb.concat("dflow")
    prev, nxt = _neighbors(bb)
    pos = _rel_pos(fid, ip)
    site = fid.astype(np.int64) * 1_000_003 + ip
    n_sites = len(np.unique(site[use]))
    I = bh.IDX
    labels = build.labels
    rows, ys, bytes_, shares = [], [], [], []
    for b in np.unique(phys[use]):
        m = (phys == b) & use
        sem = labels.semantic_of_byte(int(b))
        if sem not in OP_INDEX:
            continue
        x, k = X_all[m], int(m.sum())
        g1 = [k / n, len(np.unique(site[m])) / n_sites, pos[m].mean(), pos[m].std(),
              float((depth[m] > 0).mean())]
        pp = np.zeros((_POP_BINS, _PUSH_BINS))
        np.add.at(pp, (np.minimum(x[:, I["n_pop"]], _POP_BINS - 1).astype(int),
                       np.minimum(x[:, I["n_push"]], _PUSH_BINS - 1).astype(int)), 1)
        changed = x[:, I["loc_changed"]] > 0
        slots = x[changed, I["loc_idx"]]
        g2 = [x[:, I["dsp"]].mean(), x[:, I["dsp"]].min(), x[:, I["dsp"]].max(), *(pp / k).ravel(),
              changed.mean(), x[:, I["push_eq_local"]].mean(), x[:, I["push_bool"]].mean(),
              float(np.isfinite(dflow[m, 0]).mean()), x[:, I["opnd_eq_push_local"]].mean(),
              slots.mean() if len(slots) else 0.0, np.log1p(len(np.unique(slots)))]
        o = opnd[m]
        ol = np.log1p(np.maximum(o, 0).astype(np.float64))
        g3 = [float(length[m][0]), np.log1p(len(np.unique(o))), ol.min(), ol.max(), ol.mean(),
              ol.std(), x[:, I["taken"]].mean(), x[:, I["jump_log"]].mean(),
              float((x[:, I["depth_up"]] + x[:, I["depth_down"]]).mean())]
        bi = np.zeros((NC + 1, NC + 1))
        np.add.at(bi, (prev[m], nxt[m]), 1)
        bi /= k
        g4 = [*bi.sum(axis=1)[:NC], *bi.sum(axis=0)[:NC], *bi[:NC, :NC].ravel()]
        g5 = x[:, bh.GROUP_IDX["probes"]].mean(axis=0)
        rows.append(np.array([*g1, *g2, *g3, *g4, *g5], dtype=np.float32))
        ys.append(OP_INDEX[sem])
        bytes_.append(int(b))
        shares.append(k / n)
    return _table(build, np.stack(rows), {"semantic_op": np.array(ys, dtype=np.int64)},
                  {"byte": np.array(bytes_), "exec_share": np.array(shares)}, T2_NAMES, T2_GROUPS)


def _table(build: Build, X, y, extra_meta, names, groups, info=None) -> FeatureTable:
    k = X.shape[0]
    meta = {"build": np.array([build.key] * k), "program": np.array([build.program] * k),
            "config": np.array([build.config] * k), "seed": np.full(k, build.seed),
            "split": np.array([build.split] * k), **extra_meta}
    return FeatureTable(np.nan_to_num(X.astype(np.float32)), y, meta, names, groups, info or {})


# --------------------------------------------------------------------------------------
# T3
# --------------------------------------------------------------------------------------

_OFFSETS = (-3, -2, -1, 0, 1, 2, 3)


def _t3_names():
    g: dict[str, list[str]] = {
        "D1": [f"mean_{n}" for n in bh.FEATURE_NAMES] + ["rel_exec_count"],
        "D2": [f"ctx{o:+d}_{c}" for o in _OFFSETS for c in bh.CLASSES]
              + ["next_pops_my_push", "prev_pushed_my_pop"],
        "D3": [f"{n}{s}" for n in bh.DFLOW_NAMES for s in ("", "_applicable")],
        "D4": ["opnd_shared_sites", "pushed_zscore"],
    }
    names = [n for v in g.values() for n in v]
    idx = {n: i for i, n in enumerate(names)}
    return names, {k: [idx[n] for n in v] for k, v in g.items()}


T3_NAMES, T3_GROUPS = _t3_names()


def t3_build_table(build: Build, bb: BuildBehavior) -> FeatureTable:
    """One row per executed instruction site. Targets: ``is_dummy`` (primary), ``is_noise``."""
    X_all = bb.concat("X")
    n = X_all.shape[0]
    if n == 0:
        return _concat([], T3_NAMES, T3_GROUPS)
    fid, ip, opnd = bb.concat("fid"), bb.concat("ip"), bb.concat("opnd")
    cls, dflow, pushed = bb.concat("cls").astype(np.int64), bb.concat("dflow"), bb.concat("pushed")
    run = bb.run_index
    I = bh.IDX
    # class at each context offset (NC where the neighbor is outside the run)
    ctx = np.full((len(_OFFSETS), n), NC, dtype=np.int64)
    idx = np.arange(n)
    for q, o in enumerate(_OFFSETS):
        j = idx + o
        ok = (j >= 0) & (j < n)
        ok[ok] &= run[j[ok]] == run[ok]
        ctx[q, ok] = cls[j[ok]]
    npop, npush = X_all[:, I["n_pop"]], X_all[:, I["n_push"]]
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = run[1:] == run[:-1]
    next_pops = np.zeros(n)
    next_pops[:-1] = same_next[:-1] & (npush[:-1] > 0) & (npop[1:] == npush[:-1]) & (npush[1:] == 0)
    prev_pushed = np.zeros(n)
    prev_pushed[1:] = same_next[:-1] & (npop[1:] > 0) & (npush[:-1] == npop[1:]) & (npop[:-1] == 0)

    site_key = fid.astype(np.int64) * 1_000_003 + ip
    keys, inv, counts = np.unique(site_key, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(counts)])
    site_fid = (keys // 1_000_003).astype(np.int64)
    site_ip = (keys % 1_000_003).astype(np.int64)
    max_count = {f: counts[site_fid == f].max() for f in np.unique(site_fid)}
    # operand sharing between sites; pushed-value statistics per function
    site_opnd = np.array([opnd[order[bounds[s]]] for s in range(len(keys))])
    opnd_vals, opnd_counts = np.unique(site_opnd, return_counts=True)
    opnd_count = dict(zip(opnd_vals.tolist(), opnd_counts.tolist()))
    fn_stats = {}
    for f in np.unique(fid):
        v = pushed[(fid == f) & np.isfinite(pushed)]
        fn_stats[int(f)] = (v.mean(), v.std() + 1e-6) if len(v) else (0.0, 1.0)

    labels = build.labels
    rows, y_dummy, y_noise, executed_uids = [], [], [], set()
    keep = []
    for s in range(len(keys)):
        ins = labels.site(int(site_fid[s]), int(site_ip[s]))
        if ins is None:
            continue
        keep.append(s)
        executed_uids.add((int(site_fid[s]), ins["uid"]))
        m = order[bounds[s]:bounds[s + 1]]
        k = len(m)
        d1 = [*X_all[m].mean(axis=0), k / max_count[site_fid[s]]]
        d2 = []
        for q in range(len(_OFFSETS)):
            d2.extend(np.bincount(ctx[q, m], minlength=NC + 1)[:NC] / k)
        d2 += [next_pops[m].mean(), prev_pushed[m].mean()]
        d3 = []
        for c in range(dflow.shape[1]):
            v = dflow[m, c]
            ok = np.isfinite(v)
            d3 += [float(v[ok].mean()) if ok.any() else 0.0, float(ok.mean())]
        pv = pushed[m]
        pv = pv[np.isfinite(pv)]
        mu, sd = fn_stats[int(site_fid[s])]
        so = int(site_opnd[s])
        d4 = [0.0 if so < 0 else np.log1p(opnd_count[so] - 1),
              float((pv.mean() - mu) / sd) if len(pv) else 0.0]
        rows.append(np.array([*d1, *d2, *d3, *d4], dtype=np.float32))
        y_dummy.append(int(bool(ins.get("is_dummy", False))))
        y_noise.append(int(is_noise(ins)))
    if not rows:
        return _concat([], T3_NAMES, T3_GROUPS)
    keep = np.array(keep)
    X = np.stack(rows)
    g = {n: i for i, n in enumerate(T3_NAMES)}
    # Non-ML analyst baseline (docs/05): dead store, or push consumed by a pop-only instruction.
    rule = (((X[:, g["dead_store"]] == 1.0) & (X[:, g["dead_store_applicable"]] > 0))
            | ((X[:, g["push_to_poponly"]] == 1.0) & (X[:, g["push_to_poponly_applicable"]] > 0)))
    # Coverage statistic: dummy instructions that never execute are outside T3's scope.
    n_dummy = n_dummy_unexec = 0
    for f in labels.functions:
        for ins in f.instructions:
            if ins.get("is_dummy"):
                n_dummy += 1
                n_dummy_unexec += (f.func_id, ins["uid"]) not in executed_uids
    return _table(build, X, {"is_dummy": np.array(y_dummy), "is_noise": np.array(y_noise)},
                  {"fid": site_fid[keep], "ip": site_ip[keep], "n_exec": counts[keep],
                   "rule": rule.astype(np.int64)},
                  T3_NAMES, T3_GROUPS,
                  {"n_dummy_instructions": n_dummy, "n_dummy_never_executed": n_dummy_unexec})


# --------------------------------------------------------------------------------------
# dataset level
# --------------------------------------------------------------------------------------

def extract(builds: Iterable[Build], task: str, cache_dir: Path | str | None = None,
            content_hash: str = "nohash") -> FeatureTable:
    """Feature table over many builds for ``task`` in ``{"t2", "t3"}``."""
    fn, names, groups = {"t2": (t2_build_table, T2_NAMES, T2_GROUPS),
                         "t3": (t3_build_table, T3_NAMES, T3_GROUPS)}[task]
    tables = []
    for b in builds:
        t = fn(b, build_behavior(b, cache_dir, content_hash))
        if len(t):
            tables.append(t)
    return _concat(tables, names, groups)
