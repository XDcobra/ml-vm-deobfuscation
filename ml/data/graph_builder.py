"""CFG graphs for the GNN: one graph per ``(build, function)`` (docs/05).

Two CFG sources (the ablation):
  * ``labels`` -- blocks and edges from ``labels.cfg_observed`` (supervised upper bound);
  * ``trace``  -- blocks and edges reconstructed from the build's traces alone
                  (attacker-realistic; covers executed code only).

In both modes node *features* come from the traces. Node *labels* (task G1, block role:
``body`` / ``dispatcher`` / ``noise``) come from ``labels.json``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from . import behavior as bh
from .behavior import BuildBehavior, build_behavior
from .loader import Build, FuncLabels, is_noise

ROLES = ["body", "dispatcher", "noise"]
CFG_SOURCES = ("labels", "trace")

NODE_FEATURES = ([f"cls_{c}" for c in bh.CLASSES]
                 + ["n_instr_log", "exec_log", "in_deg", "out_deg", "mean_dsp", "ends_cond",
                    "self_loop", "executed"]
                 + [f"mean_{n}" for n in bh.FEATURE_NAMES])
NODE_DIM = len(NODE_FEATURES)


@dataclass
class GraphSample:
    x: np.ndarray           # [N, NODE_DIM] float32
    edge_index: np.ndarray  # [2, E] int64
    edge_attr: np.ndarray   # [E, 2] float32: log transition count, backward flag
    y: np.ndarray           # [N] int64 role index
    meta: dict

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])


def _role(instrs: list[dict], block_role: str | None = None) -> int:
    if not instrs:
        return ROLES.index("dispatcher") if block_role == "dispatcher" else ROLES.index("body")
    if not all(is_noise(i) for i in instrs):
        return ROLES.index("body")
    n_flat = sum(i.get("origin") == "flatten" for i in instrs)
    if block_role == "dispatcher" or 2 * n_flat >= len(instrs) and n_flat > 0:
        return ROLES.index("dispatcher")
    return ROLES.index("noise")


def _function_stats(bb: BuildBehavior, fid: int):
    """Per executed instruction site of a function: stats and observed in-frame transitions."""
    f_all = bb.concat("fid")
    m = f_all == fid
    ip, nxt, X = bb.concat("ip")[m], bb.concat("next_ip")[m], bb.concat("X")[m]
    cls, length = bb.concat("cls")[m], bb.concat("length")[m]
    sites: dict[int, dict] = {}
    order = np.argsort(ip, kind="stable")
    ips, starts = np.unique(ip[order], return_index=True)
    bounds = list(starts) + [len(order)]
    for k, a in enumerate(ips.tolist()):
        idx = order[bounds[k]:bounds[k + 1]]
        sites[a] = {"n": len(idx), "sum": X[idx].sum(axis=0), "len": int(length[idx[0]]),
                    "cls": int(np.bincount(cls[idx], minlength=bh.N_CLASSES).argmax()),
                    "taken": bool(X[idx, bh.IDX["taken"]].any()),
                    "fall": bool((X[idx, bh.IDX["taken"]] == 0).any() and (nxt[idx] >= 0).any())}
    trans: dict[tuple[int, int], int] = {}
    ok = nxt >= 0
    pairs, counts = np.unique(np.stack([ip[ok], nxt[ok]], axis=1), axis=0, return_counts=True) \
        if ok.any() else (np.zeros((0, 2), int), np.zeros(0, int))
    for (a, b), c in zip(pairs.tolist(), counts.tolist()):
        trans[(a, b)] = c
    return sites, trans


def _trace_blocks(sites: dict[int, dict], trans: dict[tuple[int, int], int]) -> list[list[int]]:
    """Basic blocks (lists of instruction offsets) recovered from executed code only."""
    ips = sorted(sites)
    if not ips:
        return []
    leaders = {ips[0]}
    for (a, b), _ in trans.items():
        if b != a + sites[a]["len"]:
            leaders.add(b)                      # observed jump target
    for k, a in enumerate(ips):
        s = sites[a]
        transfer = s["taken"] or s["len"] == 3 or s["cls"] == bh.C_CALL and not any(
            src == a for (src, _) in trans)     # control transfer (jump / return)
        if k + 1 < len(ips):
            nxt = ips[k + 1]
            if transfer or nxt != a + s["len"]:
                leaders.add(nxt)                # instruction after a transfer / a coverage gap
    blocks: list[list[int]] = []
    for a in ips:
        if a in leaders or not blocks:
            blocks.append([a])
        else:
            blocks[-1].append(a)
    return blocks


def _features(blocks: list[list[int]], sites: dict[int, dict], edges: dict[tuple[int, int], int]):
    n = len(blocks)
    x = np.zeros((n, NODE_DIM), np.float32)
    F = {name: i for i, name in enumerate(NODE_FEATURES)}
    indeg, outdeg = np.zeros(n), np.zeros(n)
    for (u, v) in edges:
        outdeg[u] += 1
        indeg[v] += 1
        if u == v:
            x[u, F["self_loop"]] = 1.0
    off = F["mean_" + bh.FEATURE_NAMES[0]]
    for b, ips in enumerate(blocks):
        ex = [sites[a] for a in ips if a in sites]
        x[b, F["n_instr_log"]] = np.log1p(len(ips))
        x[b, F["in_deg"]], x[b, F["out_deg"]] = indeg[b], outdeg[b]
        if not ex:
            continue
        total = sum(s["n"] for s in ex)
        for s in ex:
            x[b, s["cls"]] += 1.0 / len(ex)
        mean = sum(s["sum"] for s in ex) / total
        x[b, off:off + bh.DIM] = mean
        x[b, F["exec_log"]] = np.log1p(total / len(ex))
        x[b, F["mean_dsp"]] = mean[bh.IDX["dsp"]]
        last = sites.get(ips[-1])
        x[b, F["ends_cond"]] = 1.0 if last and last["taken"] and last["fall"] else 0.0
        x[b, F["executed"]] = 1.0
    return x


def _edge_arrays(edges: dict[tuple[int, int], int]):
    if not edges:
        return np.zeros((2, 0), np.int64), np.zeros((0, 2), np.float32)
    keys = sorted(edges)
    ei = np.array(keys, np.int64).T
    ea = np.array([[np.log1p(edges[k]), float(k[1] <= k[0])] for k in keys], np.float32)
    return ei, ea


def _label_block_members(fl: FuncLabels) -> list[list[int]]:
    """Byte offsets of every ``cfg_observed`` block, including instructions the block does not
    list. Constant encoding runs after flattening, so the decode sequence that replaces a constant
    is missing from the recorded blocks; it sits where the constant was, and is attached to the
    block of the nearest preceding listed instruction (the following one at the function start)."""
    owner = {fl.by_uid[u]["byte_offset"]: k for k, blk in enumerate(fl.cfg_observed)
             for u in blk["instr_uids"] if u in fl.by_uid}
    members: list[list[int]] = [[] for _ in fl.cfg_observed]
    offsets = sorted(fl.by_offset)
    pending, current = [], None
    for a in offsets:
        if a in owner:
            current = owner[a]
            if pending:                       # unlisted code before the first listed instruction
                members[current].extend(pending)
                pending = []
            members[current].append(a)
        elif current is None:
            pending.append(a)
        else:
            members[current].append(a)
    return [sorted(m) for m in members]


def function_graph(build: Build, bb: BuildBehavior, fl: FuncLabels,
                   cfg_source: str) -> GraphSample | None:
    if cfg_source not in CFG_SOURCES:
        raise ValueError(f"cfg_source must be one of {CFG_SOURCES}")
    sites, trans = _function_stats(bb, fl.func_id)
    if cfg_source == "trace":
        blocks = _trace_blocks(sites, trans)
        roles = [None] * len(blocks)
    else:
        blocks, roles, ids = [], [], []
        for blk, offs in zip(fl.cfg_observed, _label_block_members(fl)):
            blocks.append(offs)
            roles.append(blk.get("role"))
            ids.append(blk["block_id"])
    if not blocks:
        return None
    block_of = {a: b for b, ips in enumerate(blocks) for a in ips}
    edges: dict[tuple[int, int], int] = {}
    if cfg_source == "labels":
        pos = {bid: k for k, bid in enumerate(ids)}
        for k, blk in enumerate(fl.cfg_observed):
            for s in blk["succ"]:
                if s in pos:
                    edges[(k, pos[s])] = 0
    for (a, b), c in trans.items():
        if a not in block_of or b not in block_of:
            continue
        u, v = block_of[a], block_of[b]
        inter = a == blocks[u][-1] and b == blocks[v][0]
        if cfg_source == "trace":
            if inter and (u != v or b != a + sites[a]["len"]):
                edges[(u, v)] = edges.get((u, v), 0) + c
        elif (u, v) in edges and inter:
            edges[(u, v)] += c
    x = _features(blocks, sites, edges)
    y = np.array([_role([fl.by_offset[a] for a in ips if a in fl.by_offset], roles[b])
                  for b, ips in enumerate(blocks)], np.int64)
    ei, ea = _edge_arrays(edges)
    # Common evaluation unit for both CFG sources: every executed instruction, with the node
    # that contains it (-1 if none) and the role of the true (labels) block it belongs to.
    # Block granularity differs between the sources, so node-level scores are not comparable.
    true_role: dict[int, int] = {}
    for blk, offs in zip(fl.cfg_observed, _label_block_members(fl)):
        r = _role([fl.by_offset[a] for a in offs if a in fl.by_offset], blk.get("role"))
        for a in offs:
            true_role[a] = r
    executed = sorted(a for a in sites if a in fl.by_offset)
    inst_node = np.array([block_of.get(a, -1) for a in executed], np.int64)
    inst_role = np.array([true_role.get(a, _role([fl.by_offset[a]])) for a in executed], np.int64)
    return GraphSample(x, ei, ea, y, {"build": build.key, "program": build.program,
                                      "config": build.config, "seed": build.seed,
                                      "split": build.split, "func_id": fl.func_id,
                                      "cfg_source": cfg_source, "flattened": fl.flattened,
                                      "inst_node": inst_node, "inst_role": inst_role})


def build_graphs(builds: Iterable[Build], cfg_source: str, cache_dir: Path | str | None = None,
                 content_hash: str = "nohash") -> list[GraphSample]:
    """All ``(build, function)`` graphs for the given builds and CFG source."""
    out = []
    for b in builds:
        bb = build_behavior(b, cache_dir, content_hash)
        for fl in b.labels.functions:
            g = function_graph(b, bb, fl, cfg_source)
            if g is not None:
                out.append(g)
    return out


def to_pyg(sample: GraphSample):
    """Convert to a ``torch_geometric.data.Data`` object (edges made bidirectional for message
    passing; the direction is kept as an edge attribute)."""
    import torch
    from torch_geometric.data import Data

    ei = torch.from_numpy(sample.edge_index)
    ea = torch.from_numpy(sample.edge_attr)
    if ei.shape[1]:
        rev = torch.cat([ea[:, :1], 1.0 - ea[:, 1:]], dim=1)
        ei = torch.cat([ei, ei.flip(0)], dim=1)
        ea = torch.cat([torch.cat([ea, torch.zeros(len(ea), 1)], 1),
                        torch.cat([rev, torch.ones(len(rev), 1)], 1)], dim=0)
    else:
        ea = torch.zeros((0, 3))
    d = Data(x=torch.from_numpy(sample.x), edge_index=ei, edge_attr=ea,
             y=torch.from_numpy(sample.y))
    d.config = sample.meta["config"]
    d.program = sample.meta["program"]
    return d
