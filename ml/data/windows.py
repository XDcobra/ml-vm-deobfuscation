"""Window / context construction for the sequence and seq2seq models (docs/05).

  * T2: per ``(build, byte)`` up to ``n_contexts`` occurrences, each with its +-``context`` steps;
  * T3: sliding windows over a trace with per-step labels and site ids;
  * T1: sliding source windows with the de-obfuscated IR token sequence as target.

Model inputs are behavior vectors and within-trace relative opcode ids only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from . import behavior as bh
from .behavior import BuildBehavior, build_behavior
from .features import OP_INDEX
from .loader import Build, is_noise
from .tokenizer import MAX_REL_IDS, IRTokenizer, ir_instr_tokens

REL_PAD = 0  # relative ids are shifted by +1 so that 0 is padding


def _rel(rel_id: np.ndarray) -> np.ndarray:
    return np.minimum(rel_id, MAX_REL_IDS - 1).astype(np.int64) + 1


# ------------------------------------------------------------------------------- T2

@dataclass
class T2Contexts:
    x: np.ndarray        # [N, C, T, DIM] float32
    rel: np.ndarray      # [N, C, T] int64 (0 = pad)
    flag: np.ndarray     # [N, C, T] float32, 1 where the step executes the target byte
    ctx_mask: np.ndarray  # [N, C] bool, valid contexts
    y: np.ndarray        # [N] int64 semantic-op index
    meta: dict[str, np.ndarray]


def t2_contexts(builds: Iterable[Build], n_contexts: int = 32, context: int = 8, seed: int = 0,
                cache_dir: Path | str | None = None, content_hash: str = "nohash") -> T2Contexts:
    T = 2 * context + 1
    xs, rels, flags, masks, ys = [], [], [], [], []
    meta: dict[str, list] = {k: [] for k in ("build", "program", "config", "byte", "exec_share")}
    for b in builds:
        bb = build_behavior(b, cache_dir, content_hash)
        rng = np.random.default_rng([seed, b.seed, sum(b.key.encode())])
        occ: dict[int, list[tuple[int, int]]] = {}
        for r_i, r in enumerate(bb.runs):
            for i, op in enumerate(r.phys_op.tolist()):
                occ.setdefault(op, []).append((r_i, i))
        total = max(1, bb.n_steps)
        for byte in sorted(occ):
            sem = b.labels.semantic_of_byte(byte)
            if sem not in OP_INDEX:
                continue
            places = occ[byte]
            pick = (rng.choice(len(places), n_contexts, replace=False)
                    if len(places) > n_contexts else np.arange(len(places)))
            x = np.zeros((n_contexts, T, bh.DIM), np.float32)
            rel = np.zeros((n_contexts, T), np.int64)
            flag = np.zeros((n_contexts, T), np.float32)
            mask = np.zeros(n_contexts, bool)
            for c, p in enumerate(sorted(pick.tolist())):
                r_i, i = places[p]
                r = bb.runs[r_i]
                lo, hi = max(0, i - context), min(len(r), i + context + 1)
                a = lo - (i - context)
                x[c, a:a + hi - lo] = r.X[lo:hi]
                rel[c, a:a + hi - lo] = _rel(r.rel_id[lo:hi])
                flag[c, a:a + hi - lo] = r.phys_op[lo:hi] == byte
                mask[c] = True
            xs.append(x); rels.append(rel); flags.append(flag); masks.append(mask)
            ys.append(OP_INDEX[sem])
            for k, v in (("build", b.key), ("program", b.program), ("config", b.config),
                         ("byte", byte), ("exec_share", len(places) / total)):
                meta[k].append(v)
    if not xs:
        z = np.zeros
        return T2Contexts(z((0, n_contexts, T, bh.DIM), np.float32), z((0, n_contexts, T), np.int64),
                          z((0, n_contexts, T), np.float32), z((0, n_contexts), bool),
                          z(0, np.int64), {k: np.array(v) for k, v in meta.items()})
    return T2Contexts(np.stack(xs), np.stack(rels), np.stack(flags), np.stack(masks),
                      np.array(ys, np.int64), {k: np.array(v) for k, v in meta.items()})


# ------------------------------------------------------------------------------- T3

@dataclass
class T3Windows:
    x: np.ndarray        # [N, T, DIM]
    rel: np.ndarray      # [N, T]
    mask: np.ndarray     # [N, T] bool
    y_dummy: np.ndarray  # [N, T] float32
    y_noise: np.ndarray  # [N, T] float32
    site: np.ndarray     # [N, T] int64 global site index (-1 = pad / unlabeled)
    site_meta: dict[str, np.ndarray]   # per site: build, program, config, is_dummy, is_noise, origin, dummy_kind


def t3_windows(builds: Iterable[Build], window: int = 128, stride: int = 64,
               cache_dir: Path | str | None = None, content_hash: str = "nohash") -> T3Windows:
    xs, rels, masks, yd, yn, sites = [], [], [], [], [], []
    sm: dict[str, list] = {k: [] for k in ("build", "program", "config", "is_dummy", "is_noise",
                                           "origin", "dummy_kind")}
    for b in builds:
        bb = build_behavior(b, cache_dir, content_hash)
        site_id: dict[tuple[int, int], int] = {}
        for r in bb.runs:
            n = len(r)
            d = np.zeros(n, np.float32)
            z = np.zeros(n, np.float32)
            s = np.full(n, -1, np.int64)
            for i, key in enumerate(zip(r.fid.tolist(), r.ip.tolist())):
                if key not in site_id:
                    ins = b.labels.site(*key)
                    if ins is None:
                        site_id[key] = -1
                    else:
                        site_id[key] = len(sm["build"])
                        sm["build"].append(b.key); sm["program"].append(b.program)
                        sm["config"].append(b.config)
                        sm["is_dummy"].append(int(bool(ins.get("is_dummy", False))))
                        sm["is_noise"].append(int(is_noise(ins)))
                        sm["origin"].append(str(ins.get("origin", "?")))
                        sm["dummy_kind"].append(str(ins.get("dummy_kind") or "-"))
                g = site_id[key]
                s[i] = g
                if g >= 0:
                    d[i], z[i] = sm["is_dummy"][g], sm["is_noise"][g]
            rel = _rel(r.rel_id)
            for lo in range(0, max(1, n - window + stride), stride):
                hi = min(n, lo + window)
                k = hi - lo
                if k <= 0:
                    break
                x = np.zeros((window, bh.DIM), np.float32); x[:k] = r.X[lo:hi]
                rr = np.zeros(window, np.int64); rr[:k] = rel[lo:hi]
                m = np.zeros(window, bool); m[:k] = True
                a = np.zeros(window, np.float32); a[:k] = d[lo:hi]
                c = np.zeros(window, np.float32); c[:k] = z[lo:hi]
                ss = np.full(window, -1, np.int64); ss[:k] = s[lo:hi]
                xs.append(x); rels.append(rr); masks.append(m); yd.append(a); yn.append(c)
                sites.append(ss)
    def st(v, shape, dt):
        return np.stack(v) if v else np.zeros(shape, dt)
    return T3Windows(st(xs, (0, window, bh.DIM), np.float32), st(rels, (0, window), np.int64),
                     st(masks, (0, window), bool), st(yd, (0, window), np.float32),
                     st(yn, (0, window), np.float32), st(sites, (0, window), np.int64),
                     {k: np.array(v) for k, v in sm.items()})


# ------------------------------------------------------------------------------- T1

@dataclass
class T1Windows:
    x: np.ndarray        # [N, T, DIM]
    rel: np.ndarray      # [N, T]
    mask: np.ndarray     # [N, T] bool
    targets: list[list[str]]     # reference IR tokens per window
    n_signal: np.ndarray  # [N] number of non-noise steps in the window (length bucket)
    meta: dict[str, np.ndarray]  # build, program, config, run, start
    steps: list[tuple[int, int]] | None = None


def t1_target(build: Build, fids: Iterable[int], ips: Iterable[int]) -> tuple[list[str], int]:
    """De-obfuscated IR for a run of steps: drop noise, collapse decode spans, emit ``ir_true``."""
    out: list[str] = []
    n_signal = 0
    prev = None
    labels = build.labels
    for f, ip in zip(fids, ips):
        fl = labels.by_fid.get(int(f))
        ins = fl.by_offset.get(int(ip)) if fl else None
        if ins is None or ins.get("origin_uid") is None:
            prev = None
            continue
        n_signal += 1
        key = (int(f), ins["origin_uid"])
        if key == prev:
            continue  # same original instruction: constant-decode or substitution span (ADR-037)
        prev = key
        entry = fl.ir_by_uid.get(ins["origin_uid"])
        if entry is not None:
            out.extend(ir_instr_tokens(entry, fl.jump_forward.get(ins["origin_uid"])))
    return out, n_signal


def t1_windows(builds: Iterable[Build], window: int = 64, stride: int = 32,
               max_windows_per_run: int | None = None, cache_dir: Path | str | None = None,
               content_hash: str = "nohash") -> T1Windows:
    xs, rels, masks, targets, nsig = [], [], [], [], []
    meta: dict[str, list] = {k: [] for k in ("build", "program", "config", "run", "start")}
    for b in builds:
        if not any(f.ir_true for f in b.labels.functions):
            raise ValueError(f"{b.key}: labels have no ir_true; T1 targets cannot be built")
        bb = build_behavior(b, cache_dir, content_hash)
        for r_i, r in enumerate(bb.runs):
            n = len(r)
            rel = _rel(r.rel_id)
            starts = list(range(0, max(1, n - window + stride), stride))
            if max_windows_per_run is not None and len(starts) > max_windows_per_run:
                # evenly spaced over the whole run, not the first k (which would cover only
                # the program's prologue)
                pick = np.unique(np.linspace(0, len(starts) - 1, max_windows_per_run).round())
                starts = [starts[int(i)] for i in pick]
            for lo in starts:
                hi = min(n, lo + window)
                k = hi - lo
                if k <= 0:
                    break
                x = np.zeros((window, bh.DIM), np.float32); x[:k] = r.X[lo:hi]
                rr = np.zeros(window, np.int64); rr[:k] = rel[lo:hi]
                m = np.zeros(window, bool); m[:k] = True
                tgt, ns = t1_target(b, r.fid[lo:hi], r.ip[lo:hi])
                xs.append(x); rels.append(rr); masks.append(m); targets.append(tgt); nsig.append(ns)
                for key, v in (("build", b.key), ("program", b.program), ("config", b.config),
                               ("run", r_i), ("start", lo)):
                    meta[key].append(v)
    def st(v, shape, dt):
        return np.stack(v) if v else np.zeros(shape, dt)
    return T1Windows(st(xs, (0, window, bh.DIM), np.float32), st(rels, (0, window), np.int64),
                     st(masks, (0, window), bool), targets, np.array(nsig, np.int64),
                     {k: np.array(v) for k, v in meta.items()})


def encode_targets(targets: list[list[str]], tok: IRTokenizer, max_len: int) -> np.ndarray:
    """``[N, max_len + 2]`` id matrix with ``<bos> ... <eos>`` and padding (truncating)."""
    out = np.full((len(targets), max_len + 2), tok.pad_id, np.int64)
    for i, t in enumerate(targets):
        ids = tok.encode(t[:max_len], add_bos_eos=True)
        out[i, :len(ids)] = ids
    return out
