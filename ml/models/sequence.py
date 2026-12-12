"""Sequence models over trace steps: BiLSTM, Transformer encoder, 1D-CNN.

All three share :class:`StepEmbedding` (behavior vector -> Linear, plus an embedding of the
within-trace relative opcode id and an optional "is the target byte" flag) and the same
forward signature::

    logits = model(x, rel, mask, flag=None)

    x    [B, T, in_dim] float   behavior vectors
    rel  [B, T] long            relative opcode ids (0 = padding)
    mask [B, T] bool            True for real steps
    flag [B, T] float | None    1 at positions executing the target byte (T2)

With ``per_step=True`` the output is ``[B, T, n_classes]`` (sequence labeling, T3); otherwise
the sequence is pooled (over the flagged positions if a flag is given) to ``[B, n_classes]``.
"""
from __future__ import annotations

import torch
from torch import nn

N_REL_IDS = 258  # 256 relative ids + padding (+1 spare)


class StepEmbedding(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, dropout: float = 0.1,
                 n_rel: int = N_REL_IDS):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.rel = nn.Embedding(n_rel, d_model, padding_idx=0)
        self.flag = nn.Embedding(2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, rel, flag=None):
        h = self.proj(x) + self.rel(rel)
        if flag is not None:
            h = h + self.flag(flag.long())
        return self.drop(self.norm(h))


def pool(h: torch.Tensor, mask: torch.Tensor, flag: torch.Tensor | None, how: str = "mean"):
    """Pool ``[B, T, H]`` over the flagged positions (if any) or over the masked sequence."""
    if flag is not None:
        w = (flag > 0) & mask
        w = torch.where(w.any(dim=1, keepdim=True), w, mask)
        how = "mean"
    else:
        w = mask
    if how == "max":
        return h.masked_fill(~w.unsqueeze(-1), float("-inf")).amax(dim=1).nan_to_num(neginf=0.0)
    wf = w.unsqueeze(-1).to(h.dtype)
    return (h * wf).sum(dim=1) / wf.sum(dim=1).clamp(min=1.0)


class _Base(nn.Module):
    pool_how = "mean"

    def _head(self, h, mask, flag):
        if self.per_step:
            return self.head(h)
        return self.head(pool(h, mask, flag, self.pool_how))


class LSTMClassifier(_Base):
    """Bidirectional LSTM + linear head."""

    def __init__(self, in_dim: int, n_classes: int, d_model: int = 128, hidden: int = 128,
                 num_layers: int = 2, dropout: float = 0.1, per_step: bool = False):
        super().__init__()
        self.per_step = per_step
        self.embed = StepEmbedding(in_dim, d_model, dropout)
        self.lstm = nn.LSTM(d_model, hidden, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, rel, mask, flag=None):
        h, _ = self.lstm(self.embed(x, rel, flag))
        return self._head(self.drop(h), mask, flag)


class TransformerClassifier(_Base):
    """Transformer encoder (learned positions) + linear head."""

    def __init__(self, in_dim: int, n_classes: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 4, dim_feedforward: int = 512, dropout: float = 0.1,
                 max_len: int = 512, per_step: bool = False):
        super().__init__()
        self.per_step = per_step
        self.embed = StepEmbedding(in_dim, d_model, dropout)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, rel, mask, flag=None):
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.embed(x, rel, flag) + self.pos(pos)[None]
        # Fully padded rows would make attention NaN; let them attend to position 0.
        pad = ~mask
        pad = pad & ~(pad.all(dim=1, keepdim=True))
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        return self._head(h, mask, flag)


class CNN1DClassifier(_Base):
    """1D conv blocks (kernels 3/5/7) + global max-pool + linear head."""

    pool_how = "max"

    def __init__(self, in_dim: int, n_classes: int, d_model: int = 128, channels: int = 128,
                 kernels: tuple[int, ...] = (3, 5, 7), dropout: float = 0.1,
                 per_step: bool = False):
        super().__init__()
        self.per_step = per_step
        self.embed = StepEmbedding(in_dim, d_model, dropout)
        blocks, c_in = [], d_model
        for k in kernels:
            blocks += [nn.Conv1d(c_in, channels, k, padding=k // 2), nn.ReLU(), nn.Dropout(dropout)]
            c_in = channels
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x, rel, mask, flag=None):
        h = self.embed(x, rel, flag) * mask.unsqueeze(-1).to(x.dtype)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self._head(h, mask, flag)


class ContextAveraging(nn.Module):
    """T2 wrapper: encode each of the C contexts of a ``(build, byte)`` sample and average the
    logits over the valid contexts.

    Inputs: ``x [B, C, T, D]``, ``rel [B, C, T]``, ``flag [B, C, T]``, ``ctx_mask [B, C]``.
    """

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, x, rel, flag, ctx_mask):
        B, C, T, D = x.shape
        step_mask = (rel.reshape(B * C, T) > 0)
        logits = self.encoder(x.reshape(B * C, T, D), rel.reshape(B * C, T), step_mask,
                              flag.reshape(B * C, T))
        logits = logits.reshape(B, C, -1)
        w = ctx_mask.unsqueeze(-1).to(logits.dtype)
        return (logits * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)


def make_sequence_model(arch: str, in_dim: int, n_classes: int, hp: dict,
                        per_step: bool = False, max_len: int = 512) -> nn.Module:
    """Factory from the ``sequence`` section of ``configs/defaults.yaml``."""
    d, drop = hp["d_model"], hp["dropout"]
    if arch == "lstm":
        c = hp["lstm"]
        return LSTMClassifier(in_dim, n_classes, d, c["hidden"], c["num_layers"],
                              c.get("dropout", drop), per_step)
    if arch == "transformer":
        c = hp["transformer"]
        return TransformerClassifier(in_dim, n_classes, d, c["nhead"], c["num_layers"],
                                     c["dim_feedforward"], drop, max_len, per_step)
    if arch == "cnn":
        c = hp["cnn"]
        return CNN1DClassifier(in_dim, n_classes, d, c["channels"], tuple(c["kernels"]), drop,
                               per_step)
    raise ValueError(f"unknown sequence architecture '{arch}'")
