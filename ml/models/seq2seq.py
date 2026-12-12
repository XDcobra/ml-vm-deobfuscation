"""Seq2seq models for T1 (trace window -> IR tokens).

  * :class:`Seq2SeqTransformer` -- encoder-decoder Transformer (3+3 layers, d_model 256);
  * :class:`Seq2SeqLSTM`        -- BiLSTM encoder + LSTM decoder with Bahdanau attention.

Shared interface::

    logits = model(x, rel, src_mask, tgt_in)          # teacher forcing, [B, L, vocab]
    ids    = model.greedy_decode(x, rel, src_mask, bos_id, eos_id, max_len)

Not implemented yet (docs/05): copy / pointer head and beam search (greedy decoding only).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .sequence import StepEmbedding


class _Decoding:
    @torch.no_grad()
    def greedy_decode(self, x, rel, src_mask, bos_id: int, eos_id: int, max_len: int):
        """Greedy decoding; returns ``[B, <=max_len]`` token ids (without ``<bos>``)."""
        self.eval()
        memory = self.encode(x, rel, src_mask)
        B = x.shape[0]
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=x.device)
        done = torch.zeros(B, dtype=torch.bool, device=x.device)
        for _ in range(max_len):
            logits = self.decode(memory, src_mask, ys)[:, -1]
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == eos_id
            if bool(done.all()):
                break
        return ys[:, 1:]

    def forward(self, x, rel, src_mask, tgt_in):
        return self.decode(self.encode(x, rel, src_mask), src_mask, tgt_in)


class Seq2SeqTransformer(_Decoding, nn.Module):
    def __init__(self, in_dim: int, tgt_vocab: int, d_model: int = 256, nhead: int = 4,
                 num_encoder_layers: int = 3, num_decoder_layers: int = 3,
                 dim_feedforward: int = 1024, dropout: float = 0.1, max_src: int = 512,
                 max_tgt: int = 512, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = StepEmbedding(in_dim, d_model, dropout)
        self.src_pos = nn.Embedding(max_src, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_id)
        self.tgt_pos = nn.Embedding(max_tgt, d_model)
        self.drop = nn.Dropout(dropout)
        self.tf = nn.Transformer(d_model, nhead, num_encoder_layers, num_decoder_layers,
                                 dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, tgt_vocab)

    def encode(self, x, rel, src_mask):
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.embed(x, rel) + self.src_pos(pos)[None]
        return self.tf.encoder(h, src_key_padding_mask=~src_mask)

    def decode(self, memory, src_mask, tgt_in):
        L = tgt_in.shape[1]
        pos = torch.arange(L, device=tgt_in.device)
        t = self.drop(self.tgt_emb(tgt_in) + self.tgt_pos(pos)[None])
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        h = self.tf.decoder(t, memory, tgt_mask=causal, tgt_key_padding_mask=tgt_in == self.pad_id,
                            memory_key_padding_mask=~src_mask)
        return self.out(h)


class Seq2SeqLSTM(_Decoding, nn.Module):
    def __init__(self, in_dim: int, tgt_vocab: int, embedding: int = 128,
                 encoder_hidden: int = 256, decoder_hidden: int = 512, num_layers: int = 2,
                 dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = StepEmbedding(in_dim, embedding, dropout)
        self.encoder = nn.LSTM(embedding, encoder_hidden, num_layers, batch_first=True,
                               bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        enc_out = 2 * encoder_hidden
        self.tgt_emb = nn.Embedding(tgt_vocab, embedding, padding_idx=pad_id)
        self.decoder = nn.LSTM(embedding + enc_out, decoder_hidden, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        # Bahdanau (additive) attention
        self.att_q = nn.Linear(decoder_hidden, decoder_hidden, bias=False)
        self.att_k = nn.Linear(enc_out, decoder_hidden)
        self.att_v = nn.Linear(decoder_hidden, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(decoder_hidden + enc_out, tgt_vocab)
        self.num_layers, self.decoder_hidden = num_layers, decoder_hidden

    def encode(self, x, rel, src_mask):
        h, _ = self.encoder(self.embed(x, rel))
        return h

    def decode(self, memory, src_mask, tgt_in):
        B, L = tgt_in.shape
        emb = self.drop(self.tgt_emb(tgt_in))
        keys = self.att_k(memory)
        h = memory.new_zeros(self.num_layers, B, self.decoder_hidden)
        c = memory.new_zeros(self.num_layers, B, self.decoder_hidden)
        outs = []
        for t in range(L):
            score = self.att_v(torch.tanh(keys + self.att_q(h[-1])[:, None])).squeeze(-1)
            score = score.masked_fill(~src_mask, float("-inf"))
            ctx = (F.softmax(score, dim=-1)[..., None] * memory).sum(dim=1)
            o, (h, c) = self.decoder(torch.cat([emb[:, t], ctx], dim=-1)[:, None], (h, c))
            outs.append(self.out(self.drop(torch.cat([o[:, 0], ctx], dim=-1))))
        return torch.stack(outs, dim=1)


def make_seq2seq(arch: str, in_dim: int, tgt_vocab: int, hp: dict, pad_id: int) -> nn.Module:
    """Factory from the ``seq2seq`` section of ``configs/defaults.yaml``."""
    if arch == "transformer":
        return Seq2SeqTransformer(in_dim, tgt_vocab, pad_id=pad_id, **hp["transformer"])
    if arch == "lstm":
        return Seq2SeqLSTM(in_dim, tgt_vocab, pad_id=pad_id, **hp["lstm"])
    raise ValueError(f"unknown seq2seq architecture '{arch}'")
