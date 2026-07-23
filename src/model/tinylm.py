"""TinyLM-Guard model: a very small decoder-only Transformer over the CAN token
stream. Kept deliberately tiny so the int8-quantized weights fit an ESP32 flash
table and a hand-rolled C forward pass stays within the firewall's latency
budget.

Design choices that matter for the firmware port (Phase 5/6):
  * learned token + positional + slot-type embeddings (slot = pos % 9 tells the
    model whether a position is an ID slot or a payload-byte slot);
  * pre-norm blocks, GELU MLP, causal self-attention;
  * output projection tied to the token embedding (saves ~vocab*d params).
Everything is standard nn so post-training int8 quantization is straightforward.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from candata import FRAME_LEN, PAD


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 256
    context_frames: int = 16          # window length in CAN frames
    dropout: float = 0.1

    @property
    def seq_len(self) -> int:
        return self.context_frames * FRAME_LEN

    def to_dict(self) -> dict:
        return asdict(self)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads,
                                          dropout=cfg.dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model), nn.Dropout(cfg.dropout),
        )

    def forward(self, x, attn_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD)
        self.pos = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.slot = nn.Embedding(FRAME_LEN, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight          # weight tying
        # slot type for each position within a frame-aligned window
        self.register_buffer(
            "slot_ids", torch.arange(cfg.seq_len) % FRAME_LEN, persistent=False)
        self.register_buffer(
            "causal", torch.triu(torch.ones(cfg.seq_len, cfg.seq_len,
                                            dtype=torch.bool), diagonal=1),
            persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        # x: [B, T] long tokens (T == seq_len, frame-aligned)
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.tok(x) + self.pos(pos)[None] + self.slot(self.slot_ids[:T])[None]
        h = self.drop(h)
        mask = self.causal[:T, :T]
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(self.ln_f(h))               # [B, T, vocab]

    def num_params(self) -> int:
        # tied head shares tok.weight; count it once
        seen, total = set(), 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total
