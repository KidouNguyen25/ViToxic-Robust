from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

IGNORE = -100
BEHAVIORS = ("NORMAL", "PROFANITY", "ATTACK", "HARM")
TARGET_STATES = ("EXPLICIT", "IMPLICIT", "NO_TARGET")
TARGET_BASES = ("NON_IDENTITY", "IDENTITY_BASED")
SPANS = ("trigger", "context", "target", "basis")


@dataclass(frozen=True)
class DualSenseConfig:
    char_vocab_size: int = 512
    subword_vocab_size: int = 16000
    d_model: int = 256
    char_kernel_sizes: tuple[int, ...] = (3, 5)
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1
    max_tokens: int = 256
    pad_id: int = 0
    encoder_layer: int = -1


class CharEncoder(nn.Module):

    def __init__(self, cfg: DualSenseConfig):
        super().__init__()
        self.embed = nn.Embedding(cfg.char_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.convs = nn.ModuleList(
            nn.Conv1d(cfg.d_model, cfg.d_model, k, padding=k // 2) for k in cfg.char_kernel_sizes
        )
        self.proj = nn.Linear(cfg.d_model * len(cfg.char_kernel_sizes), cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, char_ids: Tensor) -> Tensor:
        x = self.embed(char_ids).transpose(1, 2)
        h = torch.cat([F.gelu(conv(x)) for conv in self.convs], dim=1).transpose(1, 2)
        return self.norm(self.proj(h))


class SubwordEncoder(nn.Module):
    def __init__(self, cfg: DualSenseConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.subword_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos = nn.Embedding(cfg.max_tokens, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.ffn_dim, cfg.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, token_ids: Tensor, token_mask: Tensor) -> Tensor:
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        x = self.embed(token_ids) + self.pos(positions)
        return self.norm(self.encoder(x, src_key_padding_mask=~token_mask))


class PretrainedSubwordEncoder(nn.Module):

    def __init__(self, model: nn.Module, d_model: int, layer: int = -1):
        super().__init__()
        self.model = model
        self.layer = layer
        self.proj = nn.Linear(model.config.hidden_size, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_ids: Tensor, token_mask: Tensor) -> Tensor:
        out = self.model(input_ids=token_ids, attention_mask=token_mask.long(), output_hidden_states=True)
        return self.norm(self.proj(out.hidden_states[self.layer]))


def load_pretrained_encoder(name: str, revision: str | None = None) -> nn.Module:
    from transformers import AutoModel

    return AutoModel.from_pretrained(name, revision=revision, add_pooling_layer=False)


class DualSenseFS(nn.Module):
    def __init__(self, cfg: DualSenseConfig | None = None, encoder: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg or DualSenseConfig()
        d = self.cfg.d_model
        self.char_encoder = CharEncoder(self.cfg)
        self.subword_encoder = (
            PretrainedSubwordEncoder(encoder, d, self.cfg.encoder_layer) if encoder is not None else SubwordEncoder(self.cfg)
        )
        self.fusion = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d))
        self.dropout = nn.Dropout(self.cfg.dropout)
        self.behavior_head = nn.Linear(d, len(BEHAVIORS))
        self.target_state_head = nn.Linear(d, len(TARGET_STATES))
        self.target_basis_head = nn.Linear(d, len(TARGET_BASES))
        self.span_heads = nn.ModuleDict({name: nn.Linear(d, 2) for name in SPANS})

    @staticmethod
    def _pool_chars(char_states: Tensor, token_char_span: Tensor) -> Tensor:
        positions = torch.arange(char_states.size(1), device=char_states.device)
        start, end = token_char_span[..., 0:1], token_char_span[..., 1:2]
        member = ((positions >= start) & (positions < end)).to(char_states.dtype)
        count = member.sum(-1, keepdim=True).clamp(min=1.0)
        return member @ char_states / count

    def forward(
        self,
        char_ids: Tensor,
        token_ids: Tensor,
        token_char_span: Tensor,
        token_mask: Tensor,
    ) -> dict[str, Tensor]:
        sub = self.subword_encoder(token_ids, token_mask)
        chars = self._pool_chars(self.char_encoder(char_ids), token_char_span)
        h = self.dropout(self.fusion(torch.cat([sub, chars], dim=-1)))
        cls = h[:, 0]
        out = {
            "behavior": self.behavior_head(cls),
            "target_state": self.target_state_head(cls),
            "target_basis": self.target_basis_head(cls),
        }
        for name, head in self.span_heads.items():
            logits = head(h).masked_fill(~token_mask.unsqueeze(-1), -1e4)
            out[f"{name}_start"], out[f"{name}_end"] = logits.unbind(-1)
        return out


def _masked_ce(logits: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
    valid = target != IGNORE
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], target[valid], weight=weight)


def masked_loss(
    out: dict[str, Tensor],
    labels: dict[str, Tensor],
    weights: dict[str, float] | None = None,
    behavior_class_weight: Tensor | None = None,
) -> dict[str, Tensor]:
    parts: dict[str, Tensor] = {}
    if "behavior" in labels:
        parts["behavior"] = _masked_ce(out["behavior"], labels["behavior"], behavior_class_weight)
    if "target_state" in labels:
        parts["target_state"] = _masked_ce(out["target_state"], labels["target_state"])
    if "target_basis" in labels:
        y = labels["target_basis"]
        valid = y >= 0
        parts["target_basis"] = (
            F.binary_cross_entropy_with_logits(out["target_basis"][valid], y[valid])
            if valid.any()
            else out["target_basis"].sum() * 0.0
        )
    for name in SPANS:
        if name in labels:
            y = labels[name]
            parts[name] = 0.5 * (
                _masked_ce(out[f"{name}_start"], y[:, 0]) + _masked_ce(out[f"{name}_end"], y[:, 1])
            )
    weights = weights or {}
    parts["total"] = sum(weights.get(k, 1.0) * v for k, v in parts.items())
    return parts
