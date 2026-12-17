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
    global_scoring: bool = False
    pooling: str = "cls"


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


def _structures() -> list[tuple[int, int, int]]:
    out = [(0, -1, -1)]
    out += [(1, s, -1) for s in range(len(TARGET_STATES))]
    out += [(b, s, a) for b in (2, 3) for s in range(len(TARGET_STATES)) for a in (0, 1)]
    return out


STRUCTURES = _structures()


def _feature_matrix() -> Tensor:
    n_s, n_b = len(TARGET_STATES), len(BEHAVIORS)
    n_cols = n_b + (n_b - 1) * n_s + 2 * 2 + n_s * 2
    feats = torch.zeros(len(STRUCTURES), n_cols)
    for i, (b, s, a) in enumerate(STRUCTURES):
        feats[i, b] = 1.0
        if s >= 0:
            feats[i, n_b + (b - 1) * n_s + s] = 1.0
        if a >= 0:
            feats[i, n_b + (n_b - 1) * n_s + (b - 2) * 2 + a] = 1.0
            feats[i, n_b + (n_b - 1) * n_s + 4 + s * 2 + a] = 1.0
    return feats


class GlobalScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("idx_b", torch.tensor([x[0] for x in STRUCTURES]), persistent=False)
        self.register_buffer("idx_s", torch.tensor([x[1] for x in STRUCTURES]), persistent=False)
        self.register_buffer("idx_a", torch.tensor([x[2] for x in STRUCTURES]), persistent=False)
        self.register_buffer("features", _feature_matrix(), persistent=False)
        self.u = nn.Parameter(torch.zeros(self.features.size(1)))

    def local_scores(self, out: dict[str, Tensor]) -> Tensor:
        lb = F.log_softmax(out["behavior"], -1)
        ls = F.log_softmax(out["target_state"], -1)
        la = F.logsigmoid(out["target_basis"])
        score = lb[:, self.idx_b]
        score = score + torch.where(self.idx_s >= 0, ls[:, self.idx_s.clamp(min=0)], torch.zeros_like(score))
        return score + torch.where(self.idx_a >= 0, la[:, self.idx_a.clamp(min=0)], torch.zeros_like(score))

    def forward(self, out: dict[str, Tensor]) -> Tensor:
        return self.local_scores(out) + self.features @ self.u

    def compatible(self, labels: dict[str, Tensor]) -> Tensor:
        beh = labels["behavior"][:, None]
        state = labels["target_state"][:, None]
        non, ident = labels["target_basis"][:, 0:1], labels["target_basis"][:, 1:2]
        only_non = (non == 1) & (ident != 1)
        allowed = torch.where(self.idx_a[None] == 1, ~only_non, ident != 1)
        ok_b = self.idx_b[None] == beh
        ok_s = (self.idx_s[None] < 0) | (state == IGNORE) | (self.idx_s[None] == state)
        ok_a = (self.idx_a[None] < 0) | allowed
        return ok_b & ok_s & ok_a

    def loss(self, out: dict[str, Tensor], labels: dict[str, Tensor], margin: float = 0.0) -> Tensor:
        scores = self(out)
        compat = self.compatible(labels)
        has_gold = compat.any(-1)
        if not has_gold.any():
            return scores.sum() * 0.0
        neg_inf = torch.finfo(scores.dtype).min
        gold = scores.masked_fill(~compat, neg_inf).max(-1).values
        best = (scores + margin * (~compat).to(scores.dtype)).max(-1).values
        return (best - gold)[has_gold].mean()

    def decode(self, out: dict[str, Tensor]) -> Tensor:
        return self(out).argmax(-1)

    def decode_fields(self, out: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        k = self.decode(out)
        return self.idx_b[k], (self.idx_a[k] == 1)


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
        if self.cfg.pooling not in ("cls", "meanmax"):
            raise ValueError(f"unknown pooling {self.cfg.pooling!r}")
        self.pool_proj = nn.Sequential(nn.Linear(3 * d, d), nn.GELU()) if self.cfg.pooling == "meanmax" else None
        self.behavior_head = nn.Linear(d, len(BEHAVIORS))
        self.target_state_head = nn.Linear(d, len(TARGET_STATES))
        self.target_basis_head = nn.Linear(d, len(TARGET_BASES))
        self.span_heads = nn.ModuleDict({name: nn.Linear(d, 2) for name in SPANS})
        self.global_scorer = GlobalScorer() if self.cfg.global_scoring else None

    def decode(self, out: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        if self.global_scorer is not None:
            return self.global_scorer.decode_fields(out)
        behavior = out["behavior"].argmax(-1)
        identity = (torch.sigmoid(out["target_basis"][:, 1]) > 0.5) & (behavior >= 2)
        return behavior, identity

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
        if self.pool_proj is not None:
            valid = token_mask.unsqueeze(-1).to(h.dtype)
            mean = (h * valid).sum(1) / valid.sum(1).clamp(min=1.0)
            peak = h.masked_fill(~token_mask.unsqueeze(-1), -1e4).max(1).values
            cls = self.dropout(self.pool_proj(torch.cat([cls, mean, peak], dim=-1)))
        out = {
            "behavior": self.behavior_head(cls),
            "target_state": self.target_state_head(cls),
            "target_basis": self.target_basis_head(cls),
        }
        for name, head in self.span_heads.items():
            logits = head(h).masked_fill(~token_mask.unsqueeze(-1), -1e4)
            out[f"{name}_start"], out[f"{name}_end"] = logits.unbind(-1)
        return out


def _masked_ce(
    logits: Tensor, target: Tensor, weight: Tensor | None = None, label_smoothing: float = 0.0
) -> Tensor:
    valid = target != IGNORE
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], target[valid], weight=weight, label_smoothing=label_smoothing)


def masked_loss(
    out: dict[str, Tensor],
    labels: dict[str, Tensor],
    weights: dict[str, float] | None = None,
    behavior_class_weight: Tensor | None = None,
    label_smoothing: float = 0.0,
) -> dict[str, Tensor]:
    parts: dict[str, Tensor] = {}
    if "behavior" in labels:
        parts["behavior"] = _masked_ce(
            out["behavior"], labels["behavior"], behavior_class_weight, label_smoothing
        )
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
