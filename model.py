"""HERON progression classifier operating on frozen image and text embeddings."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

CLASSES = ("Stable", "Improved", "Worse", "New", "Resolved")
TEXT_WIDTH = 512
MATCH_WIDTH = 256
VISUAL_WIDTH = 256


def prior_key(row: dict) -> int | None:
    """Identify the historical report to retrieve for a comparison."""
    study = row.get("prior_study_id")
    if study in (None, "", 0):
        return None
    return int(study)


class FindingQuery(nn.Module):
    """Project the frozen finding-name embedding into the attention space."""

    def __init__(self, d_text: int = TEXT_WIDTH, d_out: int = VISUAL_WIDTH,
                 hidden: int | None = None) -> None:
        super().__init__()
        hidden = d_out if hidden is None else hidden
        self.d_out = d_out
        self.phi_f = nn.Sequential(
            nn.Linear(d_text, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_out),
            nn.LayerNorm(d_out),
        )

    def forward(self, e_f: torch.Tensor) -> torch.Tensor:
        return self.phi_f(e_f)


class ResidualFiLM(nn.Module):
    """Modulate both image grids with shared finding-specific scale and shift."""

    def __init__(self, d_model: int = VISUAL_WIDTH, d_qf: int = VISUAL_WIDTH,
                 hidden: int | None = None) -> None:
        super().__init__()
        hidden = d_model if hidden is None else hidden
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.hidden = nn.Sequential(nn.Linear(d_qf, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 2 * d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def modulation(self, q_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta = self.out(self.hidden(q_f)).chunk(2, dim=-1)
        return gamma, beta

    def forward(
        self, current: torch.Tensor, prior: torch.Tensor, q_f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta = self.modulation(q_f)
        gamma = gamma.unsqueeze(1)  # (B, 1, d) broadcasts over the N tokens
        beta = beta.unsqueeze(1)
        current_hat = current + gamma * self.norm(current) + beta
        prior_hat = prior + gamma * self.norm(prior) + beta
        return current_hat, prior_hat


class FindingAddressedReport(nn.Module):
    """Pool historical sentence embeddings using the target finding as the query."""

    def __init__(
        self,
        d_text: int = TEXT_WIDTH,
        d_m: int = MATCH_WIDTH,
        d_attn: int = 256,
    ) -> None:
        super().__init__()
        self.d_m = int(d_m)
        self.query = nn.Linear(d_text, d_attn)
        self.key = nn.Linear(d_text, d_attn)
        self.value = nn.Linear(d_text, d_attn)
        self.out = nn.Linear(d_attn, self.d_m)
        self.absent_report = nn.Parameter(torch.zeros(self.d_m))
        self.scale = float(d_attn) ** -0.5
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        sentences: torch.Tensor,
        mask: torch.Tensor,
        e_f: torch.Tensor,
    ) -> torch.Tensor:
        if sentences.ndim != 3 or sentences.shape[:2] != mask.shape:
            raise ValueError(
                f"sentences {tuple(sentences.shape)} and mask "
                f"{tuple(mask.shape)} disagree"
            )
        if e_f.shape[0] != sentences.shape[0]:
            raise ValueError(
                f"e_f has batch {e_f.shape[0]}, sentences have "
                f"{sentences.shape[0]}"
            )
        dtype = self.out.weight.dtype
        sentences = sentences.to(dtype)
        query = self.query(e_f.to(dtype))[:, None, :]
        logits = (query * self.key(sentences)).sum(-1) * self.scale
        logits = logits.masked_fill(~mask, float("-inf"))
        present = mask.any(dim=1, keepdim=True)
        weights = torch.softmax(logits.masked_fill(~present, 0.0), dim=1)
        weights = weights * present
        pooled = (weights[..., None] * self.value(sentences)).sum(dim=1)
        return torch.where(present, self.out(pooled), self.absent_report.to(dtype))


class ProgressionOutput(NamedTuple):
    logits: torch.Tensor
    endpoint_p: torch.Tensor
    endpoint_c: torch.Tensor


class PairFusion(nn.Module):
    """Finding-conditioned comparison followed by uniform posterior coupling."""

    def __init__(self) -> None:
        super().__init__()
        width, d_h, heads = 456, 256, 8
        d_affinity = 64
        self.absent_prior = nn.Parameter(torch.empty(VISUAL_WIDTH).normal_(std=0.02))
        self.absent_prior_cls = nn.Parameter(torch.empty(VISUAL_WIDTH).normal_(std=0.02))
        self.endpoint = nn.Linear(d_h, 1)
        self.to_width = nn.Linear(VISUAL_WIDTH, width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.reduce = nn.Sequential(nn.Linear(2 * width, d_h), nn.GELU(), nn.LayerNorm(d_h))
        self.classifier = nn.Sequential(
            nn.Linear(2 * d_h, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, len(CLASSES))
        )
        self.finding = FindingQuery(d_text=TEXT_WIDTH, d_out=width)
        self.film = ResidualFiLM(d_model=width, d_qf=width)
        self.nbr_query = nn.Linear(TEXT_WIDTH, d_affinity)
        # The experimental model retains this key projection for budget matching
        # with learned affinity. Uniform weighting does not read it.
        self.nbr_key = nn.Linear(TEXT_WIDTH, d_affinity)
        self.offset_head = nn.Sequential(
            nn.Linear(2 * len(CLASSES) + d_affinity, d_affinity),
            nn.GELU(),
            nn.Linear(d_affinity, len(CLASSES)),
        )
        self.gamma = nn.Parameter(torch.zeros(1))
        self.context_project = nn.Linear(MATCH_WIDTH, 2 * d_h)
        nn.init.zeros_(self.context_project.bias)

    def attend(self, query, key):
        attended, _ = self.attention(query, key, key, need_weights=False)
        return self.norm(query + attended)

    def side(self, attended, global_features):
        return self.reduce(torch.cat([attended.mean(dim=1), self.to_width(global_features)], dim=-1))

    def decide(self, logits, e_f, pair):
        """Apply a leave-one-out correction within each study pair."""
        same = pair[:, None] == pair[None, :]
        mask = same & ~torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        weights = mask.to(logits.dtype)
        # A singleton gets an all-zero weight row and keeps its base logits.
        alpha = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        alive = mask.any(dim=-1, keepdim=True).to(logits.dtype)
        p = torch.softmax(logits, dim=-1)
        ctx = alive * (alpha @ p)
        delta = self.offset_head(torch.cat([p, ctx, self.nbr_query(e_f)], dim=-1))
        return logits + self.gamma * (alive * delta)

    def forward(self, current, prior, e_f, context, prior_available, pair):
        current_cls, prior_cls = current.mean(dim=1), prior.mean(dim=1)
        mask = prior_available.to(prior.dtype).view(-1, 1, 1)
        prior = prior * mask + self.absent_prior.view(1, 1, -1) * (1.0 - mask)
        cls_mask = prior_available.to(prior_cls.dtype).view(-1, 1)
        prior_cls = prior_cls * cls_mask + self.absent_prior_cls.view(1, -1) * (1.0 - cls_mask)

        q_f = self.finding(e_f)
        c, p = self.film(self.to_width(current), self.to_width(prior), q_f)
        v_c = self.side(self.attend(c, p), current_cls)
        v_p = self.side(self.attend(p, c), prior_cls)
        context = context.to(dtype=self.context_project.weight.dtype)
        h = torch.cat([v_c, v_p], dim=-1) + self.context_project(context)
        logits = self.decide(self.classifier(h), e_f, pair)
        return ProgressionOutput(logits, self.endpoint(v_p).squeeze(-1), self.endpoint(v_c).squeeze(-1))


class HERON(nn.Module):
    """Predict five progression logits and the two auxiliary endpoint logits."""

    def __init__(self) -> None:
        super().__init__()
        self.core = PairFusion()
        self.report_pooler = FindingAddressedReport()

    def forward(
        self, current, prior, finding_embedding, prior_sentences, sentence_mask,
        prior_image_available, prior_report_available, pair,
    ) -> ProgressionOutput:
        mask = sentence_mask & prior_report_available[:, None]
        context = self.report_pooler(prior_sentences, mask, finding_embedding)
        return self.core(current, prior, finding_embedding, context, prior_image_available, pair)
