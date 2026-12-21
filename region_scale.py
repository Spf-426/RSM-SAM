from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Back-projection of regional scores
# ----------------------------------------------------------------------

@torch.no_grad()
def scores_to_spatial_map(
    assignment: torch.Tensor,
    scores: torch.Tensor
) -> torch.Tensor:
    """
    将区域级分数反投影为空间响应图。

    Parameters
    ----------
    assignment:
        区域分配图 A_i，形状 [B, K, H, W]

    scores:
        区域显著性分数 s_i，形状 [B, K] 或 [B, K, 1]

    Returns
    -------
    spatial_map:
        空间响应图，形状 [B, 1, H, W]
    """
    if assignment.ndim != 4:
        raise ValueError(
            f"assignment 应为 [B, K, H, W]，当前形状为 {assignment.shape}"
        )

    if scores.ndim == 3 and scores.shape[-1] == 1:
        scores = scores.squeeze(-1)

    if scores.ndim != 2:
        raise ValueError(
            f"scores 应为 [B, K] 或 [B, K, 1]，当前形状为 {scores.shape}"
        )

    if assignment.shape[0] != scores.shape[0]:
        raise ValueError(
            f"assignment 与 scores 的 batch size 不一致："
            f"{assignment.shape[0]} vs {scores.shape[0]}"
        )

    if assignment.shape[1] != scores.shape[1]:
        raise ValueError(
            f"assignment 与 scores 的 token 数 K 不一致："
            f"{assignment.shape[1]} vs {scores.shape[1]}"
        )

    scores = scores[:, :, None, None]

    # M_i(x, y) = sum_k A_i(k, x, y) * s_i(k)
    spatial_map = torch.sum(
        assignment * scores,
        dim=1,
        keepdim=True
    )

    return spatial_map


# Regional priors and cross-scale interaction
# ----------------------------------------------------------------------

IGNORE = -100
# region class id: 0=bg, 1=fg, 2=hard_negative/confusing, 3=boundary


class RegionTokenizer(nn.Module):
    def __init__(self, channels: int = 256, num_tokens: int = 64):
        super().__init__()
        self.num_tokens = num_tokens
        self.assign = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, num_tokens, 1),
        )

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return region tokens and soft assignment maps.

        feat: BxCxHxW
        A: BxKxHxW, soft assignment across K per pixel.
        tokens: BxKxC
        """
        b, c, h, w = feat.shape
        logits = self.assign(feat)
        A = torch.softmax(logits, dim=1)
        denom = A.flatten(2).sum(-1).clamp_min(1e-6)  # BxK
        tokens = torch.einsum('bkhw,bchw->bkc', A, feat) / denom.unsqueeze(-1)
        return tokens, A


class PrototypeMemory(nn.Module):
    """EMA prototype memory for fg/bg/hard-negative/boundary region tokens."""
    def __init__(self, channels: int = 256, num_classes: int = 4, momentum: float = 0.99, temperature: float = 0.07):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.temperature = temperature
        self.register_buffer('prototypes', F.normalize(torch.randn(num_classes, channels), dim=-1))
        self.register_buffer('initialized', torch.zeros(num_classes))

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        t = F.normalize(tokens, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        return torch.einsum('bkc,nc->bkn', t, p) / self.temperature

    def saliency_score(self, tokens: torch.Tensor, alpha_bg: float = 0.5, beta_hard: float = 0.8, gamma_bd: float = 0.2) -> torch.Tensor:
        raw = self.logits(tokens) * self.temperature  # cosine similarity, BxKx4
        s = raw[..., 1] - alpha_bg * raw[..., 0] - beta_hard * raw[..., 2] - gamma_bd * raw[..., 3]
        return s


class CrossScaleRelativeCompetition(nn.Module):
    """Inter-region competition across all scales.

    It explicitly uses R - context and R * context to model relative saliency.
    """
    def __init__(self, channels: int = 256, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.delta = nn.Sequential(
            nn.Linear(channels * 4 + 1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )
        self.refine = nn.Sequential(
            nn.Linear(channels * 4 + 1, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, tokens_list: List[torch.Tensor], proto_scores_list: List[torch.Tensor]):
        lengths = [t.shape[1] for t in tokens_list]
        tokens = torch.cat(tokens_list, dim=1)  # BxKallxC
        proto_scores = torch.cat(proto_scores_list, dim=1).unsqueeze(-1)  # BxKallx1
        q = self.norm(tokens)
        context, _ = self.attn(q, q, q, need_weights=False)
        rel = torch.cat([tokens, context, tokens - context, tokens * context, proto_scores], dim=-1)
        delta = self.delta(rel).squeeze(-1)
        refined = tokens + self.gamma * self.refine(rel)
        score = proto_scores.squeeze(-1) + delta
        refined_list = list(torch.split(refined, lengths, dim=1))
        score_list = list(torch.split(score, lengths, dim=1))
        return refined_list, score_list


class HRSCModule(nn.Module):
    """Hierarchical Relative Saliency Competition.

    Inputs are projected encoder features [F1,F2,F3,F4] high->low resolution.
    It uses F2/F3/F4 to generate hierarchical region tokens.
    """
    def __init__(
        self,
        channels: int = 256,
        k2: int = 128,
        k3: int = 64,
        k4: int = 32,
        proto_momentum: float = 0.99,
        hard_start_epoch: int = 10,
        margin: float = 0.3,
    ):
        super().__init__()
        self.tokenizers = nn.ModuleList([
            RegionTokenizer(channels, k2),
            RegionTokenizer(channels, k3),
            RegionTokenizer(channels, k4),
        ])
        self.proto = PrototypeMemory(channels, num_classes=4, momentum=proto_momentum)
        self.comp = CrossScaleRelativeCompetition(channels)
        self.cls_heads = nn.ModuleList([nn.Linear(channels, 4) for _ in range(3)])
        self.hard_start_epoch = hard_start_epoch
        self.margin = margin

    @staticmethod
    def _prior_from_assignment(A: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        prior = torch.einsum('bk,bkhw->bhw', score, A).unsqueeze(1)
        return prior

    def forward(self, feats: List[torch.Tensor]) -> Dict:
        # use F2/F3/F4; if only fewer scales are available, caller ensures four scales.
        used_feats = [feats[1], feats[2], feats[3]]
        tokens_list, A_list = [], []
        for tok, feat in zip(self.tokenizers, used_feats):
            r, a = tok(feat)
            tokens_list.append(r)
            A_list.append(a)

        proto_scores_list = [self.proto.saliency_score(t) for t in tokens_list]

        refined_tokens_list, comp_scores_list = self.comp(tokens_list, proto_scores_list)

        priors = [self._prior_from_assignment(A, s) for A, s in zip(A_list, comp_scores_list)]
        # Visualization maps, generated only during evaluation
        visual_maps = None
        if not self.training:
            # RPA initial regional response:
            # A_i and the prototype scores before SRI
            rpa_maps = [
                scores_to_spatial_map(A, s).detach()
                for A, s in zip(A_list, proto_scores_list)
            ]

            # SRI-refined regional response:
            # A_i and the scores after cross-scale interaction
            sri_maps = [
                scores_to_spatial_map(A, s).detach()
                for A, s in zip(A_list, comp_scores_list)
            ]

            # Changes introduced by SRI
            sri_delta_maps = [
                (sri_map - rpa_map).detach()
                for rpa_map, sri_map in zip(rpa_maps, sri_maps)
            ]

            # Final spatial priors after back projection
            bp_maps = [
                prior.detach()
                for prior in priors
            ]

            visual_maps = {
                'rpa': rpa_maps,
                'sri': sri_maps,
                'sri_delta': sri_delta_maps,
                'bp': bp_maps,
            }

        return {
            'priors': priors,              # P2/P3/P4
            'assignments': A_list,
            'tokens': tokens_list,
            'refined_tokens': refined_tokens_list,
            'scores': comp_scores_list,
            'proto_scores': proto_scores_list,
            'visual_maps': visual_maps,
        }
