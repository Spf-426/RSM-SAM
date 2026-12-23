from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def scores_to_spatial_map(
    assignment: torch.Tensor,
    scores: torch.Tensor
) -> torch.Tensor:
    if assignment.ndim != 4:
        raise ValueError(
            f"Expected assignment of shape [B, K, H, W], got {assignment.shape}"
        )

    if scores.ndim == 3 and scores.shape[-1] == 1:
        scores = scores.squeeze(-1)

    if scores.ndim != 2:
        raise ValueError(
            f"Expected scores of shape [B, K] or [B, K, 1], got {scores.shape}"
        )

    if assignment.shape[0] != scores.shape[0]:
        raise ValueError(
            f"Batch size mismatch between assignment and scores: "
            f"{assignment.shape[0]} vs {scores.shape[0]}"
        )

    if assignment.shape[1] != scores.shape[1]:
        raise ValueError(
            f"Token count mismatch between assignment and scores: "
            f"{assignment.shape[1]} vs {scores.shape[1]}"
        )

    scores = scores[:, :, None, None]


    spatial_map = torch.sum(
        assignment * scores,
        dim=1,
        keepdim=True
    )

    return spatial_map


IGNORE = -100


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
        b, c, h, w = feat.shape
        logits = self.assign(feat)
        A = torch.softmax(logits, dim=1)
        denom = A.flatten(2).sum(-1).clamp_min(1e-6)
        tokens = torch.einsum('bkhw,bchw->bkc', A, feat) / denom.unsqueeze(-1)
        return tokens, A


class PrototypeMemory(nn.Module):
    def __init__(self, channels: int = 256, num_classes: int = 4, momentum: float = 0.99, temperature: float = 0.07):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.temperature = temperature
        self.register_buffer('prototypes', F.normalize(torch.zeros(num_classes, channels), dim=-1))
        self.register_buffer('initialized', torch.zeros(num_classes))

    @torch.no_grad()
    def update(self, tokens: torch.Tensor, labels: torch.Tensor) -> None:
        for cls in range(self.num_classes):
            selected = tokens[labels == cls]
            if not selected.numel():
                continue
            mean = selected.float().mean(dim=0)
            if mean.norm() <= 1e-12:
                continue
            value = F.normalize(mean, dim=0)
            if self.initialized[cls] > 0:
                value = self.momentum * self.prototypes[cls].float() + (1 - self.momentum) * value
                if value.norm() <= 1e-12:
                    continue
            self.prototypes[cls].copy_(F.normalize(value, dim=0))
            self.initialized[cls] = 1

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        t = F.normalize(tokens, dim=-1)
        p = F.normalize(self.prototypes.detach().clone(), dim=-1, eps=1e-6)
        return torch.einsum('bkc,nc->bkn', t, p) / self.temperature

    def saliency_score(self, tokens: torch.Tensor, alpha_bg: float = 0.5, beta_hard: float = 0.8, gamma_bd: float = 0.2) -> torch.Tensor:
        raw = self.logits(tokens) * self.temperature
        s = raw[..., 1] - alpha_bg * raw[..., 0] - beta_hard * raw[..., 2] - gamma_bd * raw[..., 3]
        return s


class CrossScaleRelativeCompetition(nn.Module):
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
        tokens = torch.cat(tokens_list, dim=1)
        proto_scores = torch.cat(proto_scores_list, dim=1).unsqueeze(-1)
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
    """Pass GT masks only after feature warm-up. Apply the regional loss weight externally."""
    def __init__(
        self,
        channels: int = 256,
        k2: int = 128,
        k3: int = 64,
        k4: int = 32,
        proto_momentum: float = 0.99,
        hard_start_epoch: int | None = None,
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

    @staticmethod
    @torch.no_grad()
    def _labels_from_assignment(A, mask, score_proxy):
        # 0: background, 1: foreground, 2: hard negative, 3: boundary
        with torch.autocast(device_type=A.device.type, enabled=False):
            gt = F.interpolate(mask.float(), size=A.shape[-2:], mode="nearest")
            weights = A.float()
            mass = weights.sum((-2, -1))
            ratio = (weights * gt).sum((-2, -1)) / mass.clamp_min(1e-12)
            labels = torch.full_like(ratio, 3, dtype=torch.long)
            bg = ratio < 0.05
            labels[bg] = 0
            labels[ratio > 0.65] = 1
            labels[bg & (score_proxy.float().sigmoid() > 0.55)] = 2
            labels[mass <= 1e-12] = IGNORE
        return labels, ratio

    @staticmethod
    def _ce_ignore(logits, labels):
        valid = labels != IGNORE
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid], labels[valid])

    def _margin_loss(self, score: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        fg = score[labels == 1]
        hard = score[labels == 2]
        if fg.numel() == 0 or hard.numel() == 0:
            return score.sum() * 0.0
        return F.relu(self.margin - fg.mean() + hard.mean()).mean()

    def forward(self, feats: List[torch.Tensor], mask: torch.Tensor | None = None,
                epoch: int | None = None, update_memory: bool = True, *,
                warmup_complete: bool | None = None) -> Dict:
        if len(feats) != 4:
            raise ValueError("Expected F1, F2, F3 and F4.")
        supervised = self.training and mask is not None
        if supervised:
            if warmup_complete is None:
                if epoch is None or self.hard_start_epoch is None:
                    raise ValueError("Pass warmup_complete or configure a start epoch and pass epoch.")
                warmup_complete = epoch >= self.hard_start_epoch
            if not warmup_complete:
                raise ValueError("Bypass RPA/SRI during feature warm-up; use saliency supervision only.")
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            if mask.ndim != 4 or mask.shape[:2] != (feats[1].shape[0], 1):
                raise ValueError("Expected GT [B,1,H,W] or [B,H,W].")
            mask = mask.to(device=feats[1].device, dtype=torch.float32)
            if not ((mask >= 0) & (mask <= 1)).all():
                raise ValueError("Normalize GT to [0,1] before calling the module.")

        used_feats = [feats[1], feats[2], feats[3]]
        tokens_list, A_list = [], []
        for tok, feat in zip(self.tokenizers, used_feats):
            r, a = tok(feat)
            tokens_list.append(r)
            A_list.append(a)

        if supervised:

            with torch.no_grad():
                targets = [self._labels_from_assignment(a, mask, self.proto.saliency_score(t))
                           for a, t in zip(A_list, tokens_list)]
                labels, ratios = zip(*targets)
                if update_memory:
                    self.proto.update(torch.cat(tokens_list, dim=1), torch.cat(labels, dim=1))

        proto_scores_list = [self.proto.saliency_score(t) for t in tokens_list]

        refined_tokens_list, comp_scores_list = self.comp(tokens_list, proto_scores_list)

        priors = [self._prior_from_assignment(A, s) for A, s in zip(A_list, comp_scores_list)]

        visual_maps = None
        if not self.training:


            rpa_maps = [
                scores_to_spatial_map(A, s).detach()
                for A, s in zip(A_list, proto_scores_list)
            ]


            sri_maps = [
                scores_to_spatial_map(A, s).detach()
                for A, s in zip(A_list, comp_scores_list)
            ]


            sri_delta_maps = [
                (sri_map - rpa_map).detach()
                for rpa_map, sri_map in zip(rpa_maps, sri_maps)
            ]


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

        result = {
            'priors': priors,
            'assignments': A_list,
            'tokens': tokens_list,
            'refined_tokens': refined_tokens_list,
            'scores': comp_scores_list,
            'proto_scores': proto_scores_list,
            'visual_maps': visual_maps,
        }

        if supervised:
            def average(items):
                return torch.stack(list(items)).mean()

            losses = {
                "loss_proto": average(self._ce_ignore(self.proto.logits(t), y)
                                      for t, y in zip(tokens_list, labels)),
                "loss_region_cls": average(self._ce_ignore(head(t), y)
                                           for head, t, y in zip(self.cls_heads, tokens_list, labels)),
                "loss_margin": average(self._margin_loss(s, y)
                                       for s, y in zip(comp_scores_list, labels)),
                "loss_margin_pre": average(self._margin_loss(s, y)
                                           for s, y in zip(proto_scores_list, labels)),
            }
            result.update(losses=losses, labels=labels, occupancy=ratios)

            result["loss_reg"] = (losses["loss_proto"] + losses["loss_region_cls"]
                                  + losses["loss_margin"] + 0.5 * losses["loss_margin_pre"])
        return result
