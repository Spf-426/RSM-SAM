from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Encoder and scale organization
# ----------------------------------------------------------------------

class SAM2FeatureExtractor(nn.Module):
    """Robust wrapper for SAM2 image encoder.

    It tries official SAM2 APIs in this order:
    1) model.forward_image + model._prepare_backbone_features
    2) model.image_encoder output dictionary with backbone_fpn
    3) model.image_encoder raw tensor/list

    It returns a list of feature maps from high resolution to low resolution.
    """
    def __init__(self, repo: str, config: str, checkpoint: str, freeze: bool = True):
        super().__init__()
        if repo:
            repo = str(Path(repo).expanduser())
            if repo not in sys.path:
                sys.path.insert(0, repo)
        try:
            from sam2.build_sam import build_sam2
        except Exception as e:
            raise ImportError(
                'Cannot import SAM2. Please set --sam2-repo to your local SAM2 repo, e.g. third_party/sam2. '
                f'Original error: {repr(e)}'
            )
        self.model = build_sam2(config, checkpoint, device='cpu')
        self.freeze = freeze
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.model.eval()

    def train(self, mode=True):
        # Keep frozen SAM2 in eval mode. Other modules are controlled by parent model.
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    @staticmethod
    def _to_bchw(feat: torch.Tensor, size, b: int) -> torch.Tensor:
        if feat.ndim == 4:
            return feat
        h, w = int(size[0]), int(size[1])
        if feat.ndim == 3:
            # Common SAM2 internal layout: HW x B x C
            if feat.shape[1] == b:
                return feat.permute(1, 2, 0).contiguous().view(b, feat.shape[2], h, w)
            # Alternative: B x HW x C
            if feat.shape[0] == b:
                return feat.permute(0, 2, 1).contiguous().view(b, feat.shape[2], h, w)
        raise RuntimeError(f'Unsupported SAM2 feature shape: {tuple(feat.shape)}, size={size}, B={b}')

    def _extract_impl(self, x: torch.Tensor) -> List[torch.Tensor]:
        b = x.shape[0]
        # API used by SAM2ImagePredictor internally
        if hasattr(self.model, 'forward_image') and hasattr(self.model, '_prepare_backbone_features'):
            out = self.model.forward_image(x)
            prep = self.model._prepare_backbone_features(out)
            # prep usually: (_, vision_feats, vision_pos_embeds, feat_sizes)
            if isinstance(prep, tuple) and len(prep) >= 4:
                vision_feats = prep[1]
                feat_sizes = prep[3]
                feats = [self._to_bchw(f, s, b) for f, s in zip(vision_feats, feat_sizes)]
                feats = sorted(feats, key=lambda t: t.shape[-2] * t.shape[-1], reverse=True)
                return feats
        # image_encoder dictionary path
        enc = self.model.image_encoder(x)
        if isinstance(enc, dict):
            if 'backbone_fpn' in enc and enc['backbone_fpn'] is not None:
                feats = enc['backbone_fpn']
                feats = [f for f in feats if isinstance(f, torch.Tensor)]
                feats = sorted(feats, key=lambda t: t.shape[-2] * t.shape[-1], reverse=True)
                return feats
            if 'vision_features' in enc and isinstance(enc['vision_features'], torch.Tensor):
                return [enc['vision_features']]
        if isinstance(enc, (list, tuple)):
            feats = [f for f in enc if isinstance(f, torch.Tensor)]
            feats = sorted(feats, key=lambda t: t.shape[-2] * t.shape[-1], reverse=True)
            return feats
        if isinstance(enc, torch.Tensor):
            return [enc]
        raise RuntimeError('Cannot parse SAM2 image_encoder output. Please inspect your SAM2 version.')

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.freeze:
            with torch.no_grad():
                feats = self._extract_impl(x)
        else:
            feats = self._extract_impl(x)
        return feats


class TimmFeatureExtractor(nn.Module):
    """Fallback/debug encoder. Not for final TGRS result.

    Useful for verifying the rest of the pipeline when SAM2 is not ready.
    """
    def __init__(self, name='pvt_v2_b2', pretrained=True, freeze=False):
        super().__init__()
        try:
            import timm
        except Exception as e:
            raise ImportError('Please install timm or use --encoder sam2.') from e
        self.model = timm.create_model(name, pretrained=pretrained, features_only=True)
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        feats = self.model(x)
        return sorted(feats, key=lambda t: t.shape[-2] * t.shape[-1], reverse=True)


class MultiScaleProjector(nn.Module):
    """Project arbitrary encoder channels to a fixed channel count.

    Uses LazyConv2d to support different encoder channel counts.
    """
    def __init__(self, out_ch=256, num_out=4):
        super().__init__()
        self.out_ch = out_ch
        self.num_out = num_out
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.LazyConv2d(out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            ) for _ in range(num_out)
        ])

    def _ensure_four_scales(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        feats = sorted(feats, key=lambda t: t.shape[-2] * t.shape[-1], reverse=True)
        # Remove duplicate same-resolution maps, keep first at each resolution.
        uniq = []
        seen = set()
        for f in feats:
            hw = f.shape[-2:]
            if hw not in seen:
                uniq.append(f); seen.add(hw)
        feats = uniq
        while len(feats) < self.num_out:
            # create lower-res feature by pooling the last map
            feats.append(F.avg_pool2d(feats[-1], kernel_size=2, stride=2, ceil_mode=True))
        if len(feats) > self.num_out:
            # choose high to low; use first num_out maps
            feats = feats[:self.num_out]
        return feats

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        feats = self._ensure_four_scales(feats)
        return [proj(f) for proj, f in zip(self.proj, feats)]
