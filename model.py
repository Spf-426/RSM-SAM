from __future__ import annotations

import copy
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import SAM2FeatureExtractor, TimmFeatureExtractor, MultiScaleProjector
from pfa import ORSIAdapter
from region_scale import HRSCModule
from decoder import RegionGuidedBoundaryStructureDecoder


# Complete network
# ----------------------------------------------------------------------

class RSM_SAM_Model(nn.Module):
    def __init__(
        self,
        encoder: str = "sam2",
        sam2_repo: str = "",
        sam2_config: str = "",
        sam2_ckpt: str = "",
        timm_name: str = "pvt_v2_b2",
        channels: int = 256,
        freeze_encoder: bool = True,
        use_adapter: bool = True,
        use_hrsc: bool = True,
        hard_start_epoch: int = 10,
        proto_momentum: float = 0.99,
        use_edge_enhance: bool = True,
    ):
        super().__init__()
        self.encoder_type = encoder

        if encoder == "sam2":
            self.encoder = SAM2FeatureExtractor(
                sam2_repo,
                sam2_config,
                sam2_ckpt,
                freeze=freeze_encoder,
            )
        elif encoder == "timm":
            self.encoder = TimmFeatureExtractor(
                timm_name,
                pretrained=True,
                freeze=freeze_encoder,
            )
        else:
            raise ValueError(f"Unknown encoder: {encoder}")

        self.projector = MultiScaleProjector(
            out_ch=channels,
            num_out=4,
        )
        self.use_adapter = use_adapter
        self.adapters = (
            nn.ModuleList(
                [ORSIAdapter(channels) for _ in range(4)]
            )
            if use_adapter
            else nn.ModuleList(
                [nn.Identity() for _ in range(4)]
            )
        )

        self.use_hrsc = use_hrsc
        self.hrsc = (
            HRSCModule(
                channels=channels,
                hard_start_epoch=hard_start_epoch,
                proto_momentum=proto_momentum,
            )
            if use_hrsc
            else None
        )

        self.decoder = RegionGuidedBoundaryStructureDecoder(
            channels=channels,
            use_edge_enhance=use_edge_enhance,
        )

        # Fallback feature-derived priors when regional modeling is disabled.
        self.coarse_heads = nn.ModuleList(
            [nn.Conv2d(channels, 1, 1) for _ in range(3)]
        )

    def extract_feats(
        self,
        x: torch.Tensor,
    ) -> List[torch.Tensor]:
        feats = self.encoder(x)
        feats = self.projector(feats)
        feats = [
            adapter(feat)
            for adapter, feat in zip(
                self.adapters,
                feats,
            )
        ]
        return feats

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict:
        input_size = x.shape[-2:]
        feats = self.extract_feats(x)

        if self.use_hrsc:
            hrsc_out = self.hrsc(feats)
            priors = hrsc_out["priors"]
        else:
            priors = [
                head(feat)
                for head, feat in zip(
                    self.coarse_heads,
                    [feats[1], feats[2], feats[3]],
                )
            ]
            hrsc_out = None

        dec = self.decoder(feats, priors)
        logits = dec["logits"]

        logits_up = [
            F.interpolate(
                logit,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
            for logit in logits
        ]
        edge_up = F.interpolate(
            dec["edge"],
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        out = {
            "logits": logits_up,
            "edge": edge_up,
            "priors": priors,
            "features": feats,
            "hrsc": hrsc_out,
            "decoder_feats": dec["decoder_feats"],
        }

        return out


def build_rsm_model(args):
    return RSM_SAM_Model(
        encoder=args.encoder,
        sam2_repo=args.sam2_repo,
        sam2_config=args.sam2_config,
        sam2_ckpt=args.sam2_ckpt,
        timm_name=args.timm_name,
        channels=args.channels,
        freeze_encoder=not args.unfreeze_encoder,
        use_adapter=not args.no_adapter,
        use_hrsc=not args.no_hrsc,
        hard_start_epoch=args.hard_start_epoch,
        proto_momentum=args.proto_momentum,
        use_edge_enhance=getattr(
            args,
            "use_edge_enhance",
            True,
        ),
    )


# Model factory and ablation options
# ----------------------------------------------------------------------

class IdentityRegionCompetition(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, tokens_list, proto_scores_list):
        return tokens_list, proto_scores_list


def build_model(args):
    mode = getattr(args, "ablation_mode", "full")

    if mode not in ["decoder", "rpa", "full"]:
        raise ValueError("Unknown ablation_mode: {}".format(mode))

    new_args = copy.copy(args)

    if mode == "decoder":
        setattr(new_args, "no_hrsc", True)

    model = build_rsm_model(new_args)

    if mode == "decoder":
        if hasattr(model, "use_hrsc"):
            model.use_hrsc = False

    if mode == "rpa":
        if not hasattr(model, "hrsc"):
            raise RuntimeError("RPA ablation requires model.hrsc.")
        model.hrsc.comp = IdentityRegionCompetition()

    return model
