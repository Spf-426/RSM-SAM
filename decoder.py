from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# Region-guided decoder
# ----------------------------------------------------------------------

class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_ch,
        out_ch,
        k=3,
        p=1,
        dilation=1,
    ):
        super().__init__(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=k,
                padding=p,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )


class PriorGate(nn.Module):
    def __init__(self, channels=256):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Conv2d(
                channels + 1,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    def forward(self, feat, prior):
        prior = F.interpolate(
            prior,
            size=feat.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        g = self.gate(
            torch.cat(
                [feat, prior],
                dim=1,
            )
        )

        return feat * (1.0 + g)


class EdgeHead(nn.Module):
    def __init__(self, channels=256):
        super().__init__()

        self.fuse = nn.Sequential(
            ConvBNAct(
                channels * 2,
                channels,
            ),
            ConvBNAct(
                channels,
                channels // 2,
            ),
            nn.Conv2d(
                channels // 2,
                1,
                kernel_size=1,
            ),
        )

    def forward(self, f1, f2):
        f2u = F.interpolate(
            f2,
            size=f1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        return self.fuse(
            torch.cat(
                [f1, f2u],
                dim=1,
            )
        )


class EdgeDifferenceEnhance(nn.Module):
    """Lightweight shallow edge-difference enhancement."""

    def __init__(self, channels=256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        smooth = F.avg_pool2d(
            x,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        diff = torch.abs(
            x - smooth
        )

        gate = self.conv(
            torch.cat(
                [x, diff],
                dim=1,
            )
        )

        return x * (1.0 + gate)


# ============================================================
# Multi-Receptive Refinement
# ============================================================

class AsymmetricContextBranch(nn.Module):
    """Multi-receptive contextual branch."""

    def __init__(
        self,
        in_channels: int,
        branch_channels: int,
        kernel_size: int,
        dilation: int,
    ):
        super().__init__()

        if kernel_size <= 1:
            raise ValueError(
                "kernel_size must be > 1."
            )

        pad = kernel_size // 2

        self.project = ConvBNAct(
            in_channels,
            branch_channels,
            k=1,
            p=0,
        )

        self.horizontal = nn.Sequential(
            nn.Conv2d(
                branch_channels,
                branch_channels,
                kernel_size=(1, kernel_size),
                padding=(0, pad),
                bias=False,
            ),
            nn.BatchNorm2d(
                branch_channels
            ),
            nn.GELU(),
        )

        self.vertical = nn.Sequential(
            nn.Conv2d(
                branch_channels,
                branch_channels,
                kernel_size=(kernel_size, 1),
                padding=(pad, 0),
                bias=False,
            ),
            nn.BatchNorm2d(
                branch_channels
            ),
            nn.GELU(),
        )

        self.context = ConvBNAct(
            branch_channels,
            branch_channels,
            k=3,
            p=dilation,
            dilation=dilation,
        )

    def forward(self, x):
        x = self.project(x)
        x = self.horizontal(x)
        x = self.vertical(x)
        x = self.context(x)

        return x


class MultiReceptiveRefinement(nn.Module):
    """Residual multi-receptive refinement.

    Four branches capture progressively enlarged context.
    A zero-initialized residual scale keeps the initial
    mapping identical to the original RG Decoder.
    """

    def __init__(
        self,
        channels: int = 256,
    ):
        super().__init__()

        if channels % 4 != 0:
            raise ValueError(
                "channels must be divisible by 4."
            )

        branch_channels = channels // 4

        self.branch0 = ConvBNAct(
            channels,
            branch_channels,
            k=1,
            p=0,
        )

        self.branch1 = AsymmetricContextBranch(
            in_channels=channels,
            branch_channels=branch_channels,
            kernel_size=3,
            dilation=3,
        )

        self.branch2 = AsymmetricContextBranch(
            in_channels=channels,
            branch_channels=branch_channels,
            kernel_size=5,
            dilation=5,
        )

        self.branch3 = AsymmetricContextBranch(
            in_channels=channels,
            branch_channels=branch_channels,
            kernel_size=7,
            dilation=7,
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

        # Exact identity at initialization.
        self.alpha = nn.Parameter(
            torch.zeros(
                1,
                channels,
                1,
                1,
            )
        )

    def forward(self, x):
        b0 = self.branch0(x)
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)

        context = self.fuse(
            torch.cat(
                [
                    b0,
                    b1,
                    b2,
                    b3,
                ],
                dim=1,
            )
        )

        return x + self.alpha * context


# ============================================================
# New: Deep Channel Calibration
# ============================================================

class DeepChannelCalibration(nn.Module):
    """Lightweight deep semantic channel calibration.

    Workflow:
        X
        -> Global Average Pooling
        -> local cross-channel Conv1d
        -> Sigmoid channel weights
        -> calibrated feature

    The calibrated feature is injected through a zero-initialized
    residual coefficient:

        Y = X + beta * (X_calibrated - X)

    Therefore:
        beta = 0  -> Y = X

    This guarantees exact baseline behavior at initialization.

    When beta approaches 1:
        Y -> X_calibrated

    Unlike an enhancement-only residual gate, this formulation
    can suppress channels as well as preserve informative ones.
    """

    def __init__(
        self,
        channels: int = 256,
        gamma: float = 2.0,
        b: float = 1.0,
    ):
        super().__init__()

        if channels <= 0:
            raise ValueError(
                "channels must be positive."
            )

        # Adaptive ECA-style kernel size.
        #
        # For C=256:
        # log2(256)=8
        # k≈5
        t = int(
            abs(
                (
                    math.log2(channels)
                    + b
                )
                / gamma
            )
        )

        kernel_size = (
            t
            if t % 2 == 1
            else t + 1
        )

        kernel_size = max(
            3,
            kernel_size,
        )

        self.channels = channels
        self.kernel_size = kernel_size

        self.avg_pool = (
            nn.AdaptiveAvgPool2d(1)
        )

        # IMPORTANT:
        # convolution is performed along the channel axis.
        self.channel_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )

        # Exact baseline protection.
        self.beta = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, x):
        if x.dim() != 4:
            raise ValueError(
                "DeepChannelCalibration expects "
                "a BCHW tensor."
            )

        if x.shape[1] != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, "
                f"got {x.shape[1]}."
            )

        # [B, C, H, W]
        # ->
        # [B, C, 1, 1]
        descriptor = self.avg_pool(x)

        # [B, C, 1, 1]
        # ->
        # [B, 1, C]
        descriptor = (
            descriptor
            .squeeze(-1)
            .transpose(-1, -2)
        )

        # Local cross-channel interaction.
        descriptor = self.channel_conv(
            descriptor
        )

        # [B, 1, C]
        # ->
        # [B, C, 1, 1]
        weights = (
            torch.sigmoid(descriptor)
            .transpose(-1, -2)
            .unsqueeze(-1)
        )

        calibrated = x * weights

        # Zero-init residual calibration.
        #
        # beta = 0:
        # output == x exactly.
        #
        # beta = 1:
        # output == calibrated.
        output = (
            x
            + self.beta
            * (
                calibrated
                - x
            )
        )

        return output


# ============================================================
# RG Decoder
# ============================================================

class RegionGuidedBoundaryStructureDecoder(nn.Module):
    """Region-guided boundary-structure decoder.

    Current experimental version:

        RG Decoder
        + Multi-Receptive Refinement (D4/D3/D2)
        + Deep Channel Calibration (D4 only)

    D1 remains unchanged to protect fine spatial details
    and boundary reconstruction.
    """

    def __init__(
        self,
        channels=256,
        use_edge_enhance=True,
    ):
        super().__init__()

        self.use_edge_enhance = bool(
            use_edge_enhance
        )

        if self.use_edge_enhance:
            self.edge_enhance1 = (
                EdgeDifferenceEnhance(
                    channels
                )
            )

            self.edge_enhance2 = (
                EdgeDifferenceEnhance(
                    channels
                )
            )
        else:
            self.edge_enhance1 = None
            self.edge_enhance2 = None

        # Original prior-guided modulation.
        self.gates = nn.ModuleList(
            [
                PriorGate(channels)
                for _ in range(4)
            ]
        )

        # Original progressive fusion.
        self.l4 = ConvBNAct(
            channels,
            channels,
        )

        self.l3 = ConvBNAct(
            channels * 2,
            channels,
        )

        self.l2 = ConvBNAct(
            channels * 2,
            channels,
        )

        self.l1 = ConvBNAct(
            channels * 2,
            channels,
        )

        # ----------------------------------------------------
        # MRF: already validated improvement
        # ----------------------------------------------------

        self.mrf4 = (
            MultiReceptiveRefinement(
                channels
            )
        )

        self.mrf3 = (
            MultiReceptiveRefinement(
                channels
            )
        )

        self.mrf2 = (
            MultiReceptiveRefinement(
                channels
            )
        )

        # ----------------------------------------------------
        # NEW:
        # deep semantic channel calibration only at D4
        # ----------------------------------------------------

        self.deep_channel_calibration = (
            DeepChannelCalibration(
                channels=channels
            )
        )

        # Original edge pathway.
        self.edge_head = EdgeHead(
            channels
        )

        # Original final refinement.
        self.refine = nn.Sequential(
            ConvBNAct(
                channels + 2,
                channels,
            ),
            ConvBNAct(
                channels,
                channels // 2,
            ),
        )

        # Original prediction heads.
        self.pred1 = nn.Conv2d(
            channels // 2,
            1,
            kernel_size=1,
        )

        self.pred2 = nn.Conv2d(
            channels,
            1,
            kernel_size=1,
        )

        self.pred3 = nn.Conv2d(
            channels,
            1,
            kernel_size=1,
        )

        self.pred4 = nn.Conv2d(
            channels,
            1,
            kernel_size=1,
        )

    def forward(
        self,
        feats: List[torch.Tensor],
        priors: List[torch.Tensor],
    ):
        if len(feats) != 4:
            raise ValueError(
                f"Expected 4 feature maps, "
                f"got {len(feats)}."
            )

        if len(priors) != 3:
            raise ValueError(
                f"Expected 3 priors, "
                f"got {len(priors)}."
            )

        f1, f2, f3, f4 = feats

        # ----------------------------------------------------
        # Original shallow edge-difference enhancement
        # ----------------------------------------------------

        if self.use_edge_enhance:
            f1 = self.edge_enhance1(f1)
            f2 = self.edge_enhance2(f2)

        # ----------------------------------------------------
        # Original regional priors
        # ----------------------------------------------------

        p2, p3, p4 = priors

        p1 = F.interpolate(
            p2,
            size=f1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        f1 = self.gates[0](
            f1,
            p1,
        )

        f2 = self.gates[1](
            f2,
            p2,
        )

        f3 = self.gates[2](
            f3,
            p3,
        )

        f4 = self.gates[3](
            f4,
            p4,
        )

        # ====================================================
        # D4
        # ====================================================

        d4 = self.l4(f4)

        # Multi-receptive contextual refinement.
        d4 = self.mrf4(d4)

        # NEW:
        # channel calibration is applied ONLY at D4.
        d4 = self.deep_channel_calibration(
            d4
        )

        # ====================================================
        # D3
        # ====================================================

        d4_up = F.interpolate(
            d4,
            size=f3.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        d3 = self.l3(
            torch.cat(
                [
                    f3,
                    d4_up,
                ],
                dim=1,
            )
        )

        d3 = self.mrf3(d3)

        # ====================================================
        # D2
        # ====================================================

        d3_up = F.interpolate(
            d3,
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        d2 = self.l2(
            torch.cat(
                [
                    f2,
                    d3_up,
                ],
                dim=1,
            )
        )

        d2 = self.mrf2(d2)

        # ====================================================
        # D1
        # ====================================================

        # No MRF and no channel calibration at D1.
        # Preserve fine-grained high-resolution information.

        d2_up = F.interpolate(
            d2,
            size=f1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        d1 = self.l1(
            torch.cat(
                [
                    f1,
                    d2_up,
                ],
                dim=1,
            )
        )

        # ----------------------------------------------------
        # Original edge prediction
        # ----------------------------------------------------

        edge = self.edge_head(
            f1,
            f2,
        )

        p1r = F.interpolate(
            p1,
            size=d1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        edge_r = F.interpolate(
            edge,
            size=d1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # ----------------------------------------------------
        # Original final structure refinement
        # ----------------------------------------------------

        r = self.refine(
            torch.cat(
                [
                    d1,
                    edge_r,
                    p1r,
                ],
                dim=1,
            )
        )

        # ----------------------------------------------------
        # Original deep supervision
        # ----------------------------------------------------

        out1 = self.pred1(r)
        out2 = self.pred2(d2)
        out3 = self.pred3(d3)
        out4 = self.pred4(d4)

        return {
            "logits": [
                out1,
                out2,
                out3,
                out4,
            ],
            "edge": edge,
            "decoder_feats": [
                d1,
                d2,
                d3,
                d4,
            ],
        }
