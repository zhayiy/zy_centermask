import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet_parts import DoubleConv,Down,Up
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.backbone.build import BACKBONE_REGISTRY
from detectron2.layers import (
    Conv2d,
    DeformConv,
    ModulatedDeformConv,
    FrozenBatchNorm2d,
    ShapeSpec,
    get_norm,
)

__all__ = [
    "build_fcos_unetfpn_backbone"
]

class UNetFPN(Backbone):
    """
    UNet backbone adapted for CenterMask / Detectron2 FPN interface
    Outputs: dict(p2, p3, p4, p5)
    """

    def __init__(self, cfg, n_channels, out_features, fpn_channels=256, bilinear=False):
        super().__init__()
        self.bilinear = bilinear

        # ---------- UNet encoder ----------
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        self.down5 = Down(1024, 2048)

        # ---------- Channel alignment (关键) ----------
        self.lateral_p2 = nn.Conv2d(256, fpn_channels, kernel_size=1)
        self.lateral_p3 = nn.Conv2d(512, fpn_channels, kernel_size=1)
        self.lateral_p4 = nn.Conv2d(1024, fpn_channels, kernel_size=1)
        self.lateral_p5 = nn.Conv2d(2048, fpn_channels, kernel_size=1)

        self.up5 = DoubleConv(2048, 2048)  # H/32
        self.up4 = Up(2048, 1024, bilinear)  # H/16
        self.up3 = Up(1024, 512, bilinear)  # H/8
        self.up2 = Up(512, 256, bilinear)  # H/4

        # Detectron2 backbone 必须有这个
        if out_features is None:
            self._out_features = ["p2", "p3", "p4", "p5"]
        else:
            self._out_features = out_features
        self._out_feature_channels = {
            "p2": fpn_channels,
            "p3": fpn_channels,
            "p4": fpn_channels,
            "p5": fpn_channels,
        }
        self._out_feature_strides = {
            "p2": 4,
            "p3": 8,
            "p4": 16,
            "p5": 32,
        }

    def forward(self, x):
        outputs = {}

        # ---------- Encoder ----------
        x0 = self.inc(x)  # H
        x1 = self.down1(x0)  # H/2
        x2 = self.down2(x1)  # H/4
        x3 = self.down3(x2)  # H/8
        x4 = self.down4(x3)  # H/16
        x5 = self.down5(x4)  # H/32

        u5 = self.up5(x5)  # H/32
        u4 = self.up4(x5, x4)  # H/16
        u3 = self.up3(u4, x3)
        u2 = self.up2(u3, x2)

        # ---------- UNet → FPN feature mapping ----------
        p5 = self.lateral_p5(u5)
        p4 = self.lateral_p4(u4)
        p3 = self.lateral_p3(u3)
        p2 = self.lateral_p2(u2)

        if "p2" in self._out_features:
            outputs["p2"] = p2
        if "p3" in self._out_features:
            outputs["p3"] = p3
        if "p4" in self._out_features:
            outputs["p4"] = p4
        if "p5" in self._out_features:
            outputs["p5"] = p5

        return outputs

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name],
                stride=self._out_feature_strides[name],
            )
            for name in self._out_features
        }

@BACKBONE_REGISTRY.register()
def build_unetfpn_backbone(cfg, input_shape):
    """
    Create a UNetFPN backbone instance from config.
    """
    out_features = cfg.MODEL.UNetFPN.OUT_FEATURES
    return UNetFPN(
        cfg,
        input_shape.channels,
        out_features=out_features,
    )

@BACKBONE_REGISTRY.register()
def build_fcos_unetfpn_backbone(cfg, input_shape: ShapeSpec):
    """
    Args:
        cfg: a detectron2 CfgNode

    Returns:
        backbone (Backbone): backbone module, must be a subclass of :class:`Backbone`.
    """
    bottom_up = build_unetfpn_backbone(cfg, input_shape)
    # in_features = cfg.MODEL.FPN.IN_FEATURES
    # out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    top_levels = cfg.MODEL.FCOS.TOP_LEVELS
    # in_channels_top = out_channels
    if top_levels == 2:
        top_block = None
    if top_levels == 1:
        top_block = None
    elif top_levels == 0:
        top_block = None
    # backbone = FPN(
    #     bottom_up=bottom_up,
    #     in_features=in_features,
    #     out_channels=out_channels,
    #     norm=cfg.MODEL.FPN.NORM,
    #     top_block=top_block,
    #     fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    # )
    return bottom_up