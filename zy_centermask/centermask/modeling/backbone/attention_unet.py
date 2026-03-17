import torch
import torch.nn as nn
import torch.nn.functional as F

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

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # nn.Dropout2d(0.1),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)  # Before pooling - for skip connection
        down = self.pool(skip)  # After pooling - goes deeper
        return skip, down

class AttentionGate(nn.Module):
    def __init__(self, g_channels, s_channels, out_channels):
        super().__init__()
        self.Wg = nn.Sequential(
            nn.Conv2d(g_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )
        self.Ws = nn.Sequential(
            nn.Conv2d(s_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, g, s):
        g1 = self.Wg(g)       # Decoder features
        s1 = self.Ws(s)       # Skip connection features
        out = F.relu(g1 + s1) # Merge signals
        psi = self.psi(out)   # Attention map (0 to 1)
        return s * psi        # Filtered skip

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.att = AttentionGate(in_channels, skip_channels, out_channels)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)  # bilinear,nearest
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]

        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2])
        skip = self.att(x, skip)  # Filter skip with attention
        x = torch.cat([x, skip], dim=1)  # Merge
        return self.conv(x)

class AttentionUNet(Backbone): # cfg, n_channels, out_features, fpn_channels=256, bilinear=False
    def __init__(self, cfg, in_channels, out_features, fpn_channels=256):
        super().__init__()
        # Encoder
        self.enc1 = EncoderBlock(in_channels, 64)       # H/2
        self.enc2 = EncoderBlock(64, 128)       # H/4
        self.enc3 = EncoderBlock(128, 256)      # H/8
        self.enc4 = EncoderBlock(256, 512)  # H/16
        self.enc5 = EncoderBlock(512, 1024)  # H/32 # ADD

        # Bottleneck
        # self.bottleneck = ConvBlock(256, 512)
        self.bottleneck = ConvBlock(1024, 2048)  # H/32

        # Decoder
        self.dec0 = DecoderBlock(2048, 1024, 1024)  # ADD H/16
        self.dec1 = DecoderBlock(1024, 512, 512)  # H/8
        # self.dec2 = DecoderBlock(256, 128, 128)
        # self.dec3 = DecoderBlock(128, 64, 64)       # H/2

        self.lateral_p2 = nn.Conv2d(2048, fpn_channels, kernel_size=1)
        self.lateral_p3 = nn.Conv2d(1024, fpn_channels, kernel_size=1)
        self.lateral_p4 = nn.Conv2d(512, fpn_channels, kernel_size=1)

        # Output layer
        # self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

        if out_features is None:
            self._out_features = ["p3", "p4", "p5"]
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
        s1, p1 = self.enc1(x)       # H/2
        s2, p2 = self.enc2(p1)  # 4
        s3, p3 = self.enc3(p2)  # 8
        s4, p4 = self.enc4(p3)  # 16
        s5, p5 = self.enc5(p4)          # 32

        b1 = self.bottleneck(p5)        # 32    -> pp2

        d0 = self.dec0(b1, s5)      # 16
        d1 = self.dec1(d0, s4)      # 8
        # d2 = self.dec1(d1, s3)      # 4
        # d3 = self.dec2(d2, s2)      # 2

        pp5 = self.lateral_p2(b1)   # p5  32
        pp4 = self.lateral_p3(d0)   # p4       16
        pp3 = self.lateral_p4(d1)   # p3
        # pp2 = self.lateral_p5(d2)   # p2
        if "p2" in self._out_features:
            outputs["p2"] = pp3
        if "p3" in self._out_features:
            outputs["p3"] = pp3
        if "p4" in self._out_features:
            outputs["p4"] = pp4
        if "p5" in self._out_features:
            outputs["p5"] = pp5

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
def build_attentionunetfpn_backbone(cfg, input_shape):
    """
    Create a UNetFPN backbone instance from config.
    """
    out_features = cfg.MODEL.UNetFPN.OUT_FEATURES
    return AttentionUNet(
        cfg,
        input_shape.channels,
        out_features=out_features,
    )

@BACKBONE_REGISTRY.register()
def build_fcos_attentionunetfpn_backbone(cfg, input_shape: ShapeSpec):
    """
    Args:
        cfg: a detectron2 CfgNode

    Returns:
        backbone (Backbone): backbone module, must be a subclass of :class:`Backbone`.
    """
    bottom_up = build_attentionunetfpn_backbone(cfg, input_shape)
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