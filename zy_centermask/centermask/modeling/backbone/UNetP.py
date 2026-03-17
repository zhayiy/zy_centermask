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

__all__ = [
    "build_fcos_unetp_backbone"
]


class DoubleConv(nn.Module):
    """UNet基础卷积块：2次卷积 + BN + ReLU"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            # 第一个卷积层：保持尺寸（padding=1）
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),  # 批量归一化，加速训练
            nn.ReLU(inplace=True),  # 激活函数
            # 第二个卷积层
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """编码器下采样模块：最大池化 + 基础卷积块"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),  # 下采样：尺寸减半，通道数不变
            DoubleConv(in_channels, out_channels)  # 卷积：通道数提升
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """解码器上采样模块：转置卷积 + 拼接 + 基础卷积块"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 转置卷积上采样：尺寸翻倍，通道数减半
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        # 拼接后卷积：输入通道数 = 上采样通道数 + 编码器特征通道数
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        # 1. 上采样解码器特征
        x1 = self.up(x1)

        # 2. 处理尺寸不匹配（补边）：应对奇数尺寸图像的下/上采样偏差
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        # 3. 跳跃连接：拼接编码器特征（x2）和解码器特征（x1）
        x = torch.cat([x2, x1], dim=1)  # dim=1：通道维度拼接

        # 4. 卷积融合特征
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels, layers, base_features=64):
        super().__init__()
        # 校验层数参数合法性
        if layers < 1:
            raise ValueError("layers参数必须≥1，1层表示仅输入层+输出层，无下/上采样")
        self.in_channels = in_channels
        self.layers = layers
        self.base_features = base_features
        # 生成特征通道数列表：每层通道数翻倍（如layers=4 → [64, 128, 256, 512]）
        self.features = [base_features * (2 ** i) for i in range(layers+2)]

        # 1. 输入卷积层（第一层）
        self.inc = DoubleConv(in_channels, self.features[0])
        self.down1 = Down(self.features[0], self.features[1])
        self.down2 = Down(self.features[1], self.features[2])

        # 2. 动态构建编码器下采样模块（layers-1层，因为输入层算第一层）
        self.downs = nn.ModuleList()
        for i in range(layers - 1):
            in_feat = self.features[i+2]
            out_feat = self.features[i + 3]
            self.downs.append(Down(in_feat, out_feat))

        # 3. 动态构建解码器上采样模块（layers-1层）
        self.ups = nn.ModuleList()
        for i in range(layers + 1, 2, -1):
            in_feat = self.features[i]
            out_feat = self.features[i - 1]
            self.ups.append(Up(in_feat, out_feat))

        # 4. 输出层

    def forward(self, x):
        # 保存编码器各层特征（用于跳跃连接）
        x = self.inc(x)
        x1 = self.down1(x)
        x2 = self.down2(x1)
        encoder_features = [x,x1,x2]  # 第一层特征
        # 编码器前向传播：执行所有下采样模块
        for down in self.downs:
            next_feat = down(encoder_features[-1])
            encoder_features.append(next_feat)

        outputs = []
        # 解码器前向传播：执行所有上采样模块，逆序拼接编码器特征
        x = encoder_features[-1]  # 从最深层特征开始
        outputs.append(x)
        for i, up in enumerate(self.ups):
            # 取出对应层级的编码器特征（跳过最后一个已使用的特征）
            encoder_feat = encoder_features[-(i + 2)]
            x = up(x, encoder_feat)
            outputs.append(x)

        # 输出层
        # logits = self.outc(x)
        return outputs

class UNetP(Backbone):
    """
    最终修复版：解决通道数不匹配问题
    - UNet输出：[U4(H/8), U3(H/4), U2(H/2), U1(H)]
    - 目标输出：P2(H/2)、P3(H/4)、P4(H/8)
    """

    def __init__(self, cfg, in_channels, p_layers, downsample_mode='maxpool', norm="", base_features=256):
        super().__init__()
        # 1. 基础参数
        if p_layers < 1 or p_layers > 3:
            raise ValueError("p_layers仅支持1/2/3，对应输出P2/P2+P3/P2+P3+P4")
        self.p_layers = p_layers
        self.base_features = base_features
        self.fpn_channels = 256  # FPN统一输出通道

        # 2. 初始化UNet
        self.unet = UNet(in_channels=in_channels, layers=p_layers + 1)

        # 3. 下采样层
        if downsample_mode == 'maxpool':
            self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)
        elif downsample_mode == 'avgpool':
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            raise ValueError("downsample_mode仅支持'maxpool'或'avgpool'")

        # 4. 关键新增：U1的通道映射层（64→256）
        use_bias = norm == ""
        u1_norm = get_norm(norm, self.fpn_channels)
        self.u1_conv = Conv2d(
            base_features, self.fpn_channels,  # 64→256通道
            kernel_size=1, stride=1, padding=0,
            bias=use_bias, norm=u1_norm
        )

        # 5. FPN侧边卷积+输出卷积（ModuleList注册）
        self._out_features = []
        self._out_feature_channels = {}
        self._out_feature_strides = {}
        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()

        # U2/U3/U4的通道数：128/256/512
        u_channels = [512, 1024, 2048]
        for i in range(p_layers):
            # 特征名：P2/P3/P4
            feat_name = f"p{i + 3}"
            self._out_features.append(feat_name)
            self._out_feature_channels[feat_name] = self.fpn_channels
            self._out_feature_strides[feat_name] = 2 ** (i + 3)  # P3=8, P4=16, P5=32

            # 侧边卷积：U特征→256通道
            lateral_norm = get_norm(norm, self.fpn_channels)
            l_conv = Conv2d(
                u_channels[i], self.fpn_channels,
                kernel_size=1, stride=1, padding=0,
                bias=use_bias, norm=lateral_norm
            )
            # 输出卷积：3x3调整特征
            output_norm = get_norm(norm, self.fpn_channels)
            o_conv = Conv2d(
                self.fpn_channels, self.fpn_channels,
                kernel_size=3, stride=1, padding=1,
                bias=use_bias, norm=output_norm
            )

            self.lateral_convs.append(l_conv)
            self.output_convs.append(o_conv)

    def align(self, down_feat, target_feat):
        """尺寸对齐：补边/裁剪到目标尺寸"""
        diffY = target_feat.size()[2] - down_feat.size()[2]
        diffX = target_feat.size()[3] - down_feat.size()[3]
        down_feat_aligned = F.pad(
            down_feat,
            [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2]
        )
        return down_feat_aligned

    def forward(self, x):
        # 1. 设备迁移（所有层移到输入设备）
        device = x.device
        self.unet.to(device)
        self.downsample.to(device)
        self.u1_conv.to(device)
        self.lateral_convs.to(device)
        self.output_convs.to(device)

        # 2. 获取UNet输出：[U4, U3, U2, U1]
        u_features = self.unet(x)
        u4, u3, u2, u1 = u_features  # 解包，避免索引错误

        # 3. 生成P2(H/2)：核心修复通道映射
        # U1下采样→H/2，通道仍为64
        u1_down = self.downsample(u1)
        # 关键：U1下采样特征→256通道（解决通道不匹配）
        u1_down_mapped = self.u1_conv(u1_down)
        # 尺寸对齐到U2
        u1_down_aligned = self.align(u1_down_mapped, u2)
        # U2→256通道
        u2_lateral = self.lateral_convs[0](u2)
        # 现在通道都是256，尺寸一致，可相加
        p2 = u1_down_aligned + u2_lateral
        p2 = self.output_convs[0](p2)
        p_features = [p2]

        # 4. 生成P3(H/4)、P4(H/8)
        target_us = [u3, u4]  # P3对应U3, P4对应U4
        for i in range(1, self.p_layers):
            # P(n-1)下采样+通道已为256
            p_prev_down = self.downsample(p_features[-1])
            # 尺寸对齐到目标U特征
            target_u = target_us[i - 1]
            p_prev_aligned = self.align(p_prev_down, target_u)
            # 目标U特征→256通道
            u_lateral = self.lateral_convs[i](target_u)
            # 相加+输出卷积
            p_current = p_prev_aligned + u_lateral
            p_current = self.output_convs[i](p_current)
            p_features.append(p_current)

        # 返回{P2: tensor, P3: tensor, ...}
        return {f: res for f, res in zip(self._out_features, p_features)}

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name],
                stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }

@BACKBONE_REGISTRY.register()
def build_unetp_backbone(cfg, input_shape):
    """
    Create a UNetFPN backbone instance from config.
    """
    out_features = cfg.MODEL.UNetFPN.OUT_FEATURES
    layers = len(out_features)
    return UNetP(cfg,
        input_shape.channels,
        layers,     # ADD
        # out_features=out_features,
    )

@BACKBONE_REGISTRY.register()
def build_fcos_unetp_backbone(cfg, input_shape: ShapeSpec):
    """
    Args:
        cfg: a detectron2 CfgNode

    Returns:
        backbone (Backbone): backbone module, must be a subclass of :class:`Backbone`.
    """
    bottom_up = build_unetp_backbone(cfg, input_shape)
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