#!/usr/bin/env python
# -*- coding: utf-8 -*-
# --------------------------------------------------------
# Descripttion: https://github.com/sxhxliang/detectron2_backbone
# version: 0.0.1
# Author: Shihua Liang (sxhx.liang@gmail.com)
# FilePath: /detectron2_backbone/detectron2_backbone/backbone/bifpn.py
# Create: 2020-05-04 10:26:54
# LastAuthor: Shihua Liang
# lastTime: 2020-05-06 19:57:30
# --------------------------------------------------------
import math

import torch
from torch import nn
from torch.nn import init
from torch.nn import functional as F
from torch.nn.parameter import Parameter

import fvcore.nn.weight_init as weight_init
from detectron2.modeling.backbone import Backbone, build_resnet_backbone
from detectron2.modeling.backbone.build import BACKBONE_REGISTRY
from detectron2.layers import FrozenBatchNorm2d, ShapeSpec, get_norm

from ..layers import Conv2d, SeparableConv2d, MaxPool2d, Swish, MemoryEfficientSwish
# from .efficientnet import build_efficientnet_backbone

class space_to_depth(nn.Module):
    # Changing the dimension of the Tensor
    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], self.d)

def build_norm_layer(norm, out_channels, momentum=0.01, eps=1e-3, num_groups=32):
    """
    统一构造归一化层

    支持:
        "" / None   -> Identity
        "BN"        -> BatchNorm2d
        "SyncBN"    -> SyncBatchNorm
        "FrozenBN"  -> FrozenBatchNorm2d
        "GN"        -> GroupNorm
    """
    if norm is None or norm == "":
        return nn.Identity()

    if norm == "BN":
        return nn.BatchNorm2d(out_channels, momentum=momentum, eps=eps)

    if norm == "SyncBN":
        return nn.SyncBatchNorm(out_channels, momentum=momentum, eps=eps)

    if norm == "FrozenBN":
        return FrozenBatchNorm2d(out_channels)

    if norm == "GN":
        # 保证 group 数能整除通道数
        g = min(num_groups, out_channels)
        while out_channels % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(g, out_channels, eps=eps)

    # 兜底：优先尝试 detectron2 内置
    m = get_norm(norm, out_channels)
    if m is None:
        return nn.Identity()
    return m

# 自动填充函数，用于确保卷积操作后输出的特征图尺寸与输入相同
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """计算填充大小，使得卷积操作后输出尺寸与输入相同。

    参数:
        k (int or list): 卷积核大小
        p (int or list, optional): 填充大小，默认为None
        d (int or list, optional): 膨胀因子，默认为1

    返回:
        p (int or list): 计算后的填充大小
    """
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # 计算实际卷积核大小
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # 自动计算填充大小
    return p


# 定义SPDConv类，继承自nn.Module
class SPDConv(nn.Module):
    """标准卷积层，支持多种参数配置，包括输入通道数、输出通道数、卷积核大小、步幅、填充、分组、膨胀因子和激活函数。

    参数:
        c1 (int): 输入通道数
        c2 (int): 输出通道数
        k (int, optional): 卷积核大小，默认为1
        s (int, optional): 步幅，默认为1
        p (int or list, optional): 填充大小，默认为None
        g (int, optional): 分组数，默认为1
        d (int or list, optional): 膨胀因子，默认为1
        act (bool or nn.Module, optional): 是否使用激活函数，默认为True
    """
    default_act = nn.SiLU()  # 默认激活函数为SiLU

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True, norm="BN"):
        """初始化卷积层。

        参数:
            c1 (int): 输入通道数
            c2 (int): 输出通道数
            k (int, optional): 卷积核大小，默认为1
            s (int, optional): 步幅，默认为1
            p (int or list, optional): 填充大小，默认为None
            g (int, optional): 分组数，默认为1
            d (int or list, optional): 膨胀因子，默认为1
            act (bool or nn.Module, optional): 是否使用激活函数，默认为True
        """
        super().__init__()
        c1 = c1 * 4  # 将输入通道数乘以4
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)  # 定义卷积层
        # self.bn = nn.BatchNorm2d(c2)  # 定义批量归一化层
        self.bn = build_norm_layer(norm, c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()  # 定义激活函数

    def forward(self, x):
        """前向传播函数，对输入进行卷积、批量归一化和激活操作。

        参数:
            x (torch.Tensor): 输入张量

        返回:
            torch.Tensor: 处理后的张量
        """
        # 将输入张量按通道维度进行切片并拼接，增加通道数
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        # 应用卷积、批量归一化和激活函数
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """前向传播函数（融合版本），对输入进行卷积和激活操作，不包含批量归一化。

        参数:
            x (torch.Tensor): 输入张量

        返回:
            torch.Tensor: 处理后的张量
        """
        # 将输入张量按通道维度进行切片并拼接，增加通道数
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        # 应用卷积和激活函数
        return self.act(self.conv(x))

class Attention(nn.Module):
    def __init__(self, num_inputs, eps=1e-3):
        super().__init__()
        self.num_inputs = num_inputs
        self.atten_w = nn.Parameter(torch.ones(num_inputs))
        self.eps = eps

    def forward(self, inputs):
        assert isinstance(inputs, list) and len(inputs) == self.num_inputs
        atten_w = F.relu(self.atten_w)
        return sum(x_ * w for x_, w in zip(inputs, atten_w)) / (atten_w.sum() + self.eps)

    def __repr__(self):
        s = ('num_inputs={num_inputs}'
             ', eps={eps}')
        return self.__class__.__name__ + '(' + s.format(**self.__dict__) + ')'


class BiFPNLayer(nn.Module):
    """
    Generic BiFPN layer that supports arbitrary number of levels (>=2).

    Input:
        inputs = (laterals, skip_features)
        - laterals: tuple/list of feature tensors in high->low resolution order
        - skip_features: tuple/list aligned with laterals (same length) OR None.
          Only used when self.lateral=True (typically only the first BiFPN layer).
          Subsequent layers may receive skip_features=None safely (nn.Sequential).

    Output:
        (out_features, None)  # keep compatibility with existing Sequential usage
    """
    def __init__(self, out_channels, num_levels, in_channels=None, lateral=False,
                 attention=True, norm='', epsilon=1e-4, top_block=None):
        super().__init__()
        assert num_levels >= 2, "BiFPNLayer requires num_levels >= 2"
        self.num_levels = num_levels
        self.epsilon = epsilon
        self.attention = attention
        self.lateral = lateral
        self.top_block = top_block

        mom = 0.01
        eps = 1e-3

        # top-down convs for levels 0..L-2
        self.convs_up = nn.ModuleList([
            SeparableConv2d(out_channels, out_channels, 3, padding_mode='static_same',
                            norm=norm, momentum=mom, eps=eps)
            for _ in range(num_levels - 1)
        ])
        # bottom-up convs for levels 1..L-1
        self.convs_down = nn.ModuleList([
            SeparableConv2d(out_channels, out_channels, 3, padding_mode='static_same',
                            norm=norm, momentum=mom, eps=eps)
            for _ in range(num_levels - 1)
        ])

        if attention:
            # # top-down weights (2 inputs each)
            self.w1 = nn.ParameterList([
                nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
                for _ in range(num_levels - 1)
            ])
            # bottom-up weights (3 inputs each; if no skip, use first 2)
            self.w2 = nn.ParameterList([
                nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
                for _ in range(num_levels - 1)
            ])
            # self.w1 = nn.ParameterList([
            #     nn.Parameter(torch.tensor([1.5, 0.5], dtype=torch.float32), requires_grad=True)
            #     for _ in range(num_levels - 1)
            # ])
            #
            # self.w2 = nn.ParameterList([
            #     nn.Parameter(torch.tensor([1.5, 1.0, 0.5], dtype=torch.float32), requires_grad=True)
            #     for _ in range(num_levels - 1)
            # ])

        self._downsample = MaxPool2d(3, 2)
        # self._downsample = SPDConv(out_channels, out_channels)
        self._swish = MemoryEfficientSwish()

    def _weight_act(self, w):
        w = F.relu(w)
        return w / (w.sum() + self.epsilon)

    def _upsample(self, x):
        return F.interpolate(x, scale_factor=2, mode='nearest')

    def _fuse2(self, a, b, w=None):
        if self.attention and w is not None:
            ww = self._weight_act(w[:2])
            return ww[0] * a + ww[1] * b
        return a + b

    def _fuse3(self, a, b, c, w=None):
        if self.attention and w is not None:
            ww = self._weight_act(w)
            return ww[0] * a + ww[1] * b + ww[2] * c
        return a + b + c

    def forward(self, inputs):
        laterals, skip_features = inputs
        feats = list(laterals)
        L = len(feats)

        # allow Sequential to pass skip_features=None in later layers
        if skip_features is None:
            skip_features = (None,) * L

        # -------- top-down --------
        td = feats[:]
        td[-1] = feats[-1]
        for i in range(L - 2, -1, -1):
            up = self._upsample(td[i + 1])
            fused = self._fuse2(feats[i], up, self.w1[i] if self.attention else None)
            td[i] = self.convs_up[i](self._swish(fused))

        # -------- bottom-up --------
        out = td[:]
        for i in range(1, L):
            down = self._downsample(out[i - 1])
            cur = out[i]

            use_skip = (
                self.lateral
                and isinstance(skip_features, (list, tuple))
                and len(skip_features) == L
                and isinstance(skip_features[i], torch.Tensor)
            )

            if use_skip:
                fused = self._fuse3(skip_features[i], cur, down,
                                    self.w2[i - 1] if self.attention else None)
            else:
                fused = self._fuse2(cur, down,
                                    self.w2[i - 1] if self.attention else None)

            out[i] = self.convs_down[i - 1](self._swish(fused))

        return tuple(out), None

    def set_swish(self, memory_efficient=True):
        """Sets swish function as memory efficient (for training) or standard (for export)"""
        self._swish = MemoryEfficientSwish() if memory_efficient else Swish()


class BeforeBiFPNLayer(nn.Module):
    """
    Project backbone features to BiFPN channels.
    Supports arbitrary number of input levels (>=2) specified by in_channels.

    Returns:
        laterals: tuple length L (+ top levels if any), high->low resolution
        skips:    tuple length same as laterals; skips[0]=None; other backbone levels are Tensor;
                  top levels skips are None. Used only when BiFPNLayer(lateral=True).
    """
    def __init__(self, out_channels, in_channels=None, epsilon=1e-4, top_block=None, norm=""):
        super().__init__()
        self.epsilon = epsilon
        self.top_block = top_block
        mom = 0.01
        eps = 1e-3

        assert in_channels is not None and len(in_channels) >= 2, "in_channels must have >=2 levels"

        self.laterals = nn.ModuleList([
            nn.Sequential(
                Conv2d(c_in, out_channels, 1, stride=1, padding_mode='static_same'),
                build_norm_layer(norm, out_channels, momentum=mom, eps=eps),
            )
            for c_in in in_channels
        ])

        self.skips = nn.ModuleList([
            nn.Sequential(
                Conv2d(c_in, out_channels, 1, stride=1, padding_mode='static_same'),
                build_norm_layer(norm, out_channels, momentum=mom, eps=eps),
            )
            for c_in in in_channels
        ])

    def forward(self, inputs):
        laterals = [lat(x) for lat, x in zip(self.laterals, inputs)]
        skips = [sk(x) for sk, x in zip(self.skips, inputs)]
        skips = list(laterals)
        if len(skips) > 0:
            skips[0] = None

        if self.top_block is not None:
            extra = self.top_block(laterals[-1])
            laterals = laterals + list(extra)
            skips = skips + [None for _ in range(len(extra))]

        return tuple(laterals), tuple(skips)


class BiFPN(Backbone):
    """
    This module implements Bi-Derectional Feature Pyramid Network.
    It creates pyramid features built on top of some input feature maps.
    """

    def __init__(self,
                 bottom_up,
                 in_features,
                 out_channels,
                 fpn_repeat,
                 norm="",
                 top_block=None,
                 fuse_type="sum"):
        """
        Args:
            bottom_up (Backbone): module representing the bottom up subnetwork.
                Must be a subclass of :class:`Backbone`. The multi-scale feature
                maps generated by the bottom up network, and listed in `in_features`,
                are used to generate FPN levels.
            in_features (list[str]): names of the input feature maps coming
                from the backbone to which FPN is attached. For example, if the
                backbone produces ["res2", "res3", "res4"], any *contiguous* sublist
                of these may be used; order must be from high to low resolution.
            out_channels (int): number of channels in the output feature maps.
            norm (str): the normalization to use.
            top_block (nn.Module or None): if provided, an extra operation will
                be performed on the output of the last (smallest resolution)
                FPN output, and the result will extend the result list. The top_block
                further downsamples the feature map. It must have an attribute
                "num_levels", meaning the number of extra FPN levels added by
                this block, and "in_feature", which is a string representing
                its input feature (e.g., p5).
            fuse_type (str): types for fusing the top down features and the lateral
                ones. It can be "sum" (default), which sums up element-wise; or "avg",
                which takes the element-wise mean of the two.
        """
        super(BiFPN, self).__init__()
        assert isinstance(bottom_up, Backbone)

        # Feature map strides and channels from the bottom up network (e.g. ResNet)
        in_strides = [bottom_up._out_feature_strides[f] for f in in_features]   #
        in_channels = [bottom_up._out_feature_channels[f] for f in in_features] #

        self.in_features = in_features
        self.bottom_up = bottom_up

        # Return feature names are "p<stage>", like ["p2", "p3", ..., "p6"]
        self._out_feature_strides = {f"p{int(math.log2(s))}": s for s in in_strides}

        # top block output feature maps.

        if top_block is not None:
            last_stage = int(math.log2(in_strides[-1]))
            for s in range(last_stage, last_stage + top_block.num_levels):
                in_strides.append(2 ** (s + 1))
                in_channels.append(out_channels)
                self._out_feature_strides[f"p{s + 1}"] = 2 ** (s + 1)

        _assert_strides_are_log2_contiguous(in_strides)
        self.before_bifpn = BeforeBiFPNLayer(out_channels, in_channels, top_block=top_block,norm=norm)
        layers = []
        lateral = True
        first_layer = True
        for i in range(fpn_repeat):
            lateral = True if i == 0 else False
            if i > 0: lateral = False
            layers.append(BiFPNLayer(out_channels, num_levels=len(in_strides), norm=norm, lateral=lateral, top_block=top_block))
        self.bifpn = nn.Sequential(*layers)

        self._out_features = [k for k, _ in sorted(self._out_feature_strides.items(), key=lambda kv: kv[1])]
        self._out_feature_channels = {k: out_channels for k in self._out_features}
        self._size_divisibility = self._out_feature_strides[self._out_features[-1]]

    @property
    def size_divisibility(self):
        return self._size_divisibility

    def forward(self, x):
        """
        Args:
            input (dict[str->Tensor]): mapping feature map name (e.g., "res5") to
                feature map tensor for each feature level in high to low resolution order.

        Returns:
            dict[str->Tensor]:
                mapping from feature map name to FPN feature map tensor
                in high to low resolution order. Returned feature names follow the FPN
                paper convention: "p<stage>", where stage has stride = 2 ** stage e.g.,
                ["p2", "p3", ..., "p6"].
        """
        # Reverse feature maps into top-down order (from low to high resolution)
        bottom_up_features = self.bottom_up(x)
        features = [bottom_up_features[f] for f in self.in_features]

        lateral_features, skip_features = self.before_bifpn(features)

        features, _ = self.bifpn((lateral_features, skip_features))
        assert len(self._out_features) == len(features)
        return dict(zip(self._out_features, features))


def _assert_strides_are_log2_contiguous(strides):
    """
    Assert that each stride is 2x times its preceding stride, i.e. "contiguous in log2".
    """
    for i, stride in enumerate(strides[1:], 1):
        assert stride == 2 * strides[i - 1], \
            f"Strides {stride} {strides[i - 1]} are not log2 contiguous"


class ResampleFeature(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, norm):
        super().__init__()
        self.conv = Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding_mode="static_same")
        self.norm = build_norm_layer(norm, out_channels)
        self.resample = MaxPool2d(kernel_size=3, stride=2, padding_mode="static_same")

        weight_init.c2_xavier_fill(self.conv)

    def forward(self, x):
        return self.resample(self.norm(self.conv(x)))


class LastLevelP6P7(nn.Module):
    """
    This module is used in RetinaNet to generate extra layers, P6 and P7 from
    C5 feature.
    """

    def __init__(self, in_channels, out_channels, norm=''):
        super().__init__()
        self.num_levels = 2
        self.p6 = ResampleFeature(in_channels, out_channels, 1, norm=norm)
        self.p7 = MaxPool2d(kernel_size=3, stride=2, padding_mode="static_same")
        # ResampleFeature(out_channels, out_channels, 1, norm=norm)

    def forward(self, p5):
        p6 = self.p6(p5)
        p7 = self.p7(p6)
        return [p6, p7]



@BACKBONE_REGISTRY.register()
def build_fcos_resnet_bifpn_backbone(cfg, input_shape: ShapeSpec):
    """
    Args:
        cfg: a detectron2 CfgNode

    Returns:
        backbone (Backbone): backbone module, must be a subclass of :class:`Backbone`.
    """
    if cfg.MODEL.MOBILENET:
        bottom_up = build_mnv2_backbone(cfg, input_shape)
    else:
        bottom_up = build_resnet_backbone(cfg, input_shape)
    in_features = cfg.MODEL.FPN.IN_FEATURES
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    top_levels = cfg.MODEL.FCOS.TOP_LEVELS
    in_channels_top = out_channels
    top_block = None
    if top_levels == 2:
        top_block = LastLevelP6P7(in_channels_top, out_channels, cfg.MODEL.FPN.NORM)
    elif top_levels == 1:
        top_block = LastLevelP6P7(in_channels_top, out_channels, cfg.MODEL.FPN.NORM)
    elif top_levels == 0:
        top_block = None
    backbone = BiFPN(
        bottom_up=bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        fpn_repeat=3,
        norm=cfg.MODEL.FPN.NORM,
        top_block=top_block,
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
    return backbone