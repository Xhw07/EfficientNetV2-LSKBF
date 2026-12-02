from collections import OrderedDict
from functools import partial
from typing import Callable, Optional
import torch.nn.functional as F
import torch
import torch.nn as nn
from torch import Tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.3):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class ConvBNAct(nn.Module):
    def __init__(self,
                 in_planes: int,
                 out_planes: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 groups: int = 1,
                 norm_layer: Optional[Callable[..., nn.Module]] = None,
                 activation_layer: Optional[Callable[..., nn.Module]] = None):
        super(ConvBNAct, self).__init__()

        padding = (kernel_size - 1) // 2
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if activation_layer is None:
            activation_layer = nn.SiLU

        self.conv = nn.Conv2d(in_channels=in_planes,
                              out_channels=out_planes,
                              kernel_size=kernel_size,
                              stride=stride,
                              padding=padding,
                              groups=groups,
                              bias=False)

        self.bn = norm_layer(out_planes)
        self.act = activation_layer()

    def forward(self, x):
        result = self.conv(x)
        result = self.bn(result)
        result = self.act(result)
        return result


class DualStem(nn.Module):
    """Dual-branch shallow stem.

    The original 3x3 branch keeps its layer names (``stem.conv`` / ``stem.bn``)
    and shape so that ImageNet pretrained weights still match. A parallel
    5x5 depthwise-separable branch is added to capture large-scale low-level
    textures (brush strokes and color blocks) in artwork images. The final
    1x1 projection of the new branch is zero-initialized, so the model starts
    exactly as the original single-branch stem. Both branches produce the
    same spatial size and are summed element-wise.
    """

    def __init__(self,
                 in_planes: int,
                 out_planes: int,
                 norm_layer: Optional[Callable[..., nn.Module]] = None):
        super(DualStem, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        # Original branch: names and shapes unchanged for pretrained loading.
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=3,
                              stride=2, padding=1, bias=False)
        self.bn = norm_layer(out_planes)
        self.act = nn.SiLU()

        # New branch: 5x5 depthwise conv + 1x1 projection.
        self.aux_dw = nn.Conv2d(in_planes, in_planes, kernel_size=5,
                                stride=2, padding=2, groups=in_planes, bias=False)
        self.aux_bn = norm_layer(in_planes)
        self.aux_act = nn.SiLU()
        self.aux_pw = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        main = self.act(self.bn(self.conv(x)))
        aux = self.aux_act(self.aux_bn(self.aux_dw(x)))
        aux = self.aux_pw(aux)
        return main + aux


class SqueezeExcite(nn.Module):
    def __init__(self,
                 input_c: int,
                 expand_c: int,
                 se_ratio: float = 0.25):
        super(SqueezeExcite, self).__init__()
        squeeze_c = int(input_c * se_ratio)
        self.conv_reduce = nn.Conv2d(expand_c, squeeze_c, 1)
        self.act1 = nn.SiLU()
        self.conv_expand = nn.Conv2d(squeeze_c, expand_c, 1)
        self.act2 = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        scale = x.mean((2, 3), keepdim=True)
        scale = self.conv_reduce(scale)
        scale = self.act1(scale)
        scale = self.conv_expand(scale)
        scale = self.act2(scale)
        return scale * x


class MBConv(nn.Module):
    def __init__(self,
                 kernel_size: int,
                 input_c: int,
                 out_c: int,
                 expand_ratio: int,
                 stride: int,
                 se_ratio: float,
                 drop_rate: float,
                 norm_layer: Callable[..., nn.Module]):
        super(MBConv, self).__init__()

        if stride not in [1, 2]:
            raise ValueError("illegal stride value.")

        self.has_shortcut = (stride == 1 and input_c == out_c)
        activation_layer = nn.SiLU
        expanded_c = input_c * expand_ratio

        assert expand_ratio != 1
        self.expand_conv = ConvBNAct(input_c,
                                     expanded_c,
                                     kernel_size=1,
                                     norm_layer=norm_layer,
                                     activation_layer=activation_layer)

        self.dwconv = ConvBNAct(expanded_c,
                                expanded_c,
                                kernel_size=kernel_size,
                                stride=stride,
                                groups=expanded_c,
                                norm_layer=norm_layer,
                                activation_layer=activation_layer)

        self.se = SqueezeExcite(input_c, expanded_c, se_ratio) if se_ratio > 0 else nn.Identity()

        self.project_conv = ConvBNAct(expanded_c,
                                      out_planes=out_c,
                                      kernel_size=1,
                                      norm_layer=norm_layer,
                                      activation_layer=nn.Identity)

        self.out_channels = out_c
        self.drop_rate = drop_rate
        if self.has_shortcut and drop_rate > 0:
            self.dropout = DropPath(drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        result = self.expand_conv(x)
        result = self.dwconv(result)
        result = self.se(result)
        result = self.project_conv(result)

        if self.has_shortcut:
            if self.drop_rate > 0:
                result = self.dropout(result)
            result += x

        return result


class FusedMBConv(nn.Module):
    def __init__(self,
                 kernel_size: int,
                 input_c: int,
                 out_c: int,
                 expand_ratio: int,
                 stride: int,
                 se_ratio: float,
                 drop_rate: float,
                 norm_layer: Callable[..., nn.Module]):
        super(FusedMBConv, self).__init__()

        assert stride in [1, 2]
        assert se_ratio == 0

        self.has_shortcut = stride == 1 and input_c == out_c
        self.drop_rate = drop_rate
        self.has_expansion = expand_ratio != 1
        activation_layer = nn.SiLU
        expanded_c = input_c * expand_ratio

        if self.has_expansion:
            self.expand_conv = ConvBNAct(input_c,
                                         expanded_c,
                                         kernel_size=kernel_size,
                                         stride=stride,
                                         norm_layer=norm_layer,
                                         activation_layer=activation_layer)

            self.project_conv = ConvBNAct(expanded_c,
                                          out_c,
                                          kernel_size=1,
                                          norm_layer=norm_layer,
                                          activation_layer=nn.Identity)
        else:
            self.project_conv = ConvBNAct(input_c,
                                          out_c,
                                          kernel_size=kernel_size,
                                          stride=stride,
                                          norm_layer=norm_layer,
                                          activation_layer=activation_layer)

        self.out_channels = out_c
        self.drop_rate = drop_rate
        if self.has_shortcut and drop_rate > 0:
            self.dropout = DropPath(drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        if self.has_expansion:
            result = self.expand_conv(x)
            result = self.project_conv(result)
        else:
            result = self.project_conv(x)

        if self.has_shortcut:
            if self.drop_rate > 0:
                result = self.dropout(result)
            result += x

        return result


class LSKblock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        residual = x
        scale_factor = 0.1

        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)

        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)

        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)

        sig = torch.clamp(self.conv_squeeze(agg), -20, 20).sigmoid()

        weighted1 = attn1 * torch.clamp(sig[:, 0:1], 0, 1)
        weighted2 = attn2 * torch.clamp(sig[:, 1:2], 0, 1)
        attn = weighted1 + weighted2

        attn = torch.clamp(attn * scale_factor, -10, 10)
        attn = self.conv(attn)

        return residual + torch.tanh(attn) * scale_factor


# 简化的BiFPN模块（修复尺寸问题）
class BiFPN(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        """
        简化的BiFPN模块，避免复杂的尺寸匹配问题
        """
        super(BiFPN, self).__init__()
        self.out_channels = out_channels

        # 输入投影层
        self.conv_p3 = nn.Conv2d(in_channels_list[0], out_channels, 1)
        self.conv_p4 = nn.Conv2d(in_channels_list[1], out_channels, 1)
        self.conv_p5 = nn.Conv2d(in_channels_list[2], out_channels, 1)

        # 特征融合后的卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, inputs):
        """
        简化的特征融合：将所有特征上采样到相同尺寸后拼接
        """
        p3 = self.conv_p3(inputs[0])  # 最高分辨率
        p4 = self.conv_p4(inputs[1])  # 中等分辨率
        p5 = self.conv_p5(inputs[2])  # 最低分辨率

        # 将p4和p5上采样到p3的尺寸
        target_size = p3.shape[2:]
        p4_up = F.interpolate(p4, size=target_size, mode='bilinear', align_corners=False)
        p5_up = F.interpolate(p5, size=target_size, mode='bilinear', align_corners=False)

        # 拼接所有特征
        fused = torch.cat([p3, p4_up, p5_up], dim=1)

        # 融合卷积
        output = self.fusion_conv(fused)

        return output


class EfficientNetV2(nn.Module):
    def __init__(self,
                 model_cnf: list,
                 num_classes: int = 1000,
                 num_features: int = 1280,
                 dropout_rate: float = 0.2,
                 drop_connect_rate: float = 0.2,
                 use_lsk: bool = True,
                 use_bifpn: bool = True,  # 添加use_bifpn参数
                 use_dual_stem: bool = True):  # 新增：双分支浅层 Stem
        super(EfficientNetV2, self).__init__()
        self.use_lsk = use_lsk
        self.use_bifpn = use_bifpn
        self.use_dual_stem = use_dual_stem

        for cnf in model_cnf:
            assert len(cnf) == 8

        norm_layer = partial(nn.BatchNorm2d, eps=1e-3, momentum=0.1)

        stem_filter_num = model_cnf[0][4]
        if use_dual_stem:
            self.stem = DualStem(3, stem_filter_num, norm_layer=norm_layer)
        else:
            # 消融/基线模式：与原始 EfficientNetV2-S 的 stem 完全一致
            self.stem = ConvBNAct(3,
                                  stem_filter_num,
                                  kernel_size=3,
                                  stride=2,
                                  norm_layer=norm_layer)

        total_blocks = sum([i[0] for i in model_cnf])
        block_id = 0
        blocks = []

        # 存储中间特征用于BiFPN
        self.feature_indices = []  # 记录需要收集特征的block索引
        self.stage_outputs = []

        # 计算每个stage的block数量
        stage_blocks = []
        current_idx = 0
        for cnf in model_cnf:
            repeats = cnf[0]
            stage_blocks.append((current_idx, current_idx + repeats - 1))
            current_idx += repeats

        print(f"Stage blocks: {stage_blocks}")

        # 选择第3、4、5个stage的最后一个block作为特征收集点
        self.feature_indices = [
            stage_blocks[2][1],  # 第3个stage的最后一个block
            stage_blocks[3][1],  # 第4个stage的最后一个block
            stage_blocks[4][1]  # 第5个stage的最后一个block
        ]

        for stage_idx, cnf in enumerate(model_cnf):
            repeats = cnf[0]
            op = FusedMBConv if cnf[-2] == 0 else MBConv
            for i in range(repeats):
                blocks.append(op(kernel_size=cnf[1],
                                 input_c=cnf[4] if i == 0 else cnf[5],
                                 out_c=cnf[5],
                                 expand_ratio=cnf[3],
                                 stride=cnf[2] if i == 0 else 1,
                                 se_ratio=cnf[-1],
                                 drop_rate=drop_connect_rate * block_id / total_blocks,
                                 norm_layer=norm_layer))

                if self.use_lsk and cnf[-2] == 1:
                    blocks.append(LSKblock(cnf[5]))
                block_id += 1

            # 记录每个stage最后的输出通道数
            self.stage_outputs.append(cnf[5])

        self.blocks = nn.Sequential(*blocks)

        # 添加BiFPN
        if self.use_bifpn:
            # 选择最后3个stage的特征进行融合（P3, P4, P5）
            bifpn_input_channels = [
                self.stage_outputs[2],  # P3: 第3个stage, 64 channels
                self.stage_outputs[3],  # P4: 第4个stage, 128 channels
                self.stage_outputs[4]  # P5: 第5个stage, 160 channels
            ]
            self.bifpn = BiFPN(bifpn_input_channels, num_features)
            print(f"✅ BiFPN启用 - 输入通道: {bifpn_input_channels}, 输出通道: {num_features}")
            print(f"✅ 特征收集点: {self.feature_indices}")
        else:
            self.bifpn = None
            print("❌ BiFPN未启用")

        head_input_c = num_features if self.use_bifpn else model_cnf[-1][-3]
        head = OrderedDict()

        # 如果使用BiFPN，输入通道已经是num_features，不需要project_conv
        if not self.use_bifpn:
            head.update({"project_conv": ConvBNAct(head_input_c,
                                                   num_features,
                                                   kernel_size=1,
                                                   norm_layer=norm_layer)})

        head.update({"avgpool": nn.AdaptiveAvgPool2d(1)})
        head.update({"flatten": nn.Flatten()})

        if dropout_rate > 0:
            head.update({"dropout": nn.Dropout(p=dropout_rate, inplace=True)})
        head.update({"classifier": nn.Linear(num_features, num_classes)})

        self.head = nn.Sequential(head)

        # 初始权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

        # 必须放在上面的全局初始化之后，否则 kaiming 会覆盖零初始化。
        # 新旁路初始贡献为 0，训练起点与原单分支 stem 完全等价。
        if self.use_dual_stem:
            nn.init.zeros_(self.stem.aux_pw.weight)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)

        # 前向传播并收集特征
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            # 收集特定stage的特征用于BiFPN
            if self.use_bifpn and i in self.feature_indices:
                features.append(x)

        if self.use_bifpn and len(features) >= 3:
            # 使用BiFPN融合多尺度特征
            x = self.bifpn(features[:3])  # 直接使用融合后的特征
        elif self.use_bifpn:
            # 如果BiFPN失败，回退到原始路径
            print(f"⚠️ BiFPN失败，使用原始路径。收集到的特征: {len(features)}")
            # 继续使用最后一个特征x

        x = self.head(x)
        return x


def efficientnetv2_s(num_classes: int = 1000, use_lsk: bool = True,
                     use_bifpn: bool = True, use_dual_stem: bool = True):
    """
    EfficientNetV2 with BiFPN support and an optional dual-branch stem.
    https://arxiv.org/abs/2104.00298
    """
    # repeat, kernel, stride, expansion, in_c, out_c, operator, se_ratio
    model_config = [[2, 3, 1, 1, 24, 24, 0, 0],
                    [4, 3, 2, 4, 24, 48, 0, 0],
                    [4, 3, 2, 4, 48, 64, 0, 0],
                    [6, 3, 2, 4, 64, 128, 1, 0.25],
                    [9, 3, 1, 6, 128, 160, 1, 0.25],
                    [15, 3, 2, 6, 160, 256, 1, 0.25]]

    model = EfficientNetV2(model_cnf=model_config,
                           num_classes=num_classes,
                           dropout_rate=0.35,
                           use_lsk=use_lsk,
                           use_bifpn=use_bifpn,
                           use_dual_stem=use_dual_stem)
    return model


def efficientnetv2_m(num_classes: int = 1000, use_lsk: bool = True,
                     use_bifpn: bool = True, use_dual_stem: bool = True):
    """
    EfficientNetV2 Medium with BiFPN support and an optional dual-branch stem.
    """
    model_config = [[3, 3, 1, 1, 24, 24, 0, 0],
                    [5, 3, 2, 4, 24, 48, 0, 0],
                    [5, 3, 2, 4, 48, 80, 0, 0],
                    [7, 3, 2, 4, 80, 160, 1, 0.25],
                    [14, 3, 1, 6, 160, 176, 1, 0.25],
                    [18, 3, 2, 6, 176, 304, 1, 0.25],
                    [5, 3, 1, 6, 304, 512, 1, 0.25]]

    model = EfficientNetV2(model_cnf=model_config,
                           num_classes=num_classes,
                           dropout_rate=0.3,
                           use_lsk=use_lsk,
                           use_bifpn=use_bifpn,
                           use_dual_stem=use_dual_stem)
    return model


def efficientnetv2_l(num_classes: int = 1000, use_lsk: bool = True,
                     use_bifpn: bool = True, use_dual_stem: bool = True):
    """
    EfficientNetV2 Large with BiFPN support and an optional dual-branch stem.
    """
    model_config = [[4, 3, 1, 1, 32, 32, 0, 0],
                    [7, 3, 2, 4, 32, 64, 0, 0],
                    [7, 3, 2, 4, 64, 96, 0, 0],
                    [10, 3, 2, 4, 96, 192, 1, 0.25],
                    [19, 3, 1, 6, 192, 224, 1, 0.25],
                    [25, 3, 2, 6, 224, 384, 1, 0.25],
                    [7, 3, 1, 6, 384, 640, 1, 0.25]]

    model = EfficientNetV2(model_cnf=model_config,
                           num_classes=num_classes,
                           dropout_rate=0.4,
                           use_lsk=use_lsk,
                           use_bifpn=use_bifpn,
                           use_dual_stem=use_dual_stem)
    return model