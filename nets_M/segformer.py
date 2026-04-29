# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from nets_M.backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5, DetailHead


class MLP(nn.Module):
    """
    Linear Embedding
    """

    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x


class ConvModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=0, g=1, act=True):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act = (
            nn.ReLU()
            if act is True
            else (act if isinstance(act, nn.Module) else nn.Identity())
        )

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))


class AttentionBlock(nn.Module):
    def __init__(self, in_size, out_size):
        super(AttentionBlock, self).__init__()
        self.Wx = nn.Sequential(
            nn.Conv2d(out_size, out_size, kernel_size=1), nn.BatchNorm2d(out_size)
        )
        self.up = nn.ConvTranspose2d(
            in_size, out_size, kernel_size=2, stride=2, padding=1
        )
        self.Wg = nn.Sequential(
            nn.Conv2d(out_size, out_size, kernel_size=1), nn.BatchNorm2d(out_size)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(out_size, 1, kernel_size=1), nn.BatchNorm2d(1), nn.Sigmoid()
        )

    def forward(self, inputs1, inputs2):
        # apply the Wx to the skip connection
        x1 = self.Wx(inputs1)
        # after applying Wg to the input, upsample to the size of the skip connection
        # g1 = nn.functional.interpolate(self.Wg(inputs2), x1.shape[2:], mode ='bilinear', align_corners = False)
        g1 = self.up(inputs2)
        diff_y = x1.size()[2] - g1.size()[2]
        diff_x = x1.size()[3] - g1.size()[3]

        g1 = F.pad(
            g1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2]
        )
        g1 = self.Wg(g1)

        out = self.psi(nn.ReLU()(x1 + g1))
        return out * inputs1


class SegFormerHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """

    def __init__(
        self,
        num_classes=20,
        in_channels=[32, 64, 160, 256],
        embedding_dim=768,
        dropout_ratio=0.1,
        detail_classes=2,
        scene_classes=4,
    ):
        super(SegFormerHead, self).__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = ConvModule(
            c1=embedding_dim * 4,
            c2=embedding_dim,
            k=1,
        )
        self.norm = nn.LayerNorm(c4_in_channels)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.detail_conv = nn.Conv2d(c4_in_channels, c4_in_channels * 2, kernel_size=3)
        self.scene_conv = nn.Conv2d(embedding_dim, embedding_dim // 2, kernel_size=3)
        self.detail_head = nn.Linear(c4_in_channels * 2, detail_classes)
        self.scene_head = nn.Linear(embedding_dim // 2, scene_classes)
        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.attention3 = AttentionBlock(in_size=512, out_size=320)
        self.attention2 = AttentionBlock(in_size=320, out_size=128)
        self.attention1 = AttentionBlock(in_size=128, out_size=64)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape
        c3 = self.attention3(c3, c4)
        c2 = self.attention2(c2, c3)
        c1 = self.attention1(c1, c2)

        _c4 = (
            self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        )
        _c4 = F.interpolate(
            _c4, size=c1.size()[2:], mode="bilinear", align_corners=False
        )

        _c3 = (
            self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        )
        _c3 = F.interpolate(
            _c3, size=c1.size()[2:], mode="bilinear", align_corners=False
        )

        _c2 = (
            self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        )
        _c2 = F.interpolate(
            _c2, size=c1.size()[2:], mode="bilinear", align_corners=False
        )

        _c1 = (
            self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])
        )

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        x = self.dropout(_c)
        x = self.linear_pred(x)

        scene = self.scene_conv(_c)
        scene = self.avgpool(scene.view(n, 384, -1))
        scene = torch.flatten(scene, 1)
        scene = self.scene_head(scene)

        return x, c1, c2, scene


class Deatil_Head(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """

    def __init__(
        self,
        num_classes=20,
        in_channels=[32, 64, 160, 256],
        embedding_dim=768,
        dropout_ratio=0.1,
        detail_classes=2,
        scene_classes=4,
    ):
        super(Deatil_Head, self).__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = ConvModule(
            c1=embedding_dim * 4,
            c2=embedding_dim,
            k=1,
        )
        self.norm = nn.LayerNorm(c4_in_channels)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.detail_conv = nn.Conv2d(c4_in_channels, c4_in_channels * 2, kernel_size=3)
        self.scene_conv = nn.Conv2d(embedding_dim, embedding_dim // 2, kernel_size=3)
        self.detail_head = nn.Linear(c4_in_channels * 2, detail_classes)
        self.scene_head = nn.Linear(embedding_dim // 2, scene_classes)
        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.attention3 = AttentionBlock(in_size=512, out_size=320)
        self.attention2 = AttentionBlock(in_size=320, out_size=128)
        self.attention1 = AttentionBlock(in_size=128, out_size=64)

    def forward(self, c1, c2, c3, c4):

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape
        c3 = self.attention3(c3, c4)
        c2 = self.attention2(c2, c3)
        c1 = self.attention1(c1, c2)

        _c4 = (
            self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        )
        _c4 = F.interpolate(
            _c4, size=c1.size()[2:], mode="bilinear", align_corners=False
        )

        _c3 = (
            self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        )
        _c3 = F.interpolate(
            _c3, size=c1.size()[2:], mode="bilinear", align_corners=False
        )

        _c2 = (
            self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        )
        _c2 = F.interpolate(
            _c2, size=c1.size()[2:], mode="bilinear", align_corners=False
        )

        _c1 = (
            self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])
        )

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        return _c


class SegFormer(nn.Module):
    def __init__(
        self,
        num_classes=21,
        phi="b0",
        pretrained=False,
        detail_classes=2,
        c4_in_channels=512,
        embedding_dim=768,
    ):
        super(SegFormer, self).__init__()
        self.in_channels = {
            "b0": [32, 64, 160, 256],
            "b1": [64, 128, 320, 512],
            "b2": [64, 128, 320, 512],
            "b3": [64, 128, 320, 512],
            "b4": [64, 128, 320, 512],
            "b5": [64, 128, 320, 512],
        }[phi]
        self.backbone = {
            "b0": mit_b0,
            "b1": mit_b1,
            "b2": mit_b2,
            "b3": mit_b3,
            "b4": mit_b4,
            "b5": mit_b5,
        }[phi](pretrained)
        self.embedding_dim = {
            "b0": 256,
            "b1": 256,
            "b2": 768,
            "b3": 768,
            "b4": 768,
            "b5": 768,
        }[phi]
        self.decode_head = SegFormerHead(
            num_classes,
            self.in_channels,
            self.embedding_dim,
            detail_classes=2,
            scene_classes=4,
        )
        self.detail_spp = Deatil_Head(
            num_classes,
            self.in_channels,
            self.embedding_dim,
            detail_classes=2,
            scene_classes=4,
        )
        self.decode_detail = DetailHead(
            num_classes=1000,
            embed_dims=[64, 128, 320, 512],
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[4, 4, 4, 4],
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            depths=[3, 4, 6, 3],
            sr_ratios=[8, 4, 2, 1],
        )

        self.detail_conv = nn.Conv2d(embedding_dim, embedding_dim // 2, kernel_size=3)
        self.detail_head = nn.Linear(embedding_dim // 2, detail_classes)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def forward(self, inputs):
        H, W = inputs.size(2), inputs.size(3)
        x = self.backbone.forward(inputs)
        x, c1, c2, scene = self.decode_head.forward(x)
        detail_3, detail_4 = self.decode_detail(c2)
        detail = self.detail_spp(c1, c2, detail_3, detail_4)
        n, _, h, w = detail.shape
        detail = self.detail_conv(detail)
        detail = self.avgpool(detail.view(n, 384, -1))
        detail = torch.flatten(detail, 1)
        detail = self.detail_head(detail)
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=True)
        return x, detail, scene
