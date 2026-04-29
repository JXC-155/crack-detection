# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5
from nets_H_HH.dht import DHT_Layer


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

        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape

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

        return x


class HoughFormerHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """

    def __init__(
        self,
        in_channels=[32, 64, 160, 256],
        embedding_dim=768,
        numAngle=100,
        numRho=100,
    ):
        super(HoughFormerHead, self).__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.smooth1 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)

        self.dht_detector1 = DHT_Layer(256, 128, numAngle=numAngle, numRho=numRho)
        self.dht_detector2 = DHT_Layer(256, 128, numAngle=numAngle, numRho=numRho // 2)
        self.dht_detector3 = DHT_Layer(256, 128, numAngle=numAngle, numRho=numRho // 4)
        self.dht_detector4 = DHT_Layer(256, 128, numAngle=numAngle, numRho=numRho // 4)

        self.last_conv = nn.Sequential(nn.Conv2d(512, 1, 1))

        self.numAngle = numAngle
        self.numRho = numRho

    def upsample_cat(self, p1, p2, p3, p4):
        p1 = nn.functional.interpolate(
            p1, size=(self.numAngle, self.numRho), mode="bilinear", align_corners=False
        )
        p2 = nn.functional.interpolate(
            p2, size=(self.numAngle, self.numRho), mode="bilinear", align_corners=False
        )
        p3 = nn.functional.interpolate(
            p3, size=(self.numAngle, self.numRho), mode="bilinear", align_corners=False
        )
        p4 = nn.functional.interpolate(
            p4, size=(self.numAngle, self.numRho), mode="bilinear", align_corners=False
        )
        return torch.cat([p1, p2, p3, p4], dim=1)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape

        _c4 = (
            self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        )

        _c3 = (
            self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        )

        _c2 = (
            self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        )

        _c1 = (
            self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])
        )

        p4 = nn.functional.interpolate(
            _c4, size=_c3.size()[2:], mode="bilinear", align_corners=False
        )
        p3 = (
            nn.functional.interpolate(
                _c4, size=_c3.size()[2:], mode="bilinear", align_corners=False
            )
            + _c3
        )
        p2 = (
            nn.functional.interpolate(
                p3, size=_c2.size()[2:], mode="bilinear", align_corners=False
            )
            + _c2
        )
        p1 = (
            nn.functional.interpolate(
                p2, size=_c1.size()[2:], mode="bilinear", align_corners=False
            )
            + _c1
        )

        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        p2 = self.smooth2(p2)
        p1 = self.smooth1(p1)

        p1 = self.dht_detector1(p1)
        p2 = self.dht_detector2(p2)
        p3 = self.dht_detector3(p3)
        p4 = self.dht_detector4(p4)

        cat = self.upsample_cat(p1, p2, p3, p4)
        logist = self.last_conv(cat)
        return logist


class HoughFormer(nn.Module):
    def __init__(
        self, num_classes, numAngle=100, numRho=100, phi="b0", pretrained=False
    ):
        super(HoughFormer, self).__init__()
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
            num_classes, self.in_channels, self.embedding_dim
        )
        self.hough_head = HoughFormerHead(
            self.in_channels, self.embedding_dim, numAngle, numRho
        )

    def forward(self, inputs):
        H, W = inputs.size(2), inputs.size(3)
        x = self.backbone.forward(inputs)
        x0 = self.decode_head(x)
        x0 = F.interpolate(x0, size=(H, W), mode="bilinear", align_corners=True)
        x1 = self.hough_head.forward(x)
        return x0, x1
