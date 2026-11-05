import torch
import torch.nn as nn
import torch.nn.functional as F
from e2cnn import gspaces
from e2cnn import nn as e2nn


class E2BasicBlock(nn.Module):
    """Basic SO(2)-equivariant convolutional block: R2Conv -> InnerBatchNorm -> ReLU."""

    def __init__(self, in_type, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.in_type = in_type
        self.r2_act = in_type.gspace
        out_type = e2nn.FieldType(self.r2_act, out_channels * [self.r2_act.regular_repr])

        self.block = e2nn.SequentialModule(
            e2nn.R2Conv(
                in_type,
                out_type,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            e2nn.InnerBatchNorm(out_type),
            e2nn.ReLU(out_type, inplace=True),
        )
        self.out_type = out_type

    def forward(self, x):
        return self.block(x)


class E2BottleneckBlock(nn.Module):
    """SO(2)-equivariant bottleneck block (1x1 -> 3x3 -> 1x1) used in the small model."""

    def __init__(self, in_type, bottleneck_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.in_type = in_type
        self.r2_act = in_type.gspace

        bottleneck_type = e2nn.FieldType(self.r2_act, bottleneck_channels * [self.r2_act.regular_repr])
        out_type = e2nn.FieldType(self.r2_act, out_channels * [self.r2_act.regular_repr])

        self.block = e2nn.SequentialModule(
            e2nn.R2Conv(in_type, bottleneck_type, kernel_size=1, stride=stride, padding=0, bias=False),
            e2nn.InnerBatchNorm(bottleneck_type),
            e2nn.ReLU(bottleneck_type, inplace=True),
            e2nn.R2Conv(
                bottleneck_type,
                bottleneck_type,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                bias=False,
            ),
            e2nn.InnerBatchNorm(bottleneck_type),
            e2nn.ReLU(bottleneck_type, inplace=True),
            e2nn.R2Conv(bottleneck_type, out_type, kernel_size=1, stride=1, padding=0, bias=False),
            e2nn.InnerBatchNorm(out_type),
            e2nn.ReLU(out_type, inplace=True),
        )
        self.out_type = out_type

    def forward(self, x):
        return self.block(x)


class E2CNNBackbone(nn.Module):
    """
    SO(2)-equivariant feature pyramid backbone supporting three model scales:
      - 'l': Large model
      - 'm': Medium model
      - 's': Small model (with bottleneck blocks)
    """

    def __init__(self, in_channels=1, N=4, m_size="l"):
        super().__init__()
        self.m_size = m_size
        self.r2_act = gspaces.Rot2dOnR2(N)
        in_type = e2nn.FieldType(self.r2_act, in_channels * [self.r2_act.trivial_repr])

        if self.m_size == "l":
            # Stage 1
            self.block1 = E2BasicBlock(in_type, 8)
            self.block2 = E2BasicBlock(self.block1.out_type, 16)
            self.pool1 = e2nn.PointwiseAvgPoolAntialiased(self.block2.out_type, sigma=0.6, stride=2)

            # Stage 2
            self.block3 = E2BasicBlock(self.pool1.out_type, 32)
            self.block4 = E2BasicBlock(self.block3.out_type, 32)
            self.pool2 = e2nn.PointwiseAvgPoolAntialiased(self.block4.out_type, sigma=0.6, stride=2)

            # Stage 3
            self.block5 = E2BasicBlock(self.pool2.out_type, 64)
            self.block6 = E2BasicBlock(self.block5.out_type, 64)
            self.pool3 = e2nn.PointwiseAvgPoolAntialiased(self.block6.out_type, sigma=0.6, stride=2)

            # Stage 4
            self.block7 = E2BasicBlock(self.pool3.out_type, 64)
            self.block8 = E2BasicBlock(self.block7.out_type, 64)
            self.pool4 = e2nn.PointwiseAvgPoolAntialiased(self.block8.out_type, sigma=0.6, stride=2)

            # Stage 5
            self.block9 = E2BasicBlock(self.pool4.out_type, 128)
            self.block10 = E2BasicBlock(self.block9.out_type, 64)

            self.out_type = self.block10.out_type

        elif self.m_size == "m":
            # Stage 1
            self.block1_1 = E2BasicBlock(in_type, 1)
            self.block1_2 = E2BasicBlock(self.block1_1.out_type, 2)
            self.block1_3 = E2BasicBlock(self.block1_2.out_type, 2)
            self.block1_4 = E2BasicBlock(self.block1_3.out_type, 6)
            self.pool1 = e2nn.PointwiseAvgPoolAntialiased(self.block1_4.out_type, sigma=0.6, stride=2)

            # Stage 2
            self.block2_1 = E2BasicBlock(self.pool1.out_type, 6)
            self.block2_2 = E2BasicBlock(self.block2_1.out_type, 6)
            self.pool2 = e2nn.PointwiseAvgPoolAntialiased(self.block2_2.out_type, sigma=0.6, stride=2)

            # Stage 3
            self.block3_1 = E2BasicBlock(self.pool2.out_type, 16)
            self.block3_2 = E2BasicBlock(self.block3_1.out_type, 32)
            self.block3_3 = E2BasicBlock(self.block3_2.out_type, 64)
            self.pool3 = e2nn.PointwiseAvgPoolAntialiased(self.block3_3.out_type, sigma=0.6, stride=2)

            # Stage 4
            self.block4_1 = E2BasicBlock(self.pool3.out_type, 16)
            self.block4_2 = E2BasicBlock(self.block4_1.out_type, 32)
            self.block4_3 = E2BasicBlock(self.block4_2.out_type, 64)
            self.pool4 = e2nn.PointwiseAvgPoolAntialiased(self.block4_3.out_type, sigma=0.6, stride=2)

            # Stage 5
            self.block5_1 = E2BasicBlock(self.pool4.out_type, 32)
            self.block5_2 = E2BasicBlock(self.block5_1.out_type, 32)
            self.block5_3 = E2BasicBlock(self.block5_2.out_type, 32)
            self.block5_4 = E2BasicBlock(self.block5_3.out_type, 64)

            self.out_type = self.block5_4.out_type

        elif self.m_size == "s":
            # Stage 1
            self.block1_1 = E2BasicBlock(in_type, 2)
            self.block1_2 = E2BasicBlock(self.block1_1.out_type, 4)
            self.pool1 = e2nn.PointwiseAvgPoolAntialiased(self.block1_2.out_type, sigma=0.6, stride=2)

            # Stage 2
            self.block2_1 = E2BasicBlock(self.pool1.out_type, 4)
            self.block2_2 = E2BasicBlock(self.block2_1.out_type, 8)
            self.pool2 = e2nn.PointwiseAvgPoolAntialiased(self.block2_2.out_type, sigma=0.6, stride=2)

            # Stage 3
            self.block3_1 = E2BottleneckBlock(self.pool2.out_type, 16, 64)
            self.pool3 = e2nn.PointwiseAvgPoolAntialiased(self.block3_1.out_type, sigma=0.6, stride=2)

            # Stage 4
            self.block4_1 = E2BottleneckBlock(self.pool3.out_type, 16, 64)
            self.pool4 = e2nn.PointwiseAvgPoolAntialiased(self.block4_1.out_type, sigma=0.6, stride=2)

            # Stage 5
            self.block5_1 = E2BottleneckBlock(self.pool4.out_type, 16, 64)

            self.out_type = self.block5_1.out_type
        else:
            raise ValueError(f"Unsupported model size '{self.m_size}'. Choose from 'l', 'm', 's'.")

    def forward(self, x):
        if self.m_size == "l":
            x1 = self.pool1(self.block2(self.block1(x)))
            x2 = self.pool2(self.block4(self.block3(x1)))
            x3 = self.pool3(self.block6(self.block5(x2)))
            x4 = self.pool4(self.block8(self.block7(x3)))
            x5 = self.block10(self.block9(x4))
        elif self.m_size == "m":
            x1 = self.pool1(self.block1_4(self.block1_3(self.block1_2(self.block1_1(x)))))
            x2 = self.pool2(self.block2_2(self.block2_1(x1)))
            x3 = self.pool3(self.block3_3(self.block3_2(self.block3_1(x2))))
            x4 = self.pool4(self.block4_3(self.block4_2(self.block4_1(x3))))
            x5 = self.block5_4(self.block5_3(self.block5_2(self.block5_1(x4))))
        else:
            x1 = self.pool1(self.block1_2(self.block1_1(x)))
            x2 = self.pool2(self.block2_2(self.block2_1(x1)))
            x3 = self.pool3(self.block3_1(x2))
            x4 = self.pool4(self.block4_1(x3))
            x5 = self.block5_1(x4)

        # Symmetry-preserving multi-scale feature fusion (tune branch)
        x3_t, x4_t, x5_t = x3.tensor, x4.tensor, x5.tensor
        B, C_total, H3, W3 = x3_t.shape
        N = self.out_type.fibergroup.order()
        C = C_total // N

        x3_r = x3_t.view(B, C, N, H3, W3)
        x4_r = x4_t.view(B, C, N, x4_t.shape[-2], x4_t.shape[-1])
        x5_r = x5_t.view(B, C, N, x5_t.shape[-2], x5_t.shape[-1])

        x4_upsampled = F.interpolate(
            x4_r.view(B * C, N, x4_r.shape[-2], x4_r.shape[-1]),
            size=(H3, W3),
            mode="bilinear",
            align_corners=False,
        ).view(B, C, N, H3, W3)

        x5_upsampled = F.interpolate(
            x5_r.view(B * C, N, x5_r.shape[-2], x5_r.shape[-1]),
            size=(H3, W3),
            mode="bilinear",
            align_corners=False,
        ).view(B, C, N, H3, W3)

        x_fused = (x3_r + x4_upsampled + x5_upsampled).view(B, C_total, H3, W3)
        return e2nn.GeometricTensor(x_fused, self.out_type)
