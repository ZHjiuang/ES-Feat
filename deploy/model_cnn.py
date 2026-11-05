import torch
import torch.nn as nn
import torch.nn.functional as F
from e2cnn import gspaces
from e2cnn import nn as e2nn


class E2BasicBlock(nn.Module):
    """SO(2)-equivariant basic block (R2Conv -> InnerBatchNorm -> ReLU) for the small model."""

    def __init__(self, in_type, out_channels, kernel_size=3, stride=1, padding=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.r2_act = in_type.gspace
        out_type = e2nn.FieldType(self.r2_act, out_channels * [self.r2_act.regular_repr])

        self.block = e2nn.SequentialModule(
            e2nn.R2Conv(in_type, out_type, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            e2nn.InnerBatchNorm(out_type),
            e2nn.ReLU(out_type, inplace=True),
        )
        self.out_type = out_type

    def forward(self, x):
        return self.block(x)


class E2BottleneckBlock(nn.Module):
    """SO(2)-equivariant bottleneck block (1x1 -> 3x3 -> 1x1) for the small model."""

    def __init__(self, in_type, bottleneck_channels, out_channels, kernel_size=3, stride=1, padding=1, deploy=False):
        super().__init__()
        self.deploy = deploy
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
    Small ('s') equivariant backbone supporting both training/loading mode (deploy=False)
    and baked standard CNN tensor mode (deploy=True) for ONNX/RKNN export.
    """

    def __init__(self, in_channels=1, N=4, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.r2_act = gspaces.Rot2dOnR2(N)
        in_type = e2nn.FieldType(self.r2_act, in_channels * [self.r2_act.trivial_repr])

        self.block1_1 = E2BasicBlock(in_type, 2, deploy=deploy)
        self.block1_2 = E2BasicBlock(self.block1_1.out_type, 4, deploy=deploy)
        self.pool1 = e2nn.PointwiseAvgPoolAntialiased(self.block1_2.out_type, sigma=0.6, stride=2)

        self.block2_1 = E2BasicBlock(self.pool1.out_type, 4, deploy=deploy)
        self.block2_2 = E2BasicBlock(self.block2_1.out_type, 8, deploy=deploy)
        self.pool2 = e2nn.PointwiseAvgPoolAntialiased(self.block2_2.out_type, sigma=0.6, stride=2)

        self.block3_1 = E2BottleneckBlock(self.pool2.out_type, 16, 64, deploy=deploy)
        self.pool3 = e2nn.PointwiseAvgPoolAntialiased(self.block3_1.out_type, sigma=0.6, stride=2)

        self.block4_1 = E2BottleneckBlock(self.pool3.out_type, 16, 64, deploy=deploy)
        self.pool4 = e2nn.PointwiseAvgPoolAntialiased(self.block4_1.out_type, sigma=0.6, stride=2)

        self.block5_1 = E2BottleneckBlock(self.pool4.out_type, 16, 64, deploy=deploy)
        self.out_type = self.block5_1.out_type

    def forward(self, x):
        x1 = self.pool1(self.block1_2(self.block1_1(x)))
        x2 = self.pool2(self.block2_2(self.block2_1(x1)))
        x3 = self.pool3(self.block3_1(x2))
        x4 = self.pool4(self.block4_1(x3))
        x5 = self.block5_1(x4)

        x3_t = x3 if self.deploy else x3.tensor
        x4_t = x4 if self.deploy else x4.tensor
        x5_t = x5 if self.deploy else x5.tensor

        B, C_total, H3, W3 = x3_t.shape
        N = 4 if self.deploy else self.out_type.fibergroup.order()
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
        if self.deploy:
            return x_fused
        return e2nn.GeometricTensor(x_fused, self.out_type)


class LightweightOffsetHead(nn.Module):
    """Lightweight global offset head supporting both equivariant and baked deploy modes."""

    def __init__(self, backbone_out_type, hidden_ratio=0.25, dropout_rate=0.1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.n_rotations = backbone_out_type.fibergroup.order()
        pool_out_channels = backbone_out_type.size // self.n_rotations

        hidden_dim = max(32, int(pool_out_channels * hidden_ratio))
        self.offset_predictor = nn.Sequential(
            nn.Linear(pool_out_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.offset_scale = nn.Parameter(torch.tensor(5.0))

    def forward(self, x):
        feat_tensor = x if self.deploy else x.tensor
        B, C_total, H, W = feat_tensor.shape
        C = C_total // self.n_rotations

        feat_reshaped = feat_tensor.view(B, self.n_rotations, C, H, W)
        pooled = torch.sqrt((feat_reshaped ** 2).mean(dim=1) + 1e-8)
        global_feat = F.adaptive_avg_pool2d(pooled, 1).view(B, -1)
        offset = self.offset_predictor(global_feat)
        return offset * self.offset_scale


class ESFeatModel(nn.Module):
    """
    ESFeat-S model for ONNX/RKNN deployment.

    When `deploy=False`, uses e2cnn GeometricTensors to load trained `.pth` weights.
    After calling `recursive_convert(model)` and setting `deploy=True`, runs purely
    with standard PyTorch tensors and layers for ONNX/RKNN export.
    """

    def __init__(self, deploy=False):
        super().__init__()
        self.deploy = deploy

        # InstanceNorm2d is skipped in deploy mode to avoid FP16 overflow on NPU
        self.norm = nn.InstanceNorm2d(1)

        self.nbr_rotations = 4
        self.gspace = gspaces.Rot2dOnR2(N=self.nbr_rotations)
        self.triv_in_type = e2nn.FieldType(self.gspace, [self.gspace.trivial_repr])

        self.backbone = E2CNNBackbone(in_channels=1, N=self.nbr_rotations, deploy=deploy)

        self.proj = e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1)
        self.block_fusion = e2nn.SequentialModule(
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=3, padding=1),
            e2nn.InnerBatchNorm(self.backbone.out_type),
            e2nn.ReLU(self.backbone.out_type, inplace=True),
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
        )

        self.feat_head = e2nn.SequentialModule(
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
        )
        self.group_pool = e2nn.GroupPooling(self.backbone.out_type)

        self.kp_in_type = self.backbone.out_type
        self.kp_mid_type = e2nn.FieldType(self.gspace, 64 * [self.gspace.trivial_repr])
        self.kp_out_type = e2nn.FieldType(self.gspace, 65 * [self.gspace.trivial_repr])
        self.keypoint_head = e2nn.SequentialModule(
            e2nn.R2Conv(self.kp_in_type, self.kp_mid_type, kernel_size=1, padding=0),
            e2nn.InnerBatchNorm(self.kp_mid_type),
            e2nn.ReLU(self.kp_mid_type, inplace=True),
            e2nn.R2Conv(self.kp_mid_type, self.kp_mid_type, kernel_size=1, padding=0),
            e2nn.InnerBatchNorm(self.kp_mid_type),
            e2nn.ReLU(self.kp_mid_type, inplace=True),
            e2nn.R2Conv(self.kp_mid_type, self.kp_mid_type, kernel_size=1, padding=0),
            e2nn.InnerBatchNorm(self.kp_mid_type),
            e2nn.ReLU(self.kp_mid_type, inplace=True),
            e2nn.R2Conv(self.kp_mid_type, self.kp_out_type, kernel_size=1),
        )

        heatmap_triv_type = e2nn.FieldType(self.gspace, [self.gspace.trivial_repr])
        self.heatmap_head = e2nn.SequentialModule(
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
            e2nn.InnerBatchNorm(self.backbone.out_type),
            e2nn.ReLU(self.backbone.out_type, inplace=True),
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
            e2nn.InnerBatchNorm(self.backbone.out_type),
            e2nn.ReLU(self.backbone.out_type, inplace=True),
            e2nn.R2Conv(self.backbone.out_type, heatmap_triv_type, kernel_size=1),
            e2nn.PointwiseNonLinearity(heatmap_triv_type, "p_sigmoid"),
        )

        self.fine_matcher = nn.Sequential(
            nn.Linear(128, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 64),
        )

        self.offset_global_head = LightweightOffsetHead(
            backbone_out_type=self.backbone.out_type,
            deploy=deploy,
        )

    def forward(self, x):
        if self.deploy:
            if x.shape[1] == 3:
                x = x.mean(dim=1, keepdim=True)

            feat = self.backbone(x)
            feat = self.proj(feat)
            feats = self.block_fusion(feat)

            # Max group pooling across the rotation dimension (B, C, N, H, W) -> (B, C, H, W)
            feat_descriptors_eq = self.feat_head(feats)
            B, C_total, H, W = feat_descriptors_eq.shape
            N = self.nbr_rotations
            C = C_total // N
            feat_descriptors = feat_descriptors_eq.view(B, C, N, H, W).max(dim=2)[0]

            keypoints = self.keypoint_head(feats)
            heatmap = self.heatmap_head(feats)
            offset_global = self.offset_global_head(feats)

            return feat_descriptors, keypoints, heatmap, offset_global

        x = x.mean(dim=1, keepdim=True)
        x = self.norm(x)
        x_geo = e2nn.GeometricTensor(x, self.triv_in_type)

        feat = self.backbone(x_geo)
        feat = self.proj(feat)
        feats = self.block_fusion(feat)

        feat_descriptors_eq = self.feat_head(feats)
        feat_descriptors = self.group_pool(feat_descriptors_eq).tensor

        keypoints = self.keypoint_head(feats).tensor
        heatmap = self.heatmap_head(feats).tensor
        offset_global = self.offset_global_head(feats)

        return feat_descriptors, keypoints, heatmap, offset_global


if __name__ == "__main__":
    model = ESFeatModel(deploy=False)
    x = torch.randn(2, 1, 128, 128)
    feats, kp, hmap, offset_global = model(x)
    print("feats:", feats.shape)
    print("kp:", kp.shape)
    print("hmap:", hmap.shape)
    print("offset:", offset_global.shape)
