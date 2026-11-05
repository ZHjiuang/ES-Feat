import torch
import torch.nn as nn
import torch.nn.functional as F
from e2cnn import gspaces
from e2cnn import nn as e2nn

from .backbone import E2CNNBackbone


class LightweightOffsetHead(nn.Module):
    """
    Lightweight global offset head using L2-norm pooling across rotation channels
    to preserve exact rotational symmetry without directional bias.
    """

    def __init__(self, backbone_out_type, hidden_ratio=0.25, dropout_rate=0.1):
        super().__init__()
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
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        with torch.no_grad():
            self.offset_scale.data.fill_(5.0)

    def forward(self, x):
        """
        Args:
            x: GeometricTensor from backbone of shape (B, C * N_rot, H, W).
        Returns:
            offset: Predicted global offset tensor of shape (B, 2).
        """
        feat_tensor = x.tensor
        B, C_total, H, W = feat_tensor.shape

        C = C_total // self.n_rotations
        feat_reshaped = feat_tensor.view(B, self.n_rotations, C, H, W)

        # Rotational L2-norm pooling: (B, N_rot, C, H, W) -> (B, C, H, W)
        pooled = torch.sqrt((feat_reshaped ** 2).mean(dim=1) + 1e-8)

        # Global average pooling -> (B, C)
        global_feat = F.adaptive_avg_pool2d(pooled, 1).view(B, -1)

        offset = self.offset_predictor(global_feat)
        return offset * self.offset_scale


class ESFeatModel(nn.Module):
    """
    ESFeat network architecture for rotation-equivariant keypoint detection and description.

    Forward returns 4 outputs:
        feat_descriptors, keypoints, heatmap, offset_global
    """

    def __init__(self, m_size="l"):
        super().__init__()
        self.m_size = m_size
        self.norm = nn.InstanceNorm2d(1)

        self.nbr_rotations = 4
        self.gspace = gspaces.Rot2dOnR2(N=self.nbr_rotations)
        self.triv_in_type = e2nn.FieldType(self.gspace, [self.gspace.trivial_repr])

        # Equivariant feature extraction backbone
        self.backbone = E2CNNBackbone(in_channels=1, N=self.nbr_rotations, m_size=self.m_size)

        # Equivariant projection and fusion layers
        self.proj = e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1)
        self.block_fusion = e2nn.SequentialModule(
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=3, padding=1),
            e2nn.InnerBatchNorm(self.backbone.out_type),
            e2nn.ReLU(self.backbone.out_type, inplace=True),
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
        )

        # Descriptor head: equivariant convolutions followed by group pooling
        self.feat_head = e2nn.SequentialModule(
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
            e2nn.R2Conv(self.backbone.out_type, self.backbone.out_type, kernel_size=1),
        )
        self.group_pool = e2nn.GroupPooling(self.backbone.out_type)

        # Keypoint head: 65-channel trivial representation output (8x8 grid + dustbin)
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

        # Reliability heatmap head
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

        # Coarse-to-fine coordinate refinement MLP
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

        # Global offset prediction head (tune branch)
        self.offset_global_head = LightweightOffsetHead(
            backbone_out_type=self.backbone.out_type,
            hidden_ratio=0.25,
            dropout_rate=0.1,
        )

    def forward(self, x):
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
