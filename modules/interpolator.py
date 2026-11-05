import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpolateSparse2d(nn.Module):
    """Interpolate 2D tensor values at sparse (x, y) pixel positions."""

    def __init__(self, mode="bicubic", align_corners=False):
        super().__init__()
        self.mode = mode
        self.align_corners = align_corners

    def normgrid(self, x, H, W):
        """Normalize pixel coordinates (x, y) to [-1, 1] for grid_sample."""
        return 2.0 * (x / (torch.tensor([W - 1, H - 1], device=x.device, dtype=x.dtype))) - 1.0

    def forward(self, x, pos, H, W):
        """
        Args:
            x: Feature tensor of shape (B, C, H', W').
            pos: Sparse 2D coordinates of shape (B, N, 2) in image space (W, H).
            H: Original image height.
            W: Original image width.

        Returns:
            Interpolated features of shape (B, N, C).
        """
        grid = self.normgrid(pos, H, W).unsqueeze(-2).to(x.dtype)
        x = F.grid_sample(x, grid, mode=self.mode, align_corners=self.align_corners)
        return x.permute(0, 2, 3, 1).squeeze(-2)
