import os
import numpy as np
import torch
import torch.nn.functional as F

from .interpolator import InterpolateSparse2d
from .model import ESFeatModel


class ESFeat(torch.nn.Module):
    """
    Inference module for ESFeat: sparse and semi-dense rotation-equivariant
    feature extraction and matching.
    """

    def __init__(self, weights=None, top_k=4096, detection_threshold=0.05, m_size="l"):
        super().__init__()
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = ESFeatModel(m_size=m_size).to(self.dev).eval()
        self.top_k = top_k
        self.detection_threshold = detection_threshold

        if weights is None:
            weights = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "weights", f"esfeat_{m_size}.pth")
            )

        if weights is not None:
            if isinstance(weights, str):
                print(f"Loading weights from: {weights}")
                state_dict = torch.load(weights, map_location=self.dev)
                if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
                self.net.load_state_dict(state_dict)
            else:
                self.net.load_state_dict(weights)

        self.interpolator = InterpolateSparse2d("bicubic")

    @torch.inference_mode()
    def detectAndCompute(self, x, top_k=None, detection_threshold=None):
        """
        Compute sparse keypoints, scores, descriptors, and global offset from input images.

        Args:
            x: (B, C, H, W) torch.Tensor or (H, W, C) np.ndarray in RGB/BGR order.
            top_k: Maximum number of keypoints to keep.
            detection_threshold: Minimum confidence score for keypoint detection.

        Returns:
            List[Dict] containing 'keypoints', 'scores', 'descriptors', 'offset', and 'heatmap'.
        """
        if top_k is None:
            top_k = self.top_k
        if detection_threshold is None:
            detection_threshold = self.detection_threshold

        x, rh1, rw1 = self.preprocess_tensor(x)
        B, _, _H1, _W1 = x.shape

        M1, K1, H1, O1 = self.net(x)
        M1 = F.normalize(M1, dim=1)

        # Convert keypoint logits to heatmap at full resolution
        K1h = self.get_kpts_heatmap(K1)
        mkpts = self.NMS(K1h, threshold=detection_threshold, kernel_size=5)

        # Compute reliability scores by interpolating coarse and fine heatmaps
        _nearest = InterpolateSparse2d("nearest")
        _bilinear = InterpolateSparse2d("bilinear")
        scores = (_nearest(K1h, mkpts, _H1, _W1) * _bilinear(H1, mkpts, _H1, _W1)).squeeze(-1)
        scores[torch.all(mkpts == 0, dim=-1)] = -1

        # Select top-k features
        idxs = torch.argsort(-scores)
        mkpts_x = torch.gather(mkpts[..., 0], -1, idxs)[:, :top_k]
        mkpts_y = torch.gather(mkpts[..., 1], -1, idxs)[:, :top_k]
        mkpts = torch.cat([mkpts_x[..., None], mkpts_y[..., None]], dim=-1)
        scores = torch.gather(scores, -1, idxs)[:, :top_k]

        # Interpolate descriptors at keypoint locations
        feats = self.interpolator(M1, mkpts, H=_H1, W=_W1)
        feats = F.normalize(feats, dim=-1)

        # Rescale keypoint coordinates back to original image resolution
        mkpts = mkpts * torch.tensor([rw1, rh1], device=mkpts.device).view(1, 1, -1)

        # Compute normalized dense heatmap for visualization
        H1_upsampled = F.interpolate(H1, size=(_H1, _W1), mode="bilinear", align_corners=False)
        dense_heatmap = K1h * H1_upsampled
        h_min = dense_heatmap.amin(dim=(2, 3), keepdim=True)
        h_max = dense_heatmap.amax(dim=(2, 3), keepdim=True)
        dense_hm_norm = (dense_heatmap - h_min) / (h_max - h_min + 1e-8)

        valid = scores > 0
        return [
            {
                "keypoints": mkpts[b][valid[b]],
                "scores": scores[b][valid[b]],
                "descriptors": feats[b][valid[b]],
                "offset": O1[b] * 8,
                "heatmap": dense_hm_norm[b].squeeze().cpu().numpy(),
            }
            for b in range(B)
        ]

    @torch.inference_mode()
    def detectAndComputeDense(self, x, top_k=None, multiscale=True):
        """
        Compute dense/semi-dense keypoints and descriptors across one or two image scales.

        Args:
            x:Input image tensor of shape (B, C, H, W) or numpy array (H, W, C).
            top_k: Maximum number of features to retain.
            multiscale: Whether to extract features across dual scales (0.6x and 1.3x).

        Returns:
            Dict containing 'keypoints', 'descriptors', and 'scales'.
        """
        if top_k is None:
            top_k = self.top_k
        if multiscale:
            mkpts, sc, feats = self.extract_dualscale(x, top_k)
        else:
            mkpts, feats = self.extractDense(x, top_k)
            sc = torch.ones(mkpts.shape[:2], device=mkpts.device)
        return {"keypoints": mkpts, "descriptors": feats, "scales": sc}

    @torch.inference_mode()
    def match_esfeat(self, img1, img2, top_k=None, min_cossim=-1):
        """
        Sparse feature extraction and mutual nearest-neighbor matching between two images.

        Args:
            img1: First image (np.ndarray or torch.Tensor).
            img2: Second image (np.ndarray or torch.Tensor).
            top_k: Maximum number of keypoints per image.
            min_cossim: Minimum cosine similarity threshold for valid matches.

        Returns:
            Tuple of matched keypoint arrays (mkpts_0, mkpts_1) as numpy arrays of shape (N, 2).
        """
        if top_k is None:
            top_k = self.top_k
        img1 = self.parse_input(img1)
        img2 = self.parse_input(img2)

        out1 = self.detectAndCompute(img1, top_k=top_k)[0]
        out2 = self.detectAndCompute(img2, top_k=top_k)[0]

        kpts1, kpts2 = out1["keypoints"], out2["keypoints"]
        desc1, desc2 = out1["descriptors"], out2["descriptors"]
        offset1, offset2 = out1["offset"], out2["offset"]

        max_val1 = torch.max(torch.abs(offset1))
        offset1 = torch.full_like(offset1, max_val1)

        max_val2 = torch.max(torch.abs(offset2))
        offset2 = torch.full_like(offset2, max_val2)

        kpts1 = kpts1 - offset1.view(1, 2)
        kpts2 = kpts2 - offset2.view(1, 2)

        idxs0, idxs1 = self.match(desc1, desc2, min_cossim=min_cossim)
        return kpts1[idxs0].cpu().numpy(), kpts2[idxs1].cpu().numpy()

    def preprocess_tensor(self, x):
        """Pad/resize image height and width to multiples of 32 while returning scale ratios."""
        if isinstance(x, np.ndarray):
            x = torch.tensor(x).permute(2, 0, 1)[None]
        x = x.to(self.dev).float()

        H, W = x.shape[-2:]
        _H, _W = (H // 32) * 32, (W // 32) * 32
        rh, rw = H / _H, W / _W

        x = F.interpolate(x, (_H, _W), mode="bilinear", align_corners=False)
        return x, rh, rw

    def get_kpts_heatmap(self, kpts, softmax_temp=1.0):
        """Convert 65-channel keypoint logits (8x8 grid + dustbin) into a full-resolution heatmap."""
        scores = F.softmax(kpts * softmax_temp, 1)[:, :64]
        B, _, H, W = scores.shape
        heatmap = scores.permute(0, 2, 3, 1).reshape(B, H, W, 8, 8)
        heatmap = heatmap.permute(0, 1, 3, 2, 4).reshape(B, 1, H * 8, W * 8)
        return heatmap

    def NMS(self, x, threshold=0.05, kernel_size=5):
        """Perform 2D non-maximum suppression on the keypoint probability heatmap."""
        B, _, H, W = x.shape
        pad = kernel_size // 2
        local_max = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
        pos = (x == local_max) & (x > threshold)
        pos_batched = [k.nonzero()[..., 1:].flip(-1) for k in pos]

        pad_val = max([len(k) for k in pos_batched])
        pos = torch.zeros((B, pad_val, 2), dtype=torch.long, device=x.device)

        for b in range(len(pos_batched)):
            pos[b, : len(pos_batched[b]), :] = pos_batched[b]

        return pos

    @torch.inference_mode()
    def match(self, feats1, feats2, min_cossim=0.82):
        """Mutual nearest-neighbor matching between two descriptor sets."""
        cossim = feats1 @ feats2.t()
        cossim_t = feats2 @ feats1.t()

        _, match12 = cossim.max(dim=1)
        _, match21 = cossim_t.max(dim=1)

        idx0 = torch.arange(len(match12), device=match12.device)
        mutual = match21[match12] == idx0

        if min_cossim > 0:
            cossim, _ = cossim.max(dim=1)
            good = cossim > min_cossim
            idx0 = idx0[mutual & good]
            idx1 = match12[mutual & good]
        else:
            idx0 = idx0[mutual]
            idx1 = match12[mutual]

        return idx0, idx1


    def parse_input(self, x):
        """Ensure input is a 4D normalized float tensor (B, C, H, W) in [0, 1]."""
        if len(x.shape) == 3:
            x = x[None, ...]

        if isinstance(x, np.ndarray):
            x = torch.tensor(x).permute(0, 3, 1, 2) / 255

        return x
