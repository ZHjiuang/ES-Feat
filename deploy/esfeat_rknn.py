import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rknnlite.api import RKNNLite

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.interpolator import InterpolateSparse2d


class ESFeatRKNN(nn.Module):
    """
    RKNNLite NPU inference wrapper for ESFeat-S sparse feature extraction and matching.
    """

    def __init__(self, weights=None, top_k=4096, detection_threshold=0.05):
        super().__init__()
        self.dev = torch.device("cpu")
        self.top_k = top_k
        self.detection_threshold = detection_threshold

        if weights is None:
            weights = os.path.join(PROJECT_ROOT, "weights", "esfeat_512.rknn")

        print(f"Loading RKNN model from: {weights}")
        self.rknn = RKNNLite()
        self.ret = self.rknn.load_rknn(weights)
        self.ret = self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)

        self.interpolator = InterpolateSparse2d("bicubic")

    @torch.inference_mode()
    def detectAndCompute(self, x, top_k=None, detection_threshold=None):
        """
        Compute sparse keypoints, scores, descriptors, and global offset using RKNN NPU runtime.

        Args:
            x: Input image tensor (B, C, H, W) or numpy array (H, W, C).
            top_k: Maximum number of keypoints to keep.
            detection_threshold: Minimum score threshold for keypoint detection.

        Returns:
            List[Dict] with keys 'keypoints', 'scores', 'descriptors', and 'offset'.
        """
        if top_k is None:
            top_k = self.top_k
        if detection_threshold is None:
            detection_threshold = self.detection_threshold

        x, rh1, rw1 = self.preprocess_tensor(x)
        B, _, _H1, _W1 = x.shape

        img_np = x.permute(0, 2, 3, 1).cpu().numpy().astype(np.float16)
        time_start = time.time()

        output1, output2, output3, output4 = self.rknn.inference(inputs=[img_np], data_format=["nhwc"])
        M1 = torch.tensor(output1)
        K1 = torch.tensor(output2)
        H1 = torch.tensor(output3)
        O1 = torch.tensor(output4)

        time_inference = time.time() - time_start
        inference_fps = 1.0 / max(time_inference, 1e-6)
        print(f"{_H1} inference_fps: {inference_fps:.2f} fps")

        M1 = F.normalize(M1, dim=1)

        # Convert keypoint logits to full-resolution heatmap and apply NMS
        K1h = self.get_kpts_heatmap(K1)
        mkpts = self.NMS(K1h, threshold=detection_threshold, kernel_size=5)

        # Compute reliability scores
        _nearest = InterpolateSparse2d("nearest")
        _bilinear = InterpolateSparse2d("bilinear")
        scores = (_nearest(K1h, mkpts, _H1, _W1) * _bilinear(H1, mkpts, _H1, _W1)).squeeze(-1)
        scores[torch.all(mkpts == 0, dim=-1)] = -1

        # Select top-k keypoints
        idxs = torch.argsort(-scores)
        mkpts_x = torch.gather(mkpts[..., 0], -1, idxs)[:, :top_k]
        mkpts_y = torch.gather(mkpts[..., 1], -1, idxs)[:, :top_k]
        mkpts = torch.cat([mkpts_x[..., None], mkpts_y[..., None]], dim=-1)
        scores = torch.gather(scores, -1, idxs)[:, :top_k]

        # Interpolate descriptors at keypoint locations
        feats = self.interpolator(M1, mkpts, H=_H1, W=_W1)
        feats = F.normalize(feats, dim=-1)

        # Rescale keypoint coordinates to original resolution
        mkpts = mkpts * torch.tensor([rw1, rh1], device=mkpts.device).view(1, 1, -1)

        valid = scores > 0
        return [
            {
                "keypoints": mkpts[b][valid[b]],
                "scores": scores[b][valid[b]],
                "descriptors": feats[b][valid[b]],
                "offset": O1[b] * 8,
            }
            for b in range(B)
        ]

    @torch.inference_mode()
    def match_esfeat(self, img1, img2, top_k=None, min_cossim=-1):
        """
        Extract features and match keypoints between two images on RKNN NPU.

        Args:
            img1: First input image (torch.Tensor or np.ndarray).
            img2: Second input image (torch.Tensor or np.ndarray).
            top_k: Maximum number of keypoints to extract.
            min_cossim: Minimum cosine similarity threshold for valid matches.

        Returns:
            Tuple of matched keypoint arrays (mkpts_0, mkpts_1) of shape (N, 2).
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

        if (kpts1.shape[0] == 0) or (kpts2.shape[0] == 0):
            return np.zeros((0, 2)), np.zeros((0, 2))

        idxs0, idxs1 = self.match(desc1, desc2, min_cossim=min_cossim)
        return kpts1[idxs0].cpu().numpy(), kpts2[idxs1].cpu().numpy()

    def preprocess_tensor(self, x):
        """Ensure image dimensions are divisible by 32."""
        if isinstance(x, np.ndarray):
            if len(x.shape) == 3:
                x = torch.tensor(x).permute(2, 0, 1)[None]
            elif len(x.shape) == 2:
                x = torch.tensor(x[..., None]).permute(2, 0, 1)[None]
            else:
                raise RuntimeError("For numpy arrays, only (H,W) or (H,W,C) format is supported.")

        if len(x.shape) != 4:
            raise RuntimeError("Input tensor needs to be in (B,C,H,W) format.")

        x = x.float()

        H, W = x.shape[-2:]
        _H, _W = (H // 32) * 32, (W // 32) * 32
        rh, rw = H / _H, W / _W

        x = F.interpolate(x, (_H, _W), mode="bilinear", align_corners=False)
        return x, rh, rw

    def get_kpts_heatmap(self, kpts, softmax_temp=1.0):
        """Convert 65-channel keypoint logits into a full-resolution probability heatmap."""
        scores = F.softmax(kpts * softmax_temp, 1)[:, :64]
        B, _, H, W = scores.shape
        heatmap = scores.permute(0, 2, 3, 1).reshape(B, H, W, 8, 8)
        heatmap = heatmap.permute(0, 1, 3, 2, 4).reshape(B, 1, H * 8, W * 8)
        return heatmap

    def NMS(self, x, threshold=0.05, kernel_size=5):
        """Apply non-maximum suppression on keypoint probability heatmap."""
        B, _, H, W = x.shape
        pad = kernel_size // 2
        local_max = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=pad)(x)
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
        """Normalize input array/tensor into shape (B, C, H, W) in [0, 1]."""
        if len(x.shape) == 3:
            x = x[None, ...]

        if isinstance(x, np.ndarray):
            x = torch.tensor(x).permute(0, 3, 1, 2) / 255

        return x
