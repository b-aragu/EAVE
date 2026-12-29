"""Lightweight U-Net for eye gaze correction.

Architecture: Tiny U-Net (~300K params) that takes an eye patch + offset
and produces the corrected eye patch. Designed for CPU inference at 30fps.

Input: 64x64x3 eye patch + 2D offset vector
Output: 64x64x3 corrected eye patch

The model learns to move the iris to the center while preserving
skin texture, eyelid boundaries, and lighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two conv-bn-relu blocks (optional depthwise separable for fast CPU use)."""

    def __init__(self, in_ch, out_ch, depthwise=False):
        super().__init__()
        if depthwise:
            # Single depthwise-separable block for fast CPU training & inference
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

    def forward(self, x):
        return self.conv(x)


def fuse_conv_bn_modules(model):
    """Fold Conv2d + BatchNorm2d pairs inside nn.Sequential blocks for faster CPU inference."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Sequential):
            layers = list(mod.children())
            new_layers = []
            i = 0
            while i < len(layers):
                if (
                    i + 1 < len(layers)
                    and isinstance(layers[i], nn.Conv2d)
                    and isinstance(layers[i + 1], nn.BatchNorm2d)
                ):
                    fused = nn.utils.fusion.fuse_conv_bn_eval(layers[i], layers[i + 1])
                    new_layers.append(fused)
                    i += 2
                else:
                    new_layers.append(layers[i])
                    i += 1
            if len(new_layers) != len(layers):
                mod._modules.clear()
                for idx, layer in enumerate(new_layers):
                    mod.add_module(str(idx), layer)
    return model


class GazeCorrectionNet(nn.Module):
    """Lightweight U-Net for eye gaze correction.

    Defaults to base_channels=32, depthwise=False for backwards compatibility
    with legacy checkpoints. Use base_channels=16, depthwise=True (~65K params)
    for ~10x faster CPU training and real-time 2-eye CPU inference.
    """

    def __init__(self, in_channels=3, offset_dim=2, base_channels=32, depthwise=False, use_warp=False):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        self.base_channels = base_channels
        self.depthwise = depthwise
        self.use_warp = use_warp

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1, depthwise=depthwise)
        self.enc2 = DoubleConv(c1, c2, depthwise=depthwise)
        self.enc3 = DoubleConv(c2, c3, depthwise=depthwise)

        # Bottleneck
        self.bottleneck = DoubleConv(c3, c4, depthwise=depthwise)

        # Offset embedding: project 2D offset to spatial features
        self.offset_proj = nn.Sequential(
            nn.Linear(offset_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, c4),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3, depthwise=depthwise)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2, depthwise=depthwise)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1, depthwise=depthwise)

        # Output: either (2D warp flow + RGB refinement) or direct RGB residual
        out_ch = (2 + in_channels) if use_warp else in_channels
        self.out_conv = nn.Conv2d(c1, out_ch, 1)
        # Zero-init so newly trained models start cleanly at exact identity
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        # Pooling
        self.pool = nn.MaxPool2d(2)
        self._grid_cache = {}

    def _get_base_grid(self, b, h, w, device, dtype):
        """Return cached normalized [-1, 1] sampling grid of shape (B, H, W, 2)."""
        key = (h, w, device, dtype)
        grid = self._grid_cache.get(key)
        if grid is None:
            ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)  # (1, H, W, 2)
            self._grid_cache[key] = grid
        return grid.expand(b, -1, -1, -1)

    def forward(self, x, offset, return_aux=False):
        """
        Args:
            x: (B, 3, 64, 64) eye patch
            offset: (B, 2) normalized gaze offset [offset_x, offset_y]
            return_aux: when True, return (corrected, flow, delta) for training regularizers
        Returns:
            corrected: (B, 3, 64, 64) corrected eye patch (or tuple if return_aux=True)
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Inject offset information
        offset_feat = self.offset_proj(offset).view(-1, b.shape[1], 1, 1)
        b = b + offset_feat

        # Decoder with skip connections
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        if self.use_warp:
            raw = self.out_conv(d1)
            flow = torch.tanh(raw[:, :2]).permute(0, 2, 3, 1) * 0.45
            delta = torch.tanh(raw[:, 2:]) * 0.5
            grid = self._get_base_grid(x.shape[0], x.shape[2], x.shape[3], x.device, x.dtype)
            warped = F.grid_sample(
                x, grid + flow, mode="bilinear", padding_mode="border", align_corners=True
            )
            corrected = warped + delta
            if return_aux:
                return corrected, flow, delta
            return corrected

        # Legacy residual mode (backwards-compatible with older checkpoints)
        residual = self.out_conv(d1)
        corrected = x + residual
        if return_aux:
            return corrected, None, residual
        return corrected

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_gaze_loss(pred, target, inputs, flow=None, delta=None):
    """Sharper Charbonnier + skin-anchor + eye-focused gradient + warp-regularized loss.

    In a 64x64 eye patch ~85% of pixels are static skin/eyelid. Plain L1 loss
    rewards predicting zero residual (identity) or blurring skin via RGB delta.
    Combining Charbonnier loss on changed iris/sclera pixels with a skin-identity
    anchor, eye-focused edge loss, flow TV smoothness, and delta sparsity forces
    DeepWarp to relocate the real crisp iris instead of painting blurry pixels.
    """
    change_mag = torch.abs(target - inputs).mean(dim=1, keepdim=True)
    eye_mask = (change_mag > 0.015).float()
    static_mask = 1.0 - eye_mask

    # Charbonnier (smooth L1) error: robust to sensor noise, sharp near zero
    charbonnier = torch.sqrt((pred - target) ** 2 + 1e-6)
    weights = 1.0 + 9.0 * eye_mask
    weighted_charb = (charbonnier * weights).mean()

    # Skin-identity anchor: keep surrounding eyelids/skin/lashes identical to input
    skin_anchor = (torch.abs(pred - inputs) * static_mask).mean()

    # Eye-focused gradient (edge) loss preserves crisp iris borders & catchlights
    grad_w_x = 1.0 + 3.0 * torch.maximum(eye_mask[:, :, :, 1:], eye_mask[:, :, :, :-1])
    grad_w_y = 1.0 + 3.0 * torch.maximum(eye_mask[:, :, 1:, :], eye_mask[:, :, :-1, :])
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad_loss = (
        (torch.abs(pred_dx - target_dx) * grad_w_x).mean()
        + (torch.abs(pred_dy - target_dy) * grad_w_y).mean()
    )

    # Gentle penalty keeps predictions inside [0, 1] without killing gradients
    range_loss = F.relu(-pred).mean() + F.relu(pred - 1.0).mean()

    total = weighted_charb + 1.5 * skin_anchor + 0.75 * grad_loss + 0.2 * range_loss

    # DeepWarp flow smoothness (TV) prevents jagged/double-eye warp artifacts
    # without crushing real iris displacement on low-contrast webcam eyes.
    if flow is not None:
        flow_tv = (
            torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :]).mean()
            + torch.abs(flow[:, 1:, :, :] - flow[:, :-1, :, :]).mean()
        )
        total = total + 0.008 * flow_tv

    # Delta sparsity pushes the network to use crisp flow warping over blurry RGB delta
    if delta is not None:
        total = total + 0.20 * torch.abs(delta).mean()

    return total


def assess_eye_patch_quality(
    patch_bgr,
    min_lum=20.0,
    max_lum=228.0,
    max_glare_frac=0.14,
    min_sharpness=14.0,
    check_sharpness=True,
):
    """Evaluate eye patch exposure, glare, and sharpness for training capture.

    Returns (ok: bool, reason: str, metrics: dict) where reason is one of:
    'ok' | 'too_dark' | 'too_bright' | 'glare' | 'blurry'.
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return False, "too_dark", {"mean_lum": 0.0, "glare_frac": 0.0, "sharpness": 0.0}

    p = patch_bgr.astype("float32")
    lum = 0.114 * p[:, :, 0] + 0.587 * p[:, :, 1] + 0.299 * p[:, :, 2]
    mean_lum = float(lum.mean())
    glare_frac = float((lum > 248.0).mean())
    sharpness = 0.0

    if check_sharpness:
        import cv2
        gray = 0.114 * p[:, :, 0] + 0.587 * p[:, :, 1] + 0.299 * p[:, :, 2]
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    metrics = {
        "mean_lum": round(mean_lum, 2),
        "glare_frac": round(glare_frac, 4),
        "sharpness": round(sharpness, 2),
    }
    if mean_lum < min_lum:
        return False, "too_dark", metrics
    if mean_lum > max_lum:
        return False, "too_bright", metrics
    if glare_frac > max_glare_frac:
        return False, "glare", metrics
    if check_sharpness and sharpness < min_sharpness:
        return False, "blurry", metrics
    return True, "ok", metrics


def is_valid_eye_exposure(patch_bgr, min_lum=18.0, max_lum=225.0, max_glare_frac=0.15):
    """Reject underexposed, overexposed, or glare-clipped eye patches during dataset creation."""
    ok, _reason, _metrics = assess_eye_patch_quality(
        patch_bgr,
        min_lum=min_lum,
        max_lum=max_lum,
        max_glare_frac=max_glare_frac,
        check_sharpness=False,
    )
    return ok


class GazeCorrectionDataset:
    """Synthetic dataset: extracts eye patches from webcam or video frames."""

    PATCH_SIZE = 64

    def __init__(self, face_detector, eye_corrector):
        self.face_detector = face_detector
        self.eye_corrector = eye_corrector

    def generate_pair(
        self,
        frame,
        eye_data,
        min_offset=0.0,
        cal_offset=(0.0, 0.0),
        identity_mode=False,
        check_sharpness=True,
        return_reason=False,
    ):
        """Generate (input, corrected, offset) pairs from a single frame.

        Args:
            frame: BGR frame
            eye_data: landmarks dict from FaceDetector.get_eye_data()
            min_offset: minimum normalized gaze offset (ignored when identity_mode=True)
            cal_offset: neutral gaze calibration anchor (yaw, pitch)
            identity_mode: if True, emit exact identity pairs (offset=[0, 0])
            check_sharpness: reject motion-blurred patches using Laplacian variance
            return_reason: if True, return (pairs, quality_reason)
        """
        import numpy as np

        if eye_data.get("is_blinking", False) or float(eye_data.get("eye_ratio", 1.0)) < 0.21:
            return ([], "blink") if return_reason else []

        pairs = []
        h, w = frame.shape[:2]
        half = self.PATCH_SIZE // 2
        cal_x, cal_y = float(cal_offset[0]), float(cal_offset[1])
        reject_reason = None

        seg_results = None
        if not identity_mode and getattr(self.eye_corrector, "_segmenter", None) is not None:
            try:
                seg_results = self.eye_corrector._segmenter.segment_and_extract(frame, eye_data)
            except Exception:
                seg_results = None

        for side in ("left", "right"):
            eye = eye_data[f"{side}_eye"]
            pupil = np.array(eye["iris"], dtype=np.float32)
            socket = np.array(eye["center"], dtype=np.float32)
            eye_width = float(eye["width"])

            if eye_width < 15:
                reject_reason = reject_reason or "eye_too_small"
                continue

            offset_x = (pupil[0] - socket[0]) / (eye_width + 1e-6) - cal_x
            offset_y = (pupil[1] - socket[1]) / (eye_width + 1e-6) - cal_y
            if not identity_mode and np.hypot(offset_x, offset_y) < min_offset:
                continue

            # Extract 64x64 patch centered on eye center
            cx, cy = int(round(socket[0])), int(round(socket[1]))
            x0 = cx - half
            y0 = cy - half
            x1 = x0 + self.PATCH_SIZE
            y1 = y0 + self.PATCH_SIZE

            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                reject_reason = reject_reason or "out_of_frame"
                continue

            input_patch = frame[y0:y1, x0:x1].copy()
            ok_q, reason_q, _metrics = assess_eye_patch_quality(
                input_patch, check_sharpness=check_sharpness
            )
            if not ok_q:
                reject_reason = reject_reason or reason_q
                continue

            if identity_mode:
                target_patch = input_patch.copy()
                offset = np.array([0.0, 0.0], dtype=np.float32)
            else:
                # Reset EMA so consecutive frames/eyes never bleed into targets
                if hasattr(self.eye_corrector, "reset"):
                    self.eye_corrector.reset()
                side_seg = seg_results.get(side) if seg_results else None
                corrected_frame = self.eye_corrector._transplant_iris(
                    frame.copy(), eye_data, side, cal_offset=cal_offset, seg_result=side_seg
                )
                target_patch = corrected_frame[y0:y1, x0:x1].copy()
                offset = np.array([offset_x, offset_y], dtype=np.float32)

            pairs.append((input_patch, target_patch, offset))

        if return_reason:
            return pairs, ("ok" if pairs else (reject_reason or "ok"))
        return pairs

    def generate_from_video(self, video_path, max_frames=1000, min_offset=0.0):
        """Generate dataset from a video file."""
        import cv2

        cap = cv2.VideoCapture(video_path)
        frames_data = []
        frame_count = 0

        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            landmarks = self.face_detector.detect(frame)
            if landmarks is None:
                continue

            eye_data = self.face_detector.get_eye_data(landmarks, frame.shape)
            pairs = self.generate_pair(frame, eye_data, min_offset=min_offset)

            for input_patch, target_patch, offset in pairs:
                frames_data.append({
                    "input": input_patch,
                    "target": target_patch,
                    "offset": offset,
                })

            frame_count += 1

        cap.release()
        return frames_data

    def augment(self, input_patch, target_patch, offset):
        """Apply consistent random augmentations for training variety."""
        import cv2
        import numpy as np

        inp = input_patch.astype(np.float32)
        tgt = target_patch.astype(np.float32)
        off = np.array(offset, dtype=np.float32).copy()

        # Random brightness
        if np.random.random() > 0.3:
            factor = 0.7 + np.random.random() * 0.6
            inp *= factor
            tgt *= factor

        # Random contrast
        if np.random.random() > 0.4:
            alpha = 0.8 + np.random.random() * 0.4
            inp = alpha * (inp - 128.0) + 128.0
            tgt = alpha * (tgt - 128.0) + 128.0

        # Random noise (same noise floor for stability)
        if np.random.random() > 0.5:
            sigma = np.random.uniform(1.0, 4.0)
            noise = np.random.normal(0, sigma, inp.shape).astype(np.float32)
            inp += noise
            tgt += noise

        inp = np.clip(inp, 0, 255).astype(np.uint8)
        tgt = np.clip(tgt, 0, 255).astype(np.uint8)

        # Random horizontal flip (invert offset_x)
        if np.random.random() > 0.5:
            inp = cv2.flip(inp, 1)
            tgt = cv2.flip(tgt, 1)
            off[0] = -off[0]

        return inp, tgt, off
