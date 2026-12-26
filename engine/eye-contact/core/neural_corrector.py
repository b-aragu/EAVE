"""Neural gaze correction using trained GazeCorrectionNet.

Optimised for low-latency CPU inference:
- Conv+BN evaluation fusion (mathematically exact).
- `channels_last` NHWC memory layout on CPU.
- Single batched forward pass for both eyes.
- Pre-allocated tensor buffers and `torch.inference_mode()`.
- Adaptive patch reuse between frames when head/gaze motion is minimal.
- Eyelid-contour clipping so skin and lashes remain untouched.
"""

import cv2
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from core.gaze_model import GazeCorrectionNet, fuse_conv_bn_modules


def configure_cpu_threads(num_threads=2, interop_threads=1):
    """Configure PyTorch CPU thread counts safely without oversubscription."""
    if not HAS_TORCH:
        return
    try:
        torch.set_num_threads(max(1, int(num_threads)))
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(max(1, int(interop_threads)))
    except RuntimeError:
        # Inter-op thread count can only be changed before parallel work starts
        pass


class NeuralCorrector:
    """CPU-optimised batched neural gaze correction using GazeCorrectionNet."""

    PATCH_SIZE = 64

    def __init__(self, model_path, device=None, num_threads=2, optimize_cpu=True):
        if not HAS_TORCH:
            raise ImportError("PyTorch required: pip install torch")

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            configure_cpu_threads(num_threads=num_threads, interop_threads=1)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        base_channels = int(checkpoint.get("base_channels", 32))
        depthwise = bool(checkpoint.get("depthwise", False))
        use_warp = bool(checkpoint.get("use_warp", False))

        self.model = GazeCorrectionNet(
            in_channels=3,
            offset_dim=int(checkpoint.get("offset_dim", 2)),
            base_channels=base_channels,
            depthwise=depthwise,
            use_warp=use_warp,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self._use_channels_last = bool(optimize_cpu and self.device.type == "cpu")
        if optimize_cpu and self.device.type == "cpu":
            fuse_conv_bn_modules(self.model)
            self.model.to(memory_format=torch.channels_last)

        # Reusable batch buffers for 2 eyes (avoids per-frame allocation)
        self._batch_np = np.empty((2, 3, self.PATCH_SIZE, self.PATCH_SIZE), dtype=np.float32)
        self._batch_buf = torch.empty((2, 3, self.PATCH_SIZE, self.PATCH_SIZE), dtype=torch.float32, device=self.device)
        if self._use_channels_last:
            self._batch_buf = self._batch_buf.to(memory_format=torch.channels_last)
        self._offset_buf = torch.empty((2, 2), dtype=torch.float32, device=self.device)

        # Adaptive cache: {side: (socket_xy, offset_xy, patch_f32)}
        self._cache = {}
        self._frame_counter = 0

        self.checkpoint_meta = {
            k: v for k, v in checkpoint.items() if k != "model_state_dict"
        }

        print(f"[NeuralCorrector] Loaded {model_path} "
              f"(base={base_channels}, dw={depthwise}, warp={use_warp}, "
              f"cpu_opt={optimize_cpu}, val_loss={checkpoint.get('val_loss', 'N/A')})")

    def reset(self):
        """Clear adaptive patch cache (call on blink or face loss)."""
        self._cache.clear()
        self._frame_counter = 0

    def _build_blend_mask(self, eye, x0, y0, size):
        """Build a softly feathered mask strictly inside the open eye contour."""
        mask = np.zeros((size, size), dtype=np.float32)
        contour = eye.get("contour")
        if contour is not None and len(contour) >= 6:
            pts = np.round(
                np.array(contour, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)
            ).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1.0)
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.5)
        else:
            half = size // 2
            cv2.circle(mask, (half, half), max(6, int(eye["width"] * 0.45)), 1.0, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=4.0)
        return np.clip(mask, 0.0, 1.0)[:, :, None]

    def correct_frame(
        self,
        frame,
        eye_data,
        strength=1.0,
        cal_offset=(0.0, 0.0),
        in_place=False,
        adaptive=False,
        neural_interval=1,
        max_motion_px=2.5,
        max_offset_delta=0.03,
    ):
        """Apply batched eyelid-clipped neural correction to both eyes."""
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength <= 0.0 or eye_data.get("is_blinking", False):
            if eye_data.get("is_blinking", False):
                self.reset()
            return frame if in_place else frame.copy()

        self._frame_counter += 1
        h, w = frame.shape[:2]
        half = self.PATCH_SIZE // 2
        cal_x, cal_y = float(cal_offset[0]), float(cal_offset[1])

        jobs = []
        for side in ("left", "right"):
            eye = eye_data[f"{side}_eye"]
            eye_width = float(eye["width"])
            if eye_width < 15:
                continue

            pupil = np.asarray(eye["iris"], dtype=np.float32)
            socket = np.asarray(eye["center"], dtype=np.float32)
            offset_x = (pupil[0] - socket[0]) / (eye_width + 1e-6) - cal_x
            offset_y = (pupil[1] - socket[1]) / (eye_width + 1e-6) - cal_y
            offset = np.array([offset_x, offset_y], dtype=np.float32)

            if float(np.hypot(offset_x, offset_y)) < 0.035:
                continue

            x0 = int(round(socket[0])) - half
            y0 = int(round(socket[1])) - half
            x1 = x0 + self.PATCH_SIZE
            y1 = y0 + self.PATCH_SIZE
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                continue

            jobs.append((side, eye, socket, offset, x0, y0, x1, y1))

        if not jobs:
            return frame if in_place else frame.copy()

        # Check adaptive reuse to skip redundant neural inference when eyes are steady
        can_reuse = (
            adaptive
            and neural_interval > 1
            and (self._frame_counter % neural_interval != 0)
        )
        cached_preds = None
        if can_reuse:
            all_valid = True
            preds = []
            for side, _eye, socket, offset, *_ in jobs:
                entry = self._cache.get(side)
                if entry is None:
                    all_valid = False
                    break
                prev_socket, prev_offset, prev_patch = entry
                if (
                    float(np.hypot(socket[0] - prev_socket[0], socket[1] - prev_socket[1])) > max_motion_px
                    or float(np.hypot(offset[0] - prev_offset[0], offset[1] - prev_offset[1])) > max_offset_delta
                ):
                    all_valid = False
                    break
                preds.append(prev_patch)
            if all_valid:
                cached_preds = preds

        if cached_preds is not None:
            pred_patches = cached_preds
        else:
            n = len(jobs)
            inv_255 = np.float32(1.0 / 255.0)
            for idx, (_side, _eye, _socket, offset, x0, y0, x1, y1) in enumerate(jobs):
                crop = frame[y0:y1, x0:x1]
                # Direct HWC -> CHW normalized write into reusable buffer
                self._batch_np[idx] = np.transpose(crop, (2, 0, 1))
                self._batch_np[idx] *= inv_255
                self._offset_buf[idx, 0] = float(offset[0])
                self._offset_buf[idx, 1] = float(offset[1])

            src_t = torch.from_numpy(self._batch_np[:n])
            if self.device.type == "cpu" and self._use_channels_last:
                inp = src_t.to(memory_format=torch.channels_last)
            else:
                self._batch_buf[:n].copy_(src_t)
                inp = self._batch_buf[:n]

            with torch.inference_mode():
                out_t = self.model(inp, self._offset_buf[:n])

            out_np = out_t.contiguous().cpu().numpy()
            pred_patches = []
            for idx, (side, _eye, socket, offset, *_rest) in enumerate(jobs):
                patch_f32 = np.clip(np.transpose(out_np[idx], (1, 2, 0)) * 255.0, 0.0, 255.0)
                self._cache[side] = (socket.copy(), offset.copy(), patch_f32)
                pred_patches.append(patch_f32)

        output = frame if in_place else frame.copy()
        for (_side, eye, _socket, _offset, x0, y0, x1, y1), patch_f32 in zip(jobs, pred_patches):
            mask = self._build_blend_mask(eye, x0, y0, self.PATCH_SIZE) * strength
            orig_f = output[y0:y1, x0:x1].astype(np.float32)
            blended = patch_f32 * mask + orig_f * (1.0 - mask)
            output[y0:y1, x0:x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

        return output

    def correct_frame_batch(self, frames, eye_data_list, strength=1.0, cal_offset=(0.0, 0.0)):
        if not HAS_TORCH or len(frames) == 0:
            return frames
        return [
            self.correct_frame(f, e, strength=strength, cal_offset=cal_offset)
            for f, e in zip(frames, eye_data_list)
        ]
