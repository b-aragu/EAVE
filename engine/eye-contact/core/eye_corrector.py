"""Eye gaze correction via eyelid-clipped iris transplant.

Extracts the iris around the detected pupil center, smoothly fills the vacated
region with sampled sclera strictly inside the open eye contour, and pastes the
iris at the target position clipped to the same open eye contour.
"""

import cv2
import numpy as np

# Default: exact eye center (0.0). Calibration handles individual offsets.
DEFAULT_ATTENTION_OFFSET = 0.0
# Iris radius as fraction of eye width (fallback if landmarks not available)
IRIS_RADIUS_FRAC = 0.24
# Minimum iris radius in pixels
MIN_IRIS_RADIUS = 5
# Maximum iris radius as fraction of eye width
MAX_IRIS_RADIUS_FRAC = 0.32


class EyeCorrector:
    """Transplant iris toward calibrated eye center with eyelid clipping & EMA smoothing.

    Optionally uses an IrisSegmenter for mask refinement when its predicted mask
    passes geometric sanity checks relative to the detected iris landmarks.
    """

    def __init__(self, strength=0.6, max_shift=40.0, smoothing=0.5,
                 amplification=1.0, segmenter=None, attention_offset=DEFAULT_ATTENTION_OFFSET, **_kwargs):
        self._strength = float(np.clip(strength, 0.0, 1.0))
        self._max_shift = float(max(0.0, max_shift))
        self._smoothing = float(np.clip(smoothing, 0.0, 0.98))
        self.amplification = float(max(0.0, amplification))
        self.attention_offset = float(np.clip(attention_offset, -0.5, 0.5))
        self._shift_ema = {}
        self._segmenter = segmenter  # Optional IrisSegmenter instance

    @property
    def strength(self):
        return self._strength

    @strength.setter
    def strength(self, value):
        self._strength = float(np.clip(value, 0.0, 1.0))

    def reset(self):
        """Clear temporal smoothing state (call when face is lost or blinking)."""
        self._shift_ema.clear()

    def correct_frame(self, frame, eye_data, cal_offset=(0.0, 0.0), in_place=False):
        """Apply eyelid-clipped iris transplant to both eyes."""
        if self._strength <= 0.0 or eye_data.get("is_blinking", False):
            if eye_data.get("is_blinking", False):
                self.reset()
            return frame if in_place else frame.copy()

        # Run segmenter at most once per frame (instead of once per eye)
        seg_results = None
        if self._segmenter is not None:
            try:
                seg_results = self._segmenter.segment_and_extract(frame, eye_data)
            except Exception:
                seg_results = None

        output = frame if in_place else frame.copy()
        for side in ("left", "right"):
            side_seg = seg_results.get(side) if seg_results else None
            output = self._transplant_iris(
                output, eye_data, side, cal_offset=cal_offset, seg_result=side_seg
            )
        return output

    def _compute_shift(self, eye_data, side, cal_offset=(0.0, 0.0), update_state=False):
        """Compute gaze correction anchor, raw shift, and smoothed shift.

        Calibration offsets adjust the target *anchor*, never the physical
        detected iris location used for pixel extraction.
        """
        eye = eye_data[f"{side}_eye"]
        pupil = np.array(eye["iris"], dtype=np.float32)
        socket = np.array(eye["center"], dtype=np.float32)
        eye_width = float(eye["width"])

        if eye_width < 10 or eye_data.get("is_blinking", False):
            return None

        cal_x, cal_y = float(cal_offset[0]), float(cal_offset[1])
        anchor = np.array([
            socket[0] + cal_x * eye_width,
            socket[1] + (cal_y + self.attention_offset) * eye_width,
        ], dtype=np.float32)

        # Raw shift from current iris position toward target anchor
        raw_shift = (anchor - pupil) * self._strength * self.amplification

        # Clamp target position inside the natural eye opening (<= 32% of eye width from center)
        new_pos = pupil + raw_shift
        offset_from_center = new_pos - socket
        max_offset = eye_width * 0.32
        dist_from_center = float(np.linalg.norm(offset_from_center))
        if dist_from_center > max_offset and dist_from_center > 0:
            clamped_pos = socket + offset_from_center * (max_offset / dist_from_center)
            raw_shift = clamped_pos - pupil

        # Cap maximum pixel displacement
        raw_norm = float(np.linalg.norm(raw_shift))
        if raw_norm > self._max_shift and raw_norm > 0:
            raw_shift = raw_shift * (self._max_shift / raw_norm)

        # EMA smoothing across frames (no artificial minimum jump)
        prev = self._shift_ema.get(side)
        if prev is None:
            shift = raw_shift.astype(np.float32)
        else:
            shift = (self._smoothing * prev + (1.0 - self._smoothing) * raw_shift).astype(np.float32)

        norm = float(np.linalg.norm(shift))
        if norm > self._max_shift and norm > 0:
            shift = shift * (self._max_shift / norm)

        if update_state:
            self._shift_ema[side] = shift

        return {
            "pupil": pupil,
            "anchor": anchor,
            "raw_shift": raw_shift,
            "shift": shift,
            "actual_target": pupil + shift,
            "strength": self._strength,
            "amplification": self.amplification,
            "attention_offset": self.attention_offset,
        }

    def get_debug_info(self, eye_data, side, cal_offset=(0.0, 0.0)):
        """Get read-only debug info matching the actual applied shift."""
        return self._compute_shift(eye_data, side, cal_offset=cal_offset, update_state=False)

    def _build_eye_roi_mask(self, eye, x0, y0, roi_w, roi_h):
        """Build a softly feathered open-eye mask in ROI coordinates."""
        mask = np.zeros((roi_h, roi_w), dtype=np.float32)
        contour = eye.get("contour")
        if contour is not None and len(contour) >= 6:
            pts = np.round(np.array(contour, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1.0)
        else:
            # Fallback ellipse from outer, inner, top, bottom landmarks
            center = np.array(eye["center"], dtype=np.float32)
            outer = np.array(eye["outer"], dtype=np.float32)
            inner = np.array(eye["inner"], dtype=np.float32)
            top = np.array(eye["top"], dtype=np.float32)
            bottom = np.array(eye["bottom"], dtype=np.float32)
            cx = int(round(center[0] - x0))
            cy = int(round((top[1] + bottom[1]) * 0.5 - y0))
            rx = max(4, int(round(np.linalg.norm(inner - outer) * 0.48)))
            ry = max(3, int(round(np.linalg.norm(bottom - top) * 0.52)))
            angle = float(np.degrees(np.arctan2(inner[1] - outer[1], inner[0] - outer[0])))
            cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)

        # Slightly feather inside the eyelids for seamless blending
        sigma = max(1.0, min(roi_w, roi_h) * 0.04)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
        return np.clip(mask, 0.0, 1.0)

    def _sample_sclera_color(self, roi_bgr, eye_mask, local_pupil, iris_r):
        """Sample natural sclera color from bright non-iris pixels inside the eye."""
        rh, rw = roi_bgr.shape[:2]
        yy, xx = np.ogrid[:rh, :rw]
        dist_sq = (xx - local_pupil[0]) ** 2 + (yy - local_pupil[1]) ** 2

        # Candidates: clearly inside the open eye AND outside the iris
        sclera_zone = (eye_mask > 0.65) & (dist_sq >= (iris_r * 1.15) ** 2)
        if int(sclera_zone.sum()) < 8:
            # Relax slightly if eye opening is narrow or iris is near a corner
            sclera_zone = (eye_mask > 0.4) & (dist_sq >= (iris_r * 0.95) ** 2)

        if int(sclera_zone.sum()) >= 6:
            pixels = roi_bgr[sclera_zone].astype(np.float32)
            # Sclera is brighter than eyelashes, crease shadows, and iris
            lum = 0.114 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.299 * pixels[:, 2]
            threshold = np.percentile(lum, 55)
            bright = pixels[lum >= threshold]
            if len(bright) >= 3:
                return np.median(bright, axis=0)
            return np.median(pixels, axis=0)

        # Last-resort fallback: brightest pixels anywhere inside the eye contour
        inside = eye_mask > 0.4
        if int(inside.sum()) >= 4:
            pixels = roi_bgr[inside].astype(np.float32)
            lum = 0.114 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.299 * pixels[:, 2]
            top_k = pixels[lum >= np.percentile(lum, 70)]
            return np.median(top_k if len(top_k) > 0 else pixels, axis=0)

        return np.array([180.0, 180.0, 185.0], dtype=np.float32)

    def _get_validated_segmenter_mask(self, seg_result, x0, y0, roi_w, roi_h, pupil, iris_r):
        """Return aligned segmenter mask in ROI coords if sane, else None."""
        if seg_result is None:
            return None
        seg_mask = seg_result.get("mask")
        seg_offset = seg_result.get("offset")
        if seg_mask is None or seg_offset is None:
            return None

        area = float((seg_mask > 0.5).sum())
        expected_area = np.pi * (iris_r ** 2)
        if area < expected_area * 0.35 or area > expected_area * 2.2:
            return None

        ys, xs = np.where(seg_mask > 0.5)
        sx0, sy0 = seg_offset
        cx_frame = sx0 + float(xs.mean())
        cy_frame = sy0 + float(ys.mean())
        # Reject masks not centered near the MediaPipe iris landmark
        if np.hypot(cx_frame - pupil[0], cy_frame - pupil[1]) > max(4.0, iris_r * 0.7):
            return None

        # Place segmenter mask into eye ROI coordinate frame
        aligned = np.zeros((roi_h, roi_w), dtype=np.float32)
        sh, sw = seg_mask.shape[:2]
        src_x0 = max(0, x0 - sx0)
        src_y0 = max(0, y0 - sy0)
        src_x1 = min(sw, x0 + roi_w - sx0)
        src_y1 = min(sh, y0 + roi_h - sy0)
        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return None

        dst_x0 = sx0 + src_x0 - x0
        dst_y0 = sy0 + src_y0 - y0
        aligned[dst_y0:dst_y0 + (src_y1 - src_y0), dst_x0:dst_x0 + (src_x1 - src_x0)] = (
            seg_mask[src_y0:src_y1, src_x0:src_x1]
        )
        return aligned

    def _transplant_iris(self, frame, eye_data, side, cal_offset=(0.0, 0.0), seg_result=None):
        """Extract iris, shift inside open eye contour, and blend cleanly."""
        info = self._compute_shift(eye_data, side, cal_offset=cal_offset, update_state=True)
        if info is None:
            return frame

        pupil = info["pupil"]
        shift = info["shift"]
        norm = float(np.linalg.norm(shift))
        if norm < 0.4:
            return frame

        eye = eye_data[f"{side}_eye"]
        h, w = frame.shape[:2]
        eye_width = float(eye["width"])
        iris_r = self._calculate_iris_radius(eye, eye_width)

        # Build a padded ROI covering the whole eye opening plus margin
        contour = eye.get("contour")
        if contour is not None and len(contour) >= 6:
            min_xy = np.min(contour, axis=0)
            max_xy = np.max(contour, axis=0)
        else:
            pts = np.array([eye["outer"], eye["inner"], eye["top"], eye["bottom"]], dtype=np.float32)
            min_xy = np.min(pts, axis=0)
            max_xy = np.max(pts, axis=0)

        pad = max(6, int(iris_r * 0.6))
        x0 = max(0, int(np.floor(min(min_xy[0], pupil[0] - iris_r))) - pad)
        y0 = max(0, int(np.floor(min(min_xy[1], pupil[1] - iris_r))) - pad)
        x1 = min(w, int(np.ceil(max(max_xy[0], pupil[0] + iris_r))) + pad)
        y1 = min(h, int(np.ceil(max(max_xy[1], pupil[1] + iris_r))) + pad)
        roi_w, roi_h = x1 - x0, y1 - y0
        if roi_w < 8 or roi_h < 8:
            return frame

        roi = frame[y0:y1, x0:x1].copy()
        eye_mask = self._build_eye_roi_mask(eye, x0, y0, roi_w, roi_h)

        # Local coordinates inside ROI
        local_src = (float(pupil[0] - x0), float(pupil[1] - y0))
        local_dst = (float(pupil[0] + shift[0] - x0), float(pupil[1] + shift[1] - y0))

        # Build source iris alpha mask (validated segmenter mask, or adaptive circle)
        iris_mask = self._get_validated_segmenter_mask(
            seg_result, x0, y0, roi_w, roi_h, pupil, iris_r
        )
        if iris_mask is None:
            iris_mask = np.zeros((roi_h, roi_w), dtype=np.float32)
            cv2.circle(
                iris_mask,
                (int(round(local_src[0])), int(round(local_src[1]))),
                iris_r,
                1.0,
                -1,
            )
            iris_mask = cv2.GaussianBlur(iris_mask, (0, 0), sigmaX=max(0.9, iris_r * 0.12))
        else:
            iris_mask = cv2.GaussianBlur(iris_mask.astype(np.float32), (0, 0), sigmaX=max(0.9, iris_r * 0.12))

        # Keep iris extraction strictly within the open eye (never copy eyelid skin onto sclera)
        iris_alpha_src = np.clip(iris_mask * eye_mask, 0.0, 1.0)

        # Step 1: Shading-preserving sclera reconstruction via local Telea inpainting.
        # Avoids flat pale circular sticker artefacts by preserving natural eyelid shading.
        inpaint_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.circle(
            inpaint_mask,
            (int(round(local_src[0])), int(round(local_src[1]))),
            max(iris_r + 2, int(round(iris_r * 1.18))),
            255,
            -1,
        )
        inpaint_mask = np.where((inpaint_mask > 0) & (eye_mask > 0.35), 255, 0).astype(np.uint8)
        if np.any(inpaint_mask):
            reconstructed = cv2.inpaint(roi, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
            fill_mask = cv2.GaussianBlur((inpaint_mask > 0).astype(np.float32), (0, 0), sigmaX=max(0.9, iris_r * 0.14))
            fill_alpha = np.clip(fill_mask * eye_mask, 0.0, 1.0)[:, :, None]
            canvas = roi.astype(np.float32) * (1.0 - fill_alpha) + reconstructed.astype(np.float32) * fill_alpha
        else:
            canvas = roi.astype(np.float32)

        # Step 2: Shift extracted iris + its alpha mask by subpixel affine warp
        dx = float(local_dst[0] - local_src[0])
        dy = float(local_dst[1] - local_src[1])
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)

        shifted_iris = np.clip(
            cv2.warpAffine(
                roi.astype(np.float32), M, (roi_w, roi_h),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            ),
            0.0,
            255.0,
        )
        shifted_alpha = cv2.warpAffine(
            iris_alpha_src, M, (roi_w, roi_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        # Step 3: Clip pasted iris strictly to the open eye contour & composite
        paste_alpha = np.clip(shifted_alpha * eye_mask, 0.0, 1.0)[:, :, None]
        composed = canvas * (1.0 - paste_alpha) + shifted_iris * paste_alpha

        # Final eyelid safety blend: guarantee pixels outside eye_mask stay untouched
        eye_mask_3 = eye_mask[:, :, None]
        final_roi = roi.astype(np.float32) * (1.0 - eye_mask_3) + composed * eye_mask_3

        frame[y0:y1, x0:x1] = np.clip(final_roi, 0, 255).astype(np.uint8)
        return frame

    def _calculate_iris_radius(self, eye, eye_width):
        """Calculate actual iris radius from MediaPipe iris contour landmarks."""
        iris_contour = eye.get("iris_contour")
        if iris_contour is not None and len(iris_contour) >= 3:
            pupil = np.array(eye["iris"], dtype=np.float32)
            distances = np.linalg.norm(np.array(iris_contour, dtype=np.float32) - pupil, axis=1)
            radius = float(np.median(distances))
            radius = np.clip(radius, MIN_IRIS_RADIUS, eye_width * MAX_IRIS_RADIUS_FRAC)
            return max(MIN_IRIS_RADIUS, int(round(radius)))

        radius = eye_width * IRIS_RADIUS_FRAC
        radius = np.clip(radius, MIN_IRIS_RADIUS, eye_width * MAX_IRIS_RADIUS_FRAC)
        return max(MIN_IRIS_RADIUS, int(round(radius)))


class EyeTemporalSmoother:
    """Lightweight eye-ROI-only temporal blending (eliminates full-frame copy/ghosting).

    Blends only padded bounding boxes around each eye (~1.5% of frame pixels)
    and automatically resets when head motion exceeds `max_shift_px`.
    """

    def __init__(self, alpha=0.72, max_shift_px=6.0, pad_px=8):
        self.alpha = float(np.clip(alpha, 0.1, 1.0))
        self.max_shift_px = float(max_shift_px)
        self.pad_px = int(pad_px)
        self._prev = {}  # {side: (x0, y0, x1, y1, roi_copy)}

    def reset(self):
        self._prev.clear()

    def apply(self, frame, eye_data):
        if eye_data is None or eye_data.get("is_blinking", False):
            self.reset()
            return frame

        h, w = frame.shape[:2]
        for side in ("left", "right"):
            eye = eye_data.get(f"{side}_eye")
            if eye is None:
                continue
            contour = eye.get("contour")
            if contour is not None and len(contour) >= 6:
                min_xy = np.min(contour, axis=0)
                max_xy = np.max(contour, axis=0)
            else:
                c = eye["center"]
                hw = eye["width"] * 0.55
                hh = max(6.0, eye["height"] * 0.7)
                min_xy = (c[0] - hw, c[1] - hh)
                max_xy = (c[0] + hw, c[1] + hh)

            x0 = max(0, int(min_xy[0]) - self.pad_px)
            y0 = max(0, int(min_xy[1]) - self.pad_px)
            x1 = min(w, int(max_xy[0]) + self.pad_px)
            y1 = min(h, int(max_xy[1]) + self.pad_px)
            if (x1 - x0) < 8 or (y1 - y0) < 8:
                continue

            roi = frame[y0:y1, x0:x1]
            prev = self._prev.get(side)
            if prev is not None:
                px0, py0, px1, py1, prev_roi = prev
                moved = abs(x0 - px0) > self.max_shift_px or abs(y0 - py0) > self.max_shift_px
                same_size = (x1 - x0) == prev_roi.shape[1] and (y1 - y0) == prev_roi.shape[0]
                if not moved and same_size:
                    cv2.addWeighted(roi, self.alpha, prev_roi, 1.0 - self.alpha, 0.0, dst=roi)
            self._prev[side] = (x0, y0, x1, y1, roi.copy())

        return frame
