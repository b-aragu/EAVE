"""Eave Eye Contact — Face Detection Module (MediaPipe Tasks API).

Uses MediaPipe FaceLandmarker (mediapipe >= 1.0.0) outputting 478 landmarks
(468 face + 10 iris). Requires a verified local `face_landmarker.task` file
inside `models_dir/weights/` — never silently downloads over the network.
"""

import os
import time
import cv2
import numpy as np
import mediapipe as mp


_DEFAULT_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)
_MODEL_REL_PATH = os.path.join("weights", "face_landmarker.task")


def resolve_face_landmarker_path(models_dir=None):
    """Resolve and validate the local face_landmarker.task checkpoint path."""
    root = models_dir or _DEFAULT_MODELS_DIR
    model_path = os.path.join(root, _MODEL_REL_PATH)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"MODEL_MISSING: Required face landmark model not found at {model_path}."
        )
    if os.path.getsize(model_path) < 1024:
        raise FileNotFoundError(
            f"MODEL_MISSING: Face landmark model at {model_path} appears corrupted."
        )
    return model_path


class FaceDetector:
    """Optimized face mesh detector with iris tracking and frame skipping."""

    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145
    LEFT_IRIS_CENTER = 468
    LEFT_IRIS_CONTOUR = [469, 470, 471, 472]
    LEFT_EYE_CONTOUR = [
        33, 7, 163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246,
    ]

    RIGHT_EYE_OUTER = 362
    RIGHT_EYE_INNER = 263
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374
    RIGHT_IRIS_CENTER = 473
    RIGHT_IRIS_CONTOUR = [474, 475, 476, 477]
    RIGHT_EYE_CONTOUR = [
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398,
    ]

    def __init__(
        self,
        detection_interval=2,
        detect_scale_width=320,
        max_landmark_age_ms=120.0,
        models_dir=None,
    ):
        self.detection_interval = max(1, int(detection_interval))
        self.detect_scale_width = int(detect_scale_width) if detect_scale_width else 0
        self.max_landmark_age_ms = float(max_landmark_age_ms)

        model_path = resolve_face_landmarker_path(models_dir)

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.landmarker = FaceLandmarker.create_from_options(options)

        self.frame_count = 0
        self.last_landmarks = None
        self.last_result = None
        self._smoothed_iris = {}
        self._t0 = time.perf_counter()
        self._last_timestamp_ms = -1
        self._last_detect_ms = -1e9
        self.last_ran_detection = False

    def set_detection_params(self, detection_interval=None, detect_scale_width=None, max_landmark_age_ms=None):
        """Update detection cadence and downscaling parameters at runtime."""
        if detection_interval is not None:
            self.detection_interval = max(1, int(detection_interval))
        if detect_scale_width is not None:
            self.detect_scale_width = int(detect_scale_width) if detect_scale_width else 0
        if max_landmark_age_ms is not None:
            self.max_landmark_age_ms = float(max_landmark_age_ms)

    def detect(self, frame, now_ms=None):
        """Detect face landmarks using frame skipping and timestamp-based expiry."""
        self.frame_count += 1
        if now_ms is None:
            now_ms = (time.perf_counter() - self._t0) * 1000.0

        landmark_expired = (now_ms - self._last_detect_ms) >= self.max_landmark_age_ms
        should_detect = (
            self.last_landmarks is None
            or (self.frame_count % self.detection_interval == 0)
            or landmark_expired
        )

        if not should_detect:
            self.last_ran_detection = False
            return self.last_landmarks

        self.last_ran_detection = True

        det_frame = frame
        if self.detect_scale_width > 0 and frame.shape[1] > self.detect_scale_width:
            h, w = frame.shape[:2]
            scale = self.detect_scale_width / float(w)
            new_h = max(2, int(round(h * scale)))
            det_frame = cv2.resize(frame, (self.detect_scale_width, new_h), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(now_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        try:
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as e:
            print(f"[FaceDetector] Detection error: {e}")
            return None

        self._last_detect_ms = now_ms

        if result.face_landmarks and len(result.face_landmarks) > 0:
            face_landmarks = result.face_landmarks[0]
            self._smooth_iris_landmarks(face_landmarks)
            self.last_landmarks = face_landmarks
            self.last_result = result
            return face_landmarks

        self.last_landmarks = None
        self.last_result = None
        self._smoothed_iris.clear()
        return None

    def get_eye_data(self, landmarks, frame_shape):
        """Extract eye landmarks, contours, blink state, and iris offsets."""
        h, w = frame_shape[:2]

        def pt(idx):
            lm = landmarks[idx]
            return np.array([lm.x * w, lm.y * h])

        left_outer = pt(self.LEFT_EYE_OUTER)
        left_inner = pt(self.LEFT_EYE_INNER)
        left_top = pt(self.LEFT_EYE_TOP)
        left_bottom = pt(self.LEFT_EYE_BOTTOM)
        left_iris = pt(self.LEFT_IRIS_CENTER)
        left_center = (left_outer + left_inner) / 2
        left_width = np.linalg.norm(left_inner - left_outer)
        left_height = np.linalg.norm(left_bottom - left_top)

        right_outer = pt(self.RIGHT_EYE_OUTER)
        right_inner = pt(self.RIGHT_EYE_INNER)
        right_top = pt(self.RIGHT_EYE_TOP)
        right_bottom = pt(self.RIGHT_EYE_BOTTOM)
        right_iris = pt(self.RIGHT_IRIS_CENTER)
        right_center = (right_outer + right_inner) / 2
        right_width = np.linalg.norm(right_inner - right_outer)
        right_height = np.linalg.norm(right_bottom - right_top)

        left_iris_contour = np.array([pt(i) for i in self.LEFT_IRIS_CONTOUR])
        right_iris_contour = np.array([pt(i) for i in self.RIGHT_IRIS_CONTOUR])

        left_eye_contour = np.array([pt(i) for i in self.LEFT_EYE_CONTOUR], dtype=np.float32)
        right_eye_contour = np.array([pt(i) for i in self.RIGHT_EYE_CONTOUR], dtype=np.float32)

        left_eye_ratio = left_height / (left_width + 1e-6)
        right_eye_ratio = right_height / (right_width + 1e-6)
        avg_eye_ratio = (left_eye_ratio + right_eye_ratio) / 2
        is_blinking = (avg_eye_ratio < 0.19) or (min(left_eye_ratio, right_eye_ratio) < 0.16)

        left_offset_x = (left_iris[0] - left_center[0]) / (left_width + 1e-6)
        left_offset_y = (left_iris[1] - left_center[1]) / (left_width + 1e-6)
        right_offset_x = (right_iris[0] - right_center[0]) / (right_width + 1e-6)
        right_offset_y = (right_iris[1] - right_center[1]) / (right_width + 1e-6)

        return {
            "left_eye": {
                "outer": left_outer,
                "inner": left_inner,
                "top": left_top,
                "bottom": left_bottom,
                "center": left_center,
                "iris": left_iris,
                "iris_contour": left_iris_contour,
                "contour": left_eye_contour,
                "width": left_width,
                "height": left_height,
                "offset_x": left_offset_x,
                "offset_y": left_offset_y,
            },
            "right_eye": {
                "outer": right_outer,
                "inner": right_inner,
                "top": right_top,
                "bottom": right_bottom,
                "center": right_center,
                "iris": right_iris,
                "iris_contour": right_iris_contour,
                "contour": right_eye_contour,
                "width": right_width,
                "height": right_height,
                "offset_x": right_offset_x,
                "offset_y": right_offset_y,
            },
            "is_blinking": is_blinking,
            "eye_ratio": avg_eye_ratio,
        }

    def draw_landmarks(self, frame, landmarks):
        """Draw face mesh eye landmarks for debug views."""
        h, w = frame.shape[:2]
        output = frame.copy()

        key_indices = [
            self.LEFT_EYE_OUTER, self.LEFT_EYE_INNER,
            self.LEFT_EYE_TOP, self.LEFT_EYE_BOTTOM,
            self.LEFT_IRIS_CENTER,
            self.RIGHT_EYE_OUTER, self.RIGHT_EYE_INNER,
            self.RIGHT_EYE_TOP, self.RIGHT_EYE_BOTTOM,
            self.RIGHT_IRIS_CENTER,
        ]

        for idx in key_indices:
            lm = landmarks[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            color = (0, 255, 0) if idx in [self.LEFT_IRIS_CENTER, self.RIGHT_IRIS_CENTER] else (0, 200, 255)
            cv2.circle(output, (x, y), 3, color, -1)

        left_eye_pts = np.array([
            [int(landmarks[i].x * w), int(landmarks[i].y * h)]
            for i in [33, 160, 158, 133, 153, 144, 145, 159]
        ], np.int32)
        cv2.polylines(output, [left_eye_pts], True, (0, 200, 255), 1)

        right_eye_pts = np.array([
            [int(landmarks[i].x * w), int(landmarks[i].y * h)]
            for i in [362, 387, 385, 263, 380, 373, 374, 386]
        ], np.int32)
        cv2.polylines(output, [right_eye_pts], True, (0, 200, 255), 1)

        return output

    def _smooth_iris_landmarks(self, landmarks, alpha=0.5):
        """Apply EMA smoothing to iris landmarks to reduce jitter."""
        iris_indices = [468, 469, 470, 471, 472, 473, 474, 475, 476, 477]
        for idx in iris_indices:
            lm = landmarks[idx]
            if idx in self._smoothed_iris:
                prev = self._smoothed_iris[idx]
                new_x = alpha * prev[0] + (1 - alpha) * lm.x
                new_y = alpha * prev[1] + (1 - alpha) * lm.y
                lm.x = new_x
                lm.y = new_y
                self._smoothed_iris[idx] = (new_x, new_y)
            else:
                self._smoothed_iris[idx] = (lm.x, lm.y)

    def cleanup(self):
        if hasattr(self, "landmarker") and self.landmarker:
            self.landmarker.close()
