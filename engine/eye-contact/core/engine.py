"""Eave Eye Contact — Headless Gaze Correction Engine.

Encapsulates face detection, gaze estimation, geometric/neural correction,
eye-ROI temporal blending, profiling, model verification, and virtual camera
output with zero UI framework dependencies.
"""

import hashlib
import importlib.util
import json
import os
import sys
import time
import cv2
import numpy as np

from core.presets import PERFORMANCE_PRESETS
from core.eye_corrector import EyeCorrector, EyeTemporalSmoother
from core.face_detector import FaceDetector
from core.gaze_estimator import GeometricGazeEstimator
from core.performance import PipelineProfiler

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NEURAL = HAS_TORCH


def _configure_torch_threads(num_threads=2, interop_threads=1):
    """Configure PyTorch CPU threads only if torch is already imported."""
    if "torch" not in sys.modules:
        return
    try:
        from core.neural_corrector import configure_cpu_threads
        configure_cpu_threads(num_threads=num_threads, interop_threads=interop_threads)
    except Exception:
        pass


def verify_models_manifest(models_dir):
    """Verify SHA-256 checksums of all models listed in manifest.json."""
    manifest_path = os.path.join(models_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return {"ok": False, "missing": ["manifest.json"], "mismatched": []}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception:
        return {"ok": False, "missing": ["manifest.json"], "mismatched": []}

    missing = []
    mismatched = []
    models = manifest.get("models", {})
    for rel, meta in models.items():
        full = os.path.join(models_dir, rel)
        if not os.path.isfile(full):
            missing.append(rel)
            continue
        expected_hash = meta.get("sha256")
        if expected_hash:
            h = hashlib.sha256()
            with open(full, "rb") as mf:
                for chunk in iter(lambda: mf.read(65536), b""):
                    h.update(chunk)
            if h.hexdigest() != expected_hash:
                mismatched.append(rel)

    return {
        "ok": len(missing) == 0 and len(mismatched) == 0,
        "missing": missing,
        "mismatched": mismatched,
    }


class GazeEngine:
    """Thread-safe core gaze-correction pipeline with preset & lazy model loading."""

    def __init__(self, config=None, base_dir=None, models_dir=None, user_models_dir=None, load_models=True):
        self.config = dict(config or {})
        self.base_dir = base_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.models_dir = models_dir or os.path.join(self.base_dir, "models")
        self.user_models_dir = user_models_dir

        preset_id = self.config.get("performance_preset", "balanced")
        if preset_id not in PERFORMANCE_PRESETS:
            preset_id = "balanced"
        preset = PERFORMANCE_PRESETS[preset_id]
        self.preset_id = preset_id

        try:
            cv2.setNumThreads(int(preset.get("cv2_threads", 2)))
        except Exception:
            pass
        _configure_torch_threads(num_threads=int(preset.get("torch_threads", 2)), interop_threads=1)

        self.profiler = PipelineProfiler(
            enabled=bool(self.config.get("profiler_enabled", False)),
            summary_interval_s=5.0,
        )

        self.face_detector = FaceDetector(
            detection_interval=int(self.config.get("detection_interval", preset["detection_interval"])),
            detect_scale_width=int(self.config.get("detect_scale_width", preset["detect_scale_width"])),
            max_landmark_age_ms=float(self.config.get("max_landmark_age_ms", preset["max_landmark_age_ms"])),
            models_dir=self.models_dir,
        )
        self.gaze_estimator = GeometricGazeEstimator(
            ema_alpha=0.6,
            look_at_camera_threshold=0.15,
        )

        # Restore persisted calibration offset when supplied by Eave settings.
        cal = self.config.get("calibration_offset")
        if isinstance(cal, dict):
            self.set_calibration_offset(cal.get("yaw", 0.0), cal.get("pitch", 0.0))

        self._load_models_allowed = bool(load_models)
        self._segmenter = None
        self._segmenter_attempted = False
        self.neural_corrector = None
        self._neural_attempted = False
        self.model_loading = False
        self.model_load_error = None

        if self._load_models_allowed and preset.get("use_segmenter", False):
            self._ensure_segmenter_loaded()

        self.eye_corrector = EyeCorrector(
            strength=float(self.config.get("correction_strength", 0.85)),
            amplification=float(self.config.get("amplification", 1.0)),
            attention_offset=float(self.config.get("attention_offset", 0.0)),
            segmenter=self._segmenter if preset.get("use_segmenter", False) else None,
        )
        self.temporal_smoother = EyeTemporalSmoother(alpha=0.72, max_shift_px=6.0, pad_px=8)

        if self._load_models_allowed and preset.get("use_neural", False):
            self._ensure_neural_loaded(num_threads=int(preset.get("torch_threads", 2)))

        self.correction_enabled = bool(self.config.get("enabled", True))
        self.show_landmarks = bool(self.config.get("show_landmarks", False))
        self.use_neural = bool(preset.get("use_neural", False) and self.neural_corrector is not None)
        self.adaptive_neural = bool(self.config.get("adaptive_neural", preset["adaptive_neural"]))
        self.neural_interval = max(1, int(self.config.get("neural_interval", preset["neural_interval"])))
        self.temporal_blend = bool(preset.get("temporal_blend", True))
        self.calibrating = False

        self._over_budget_streak = 0
        self._under_budget_streak = 0
        self._budget_throttled = False

        self._virtcam = None
        self._virtcam_device = self.config.get("virtcam_device", "/dev/video10")
        self._virtcam_size = tuple(self.config.get("processing_resolution", [640, 480]))

    def _resolve_neural_model_path(self):
        """Prefer user's personalized model when present, falling back to bundled default."""
        if self.user_models_dir:
            user_path = os.path.join(self.user_models_dir, "gaze_correction.pth")
            if os.path.isfile(user_path):
                return user_path, "personalized"
        bundled_path = os.path.join(self.models_dir, "gaze_correction.pth")
        if os.path.isfile(bundled_path):
            return bundled_path, "bundled"
        return None, "missing"

    def get_neural_model_info(self):
        """Return lightweight metadata without importing PyTorch."""
        path, source = self._resolve_neural_model_path()
        info = {"source": source}
        if source == "personalized" and path:
            from core.trainer import read_model_meta_sidecar
            meta = read_model_meta_sidecar(path)
            if meta:
                for key in (
                    "num_pairs",
                    "val_loss",
                    "baseline_loss",
                    "improvement_pct",
                    "sharpness_ratio",
                    "quality_grade",
                    "coverage",
                    "epochs",
                    "warm_started",
                    "trained_at",
                ):
                    if key in meta:
                        info[key] = meta[key]
        elif self.neural_corrector is not None and isinstance(self.neural_corrector.checkpoint_meta, dict):
            meta = self.neural_corrector.checkpoint_meta
            for key in (
                "num_pairs",
                "val_loss",
                "baseline_loss",
                "improvement_pct",
                "sharpness_ratio",
                "quality_grade",
                "coverage",
                "epochs",
                "warm_started",
                "trained_at",
            ):
                if key in meta:
                    info[key] = meta[key]
        return info

    @property
    def neural_available(self):
        path, _source = self._resolve_neural_model_path()
        return (self.neural_corrector is not None) or (
            self._load_models_allowed
            and HAS_NEURAL
            and path is not None
        )

    @property
    def neural_loaded(self):
        return self.neural_corrector is not None

    @property
    def segmenter_available(self):
        return (self._segmenter is not None) or (
            self._load_models_allowed
            and HAS_TORCH
            and os.path.isfile(os.path.join(self.models_dir, "iris_segmenter.pth"))
        )

    @property
    def segmenter_loaded(self):
        return self._segmenter is not None

    def set_calibration_offset(self, yaw, pitch):
        try:
            y = float(np.clip(float(yaw), -0.5, 0.5))
            p = float(np.clip(float(pitch), -0.5, 0.5))
        except (TypeError, ValueError):
            y, p = 0.0, 0.0
        self.gaze_estimator.calibration_offset_yaw = y
        self.gaze_estimator.calibration_offset_pitch = p

    def get_calibration_offset(self):
        return {
            "yaw": round(float(self.gaze_estimator.calibration_offset_yaw), 6),
            "pitch": round(float(self.gaze_estimator.calibration_offset_pitch), 6),
        }

    def _ensure_segmenter_loaded(self, force=False):
        if not self._load_models_allowed:
            return None
        if self._segmenter is not None and not force:
            return self._segmenter
        if self._segmenter_attempted and not force:
            return None
        self._segmenter_attempted = True
        self._segmenter = self._try_load_clipped_segmenter()
        return self._segmenter

    def load_neural_model(self, num_threads=None, force=False):
        """Load PyTorch & DeepWarp neural corrector (safe to call from a background thread)."""
        if not self._load_models_allowed:
            return None, "Neural model loading is disabled."
        if self.neural_corrector is not None and not force:
            return self.neural_corrector, None
        model_path, _source = self._resolve_neural_model_path()
        if not HAS_NEURAL:
            return None, "PyTorch is not installed in the Eye Contact runtime."
        if not model_path:
            return None, "Neural checkpoint missing."
        if num_threads is None:
            preset = PERFORMANCE_PRESETS.get(self.preset_id, PERFORMANCE_PRESETS["balanced"])
            num_threads = int(preset.get("torch_threads", 2))
        try:
            from core.neural_corrector import NeuralCorrector
            nc = NeuralCorrector(model_path, num_threads=num_threads, optimize_cpu=True)
            return nc, None
        except Exception as e:
            return None, str(e)

    def reload_neural_model(self):
        """Force-reload the active neural model (e.g. right after personal training)."""
        preset = PERFORMANCE_PRESETS.get(self.preset_id, PERFORMANCE_PRESETS["balanced"])
        nc, err = self.load_neural_model(num_threads=int(preset.get("torch_threads", 2)), force=True)
        if nc is not None:
            self.neural_corrector = nc
            self.neural_corrector.reset()
            self.model_load_error = None
            return True, None
        self.model_load_error = err
        return False, err

    def reset_personal_neural_model(self):
        """Delete user's personalized model & sidecar and revert to bundled default."""
        removed = False
        if self.user_models_dir:
            for name in ("gaze_correction.pth", "gaze_correction.meta.json", "personal_pairs.npz"):
                target = os.path.join(self.user_models_dir, name)
                if os.path.isfile(target):
                    try:
                        os.unlink(target)
                        removed = True
                    except OSError:
                        pass
        if self.neural_corrector is not None:
            ok, _err = self.reload_neural_model()
            if not ok:
                self.neural_corrector = None
                self.use_neural = False
        return removed

    def _ensure_neural_loaded(self, num_threads=None, force=False):
        if not self._load_models_allowed:
            return None
        if self.neural_corrector is not None and not force:
            return self.neural_corrector
        if self._neural_attempted and not force:
            return None
        self._neural_attempted = True
        nc, err = self.load_neural_model(num_threads=num_threads, force=force)
        if nc is not None:
            self.neural_corrector = nc
            self.model_load_error = None
        else:
            self.model_load_error = err
        return nc

    def _try_load_clipped_segmenter(self):
        seg_path = os.path.join(self.models_dir, "iris_segmenter.pth")
        if not (HAS_TORCH and os.path.isfile(seg_path)):
            return None
        try:
            import torch
            from core.iris_segmenter import IrisSegmenter
            ck = torch.load(seg_path, map_location="cpu", weights_only=False)
            if ck.get("clipped", False):
                return IrisSegmenter(seg_path)
        except Exception as e:
            print(f"[GazeEngine] Segmenter unavailable: {e}")
        return None

    def apply_preset(self, preset_id, load_neural_now=True):
        """Apply a named CPU performance preset safely at runtime."""
        if preset_id not in PERFORMANCE_PRESETS:
            return False
        preset = PERFORMANCE_PRESETS[preset_id]
        self.preset_id = preset_id

        try:
            cv2.setNumThreads(int(preset.get("cv2_threads", 2)))
        except Exception:
            pass
        _configure_torch_threads(num_threads=int(preset.get("torch_threads", 2)), interop_threads=1)

        self.face_detector.set_detection_params(
            detection_interval=preset["detection_interval"],
            detect_scale_width=preset["detect_scale_width"],
            max_landmark_age_ms=preset["max_landmark_age_ms"],
        )
        if preset.get("use_segmenter", False):
            self._ensure_segmenter_loaded()
            self.eye_corrector._segmenter = self._segmenter
        else:
            self.eye_corrector._segmenter = None
        self.adaptive_neural = bool(preset.get("adaptive_neural", True))
        self.neural_interval = max(1, int(preset.get("neural_interval", 1)))
        self.temporal_blend = bool(preset.get("temporal_blend", True))
        if preset.get("use_neural", False) and load_neural_now:
            self._ensure_neural_loaded(num_threads=int(preset.get("torch_threads", 2)))
        self.use_neural = bool(preset.get("use_neural", False) and self.neural_corrector is not None)

        self.config["performance_preset"] = preset_id
        self.config["detection_interval"] = preset["detection_interval"]
        self.config["detect_scale_width"] = preset["detect_scale_width"]
        self.config["max_landmark_age_ms"] = preset["max_landmark_age_ms"]
        self.config["adaptive_neural"] = self.adaptive_neural
        self.config["neural_interval"] = self.neural_interval
        self.config["preview_fps_cap"] = preset["preview_fps_cap"]
        return True

    def set_params(self, strength=None, amplification=None, attention_offset=None,
                   adaptive_neural=None, neural_interval=None):
        if strength is not None:
            self.eye_corrector.strength = float(strength)
            self.config["correction_strength"] = self.eye_corrector.strength
        if amplification is not None:
            self.eye_corrector.amplification = float(amplification)
            self.config["amplification"] = self.eye_corrector.amplification
        if attention_offset is not None:
            self.eye_corrector.attention_offset = float(np.clip(attention_offset, -0.5, 0.5))
            self.config["attention_offset"] = self.eye_corrector.attention_offset
        if adaptive_neural is not None:
            self.adaptive_neural = bool(adaptive_neural)
            self.config["adaptive_neural"] = self.adaptive_neural
        if neural_interval is not None:
            self.neural_interval = max(1, int(neural_interval))
            self.config["neural_interval"] = self.neural_interval

    def set_use_neural(self, use_neural, load_neural_now=True):
        if use_neural and load_neural_now:
            self._ensure_neural_loaded()
        self.use_neural = bool(use_neural and self.neural_corrector is not None)
        if not self.use_neural and self.neural_corrector is not None:
            self.neural_corrector.reset()

    def set_segmenter_enabled(self, enabled):
        if enabled:
            self._ensure_segmenter_loaded()
        self.eye_corrector._segmenter = self._segmenter if (enabled and self._segmenter is not None) else None

    def start_calibration(self):
        self.gaze_estimator.start_calibration()
        self.calibrating = True

    def finish_calibration(self):
        self.calibrating = False
        return self.gaze_estimator.finish_calibration()

    def reset_calibration(self):
        self.gaze_estimator.calibration_offset_yaw = 0.0
        self.gaze_estimator.calibration_offset_pitch = 0.0
        self.gaze_estimator.reset()
        self.eye_corrector.reset()
        if self.neural_corrector is not None:
            self.neural_corrector.reset()
        self.temporal_smoother.reset()

    def start_virtcam(self, device=None, width=640, height=480, fps=30):
        self.stop_virtcam()
        import pyvirtualcam
        target_dev = device or self.config.get("virtcam_device", "/dev/video10")
        cam = pyvirtualcam.Camera(
            width=int(width),
            height=int(height),
            fps=int(fps),
            fmt=pyvirtualcam.PixelFormat.BGR,
            device=target_dev,
        )
        self._virtcam = cam
        self._virtcam_device = cam.device
        self._virtcam_size = (int(width), int(height))
        return cam.device

    def stop_virtcam(self):
        if self._virtcam is not None:
            try:
                self._virtcam.close()
            except Exception:
                pass
            self._virtcam = None

    @property
    def virtcam_active(self):
        return self._virtcam is not None

    @property
    def virtcam_device(self):
        return self._virtcam_device

    def send_virtcam(self, frame):
        if self._virtcam is None:
            return
        t0 = time.perf_counter()
        try:
            tw, th = self._virtcam_size
            out = frame if (frame.shape[1] == tw and frame.shape[0] == th) else cv2.resize(frame, (tw, th))
            self._virtcam.send(out)
            self.profiler.tick("virtcam")
        except Exception:
            pass
        if self.profiler.enabled:
            self.profiler.record("virtcam", (time.perf_counter() - t0) * 1000.0)

    def process_frame(self, raw_frame, queue_delay_ms=0.0, collect_debug=False):
        """Process one camera frame and return (display_frame, eye_data, gaze_info, debug_info)."""
        prof = self.profiler
        do_prof = prof.enabled
        t_start = time.perf_counter()
        if do_prof and queue_delay_ms > 0.0:
            prof.record("queue_delay", queue_delay_ms)

        t0 = time.perf_counter() if do_prof else 0.0
        landmarks = self.face_detector.detect(raw_frame)
        if do_prof and self.face_detector.last_ran_detection:
            prof.record("face_detect", (time.perf_counter() - t0) * 1000.0)

        if landmarks is None:
            self.eye_corrector.reset()
            if self.neural_corrector is not None:
                self.neural_corrector.reset()
            self.temporal_smoother.reset()
            if do_prof:
                prof.tick("processed")
                prof.record("total_process", (time.perf_counter() - t_start) * 1000.0)
                prof.maybe_log_summary()
            return raw_frame, None, None, None

        t0 = time.perf_counter() if do_prof else 0.0
        eye_data = self.face_detector.get_eye_data(landmarks, raw_frame.shape)
        if do_prof:
            prof.record("landmarks", (time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter() if do_prof else 0.0
        gaze = self.gaze_estimator.estimate(eye_data)
        if do_prof:
            prof.record("gaze", (time.perf_counter() - t0) * 1000.0)

        cal_offset = (
            self.gaze_estimator.calibration_offset_yaw,
            self.gaze_estimator.calibration_offset_pitch,
        )

        need_modify = (
            (self.correction_enabled and not eye_data["is_blinking"])
            or self.show_landmarks
        )
        display_frame = raw_frame.copy() if need_modify else raw_frame
        debug_info = None

        if self.correction_enabled and not eye_data["is_blinking"]:
            used_neural = False
            if self.use_neural and self.neural_corrector is not None:
                t0 = time.perf_counter() if do_prof else 0.0
                effective_interval = max(self.neural_interval, 2) if self._budget_throttled else self.neural_interval
                try:
                    self.neural_corrector.correct_frame(
                        display_frame,
                        eye_data,
                        strength=self.eye_corrector.strength,
                        cal_offset=cal_offset,
                        in_place=True,
                        adaptive=(self.adaptive_neural or self._budget_throttled),
                        neural_interval=effective_interval,
                    )
                    used_neural = True
                    if do_prof:
                        prof.record("neural", (time.perf_counter() - t0) * 1000.0)
                except Exception:
                    prof.record_fallback()
                    used_neural = False

            if not used_neural:
                t0 = time.perf_counter() if do_prof else 0.0
                self.eye_corrector.correct_frame(
                    display_frame, eye_data, cal_offset=cal_offset, in_place=True
                )
                if do_prof:
                    prof.record("geometric", (time.perf_counter() - t0) * 1000.0)
                if collect_debug:
                    debug_info = {
                        "left": self.eye_corrector.get_debug_info(eye_data, "left", cal_offset=cal_offset),
                        "right": self.eye_corrector.get_debug_info(eye_data, "right", cal_offset=cal_offset),
                    }

            if self.temporal_blend:
                t0 = time.perf_counter() if do_prof else 0.0
                self.temporal_smoother.apply(display_frame, eye_data)
                if do_prof:
                    prof.record("blend", (time.perf_counter() - t0) * 1000.0)
        elif eye_data["is_blinking"]:
            self.eye_corrector.reset()
            if self.neural_corrector is not None:
                self.neural_corrector.reset()
            self.temporal_smoother.reset()

        if self.show_landmarks:
            display_frame = self.face_detector.draw_landmarks(display_frame, landmarks)

        if self.calibrating:
            self.gaze_estimator.add_calibration_sample(eye_data)

        gaze_info = {
            "yaw": gaze.yaw,
            "pitch": gaze.pitch,
            "is_looking_at_camera": gaze.is_looking_at_camera,
        }

        total_ms = (time.perf_counter() - t_start) * 1000.0
        if self.use_neural:
            if total_ms > 50.0:
                self._over_budget_streak += 1
                self._under_budget_streak = 0
                if self._over_budget_streak >= 5:
                    self._budget_throttled = True
            elif total_ms < 35.0:
                self._under_budget_streak += 1
                self._over_budget_streak = 0
                if self._under_budget_streak >= 15:
                    self._budget_throttled = False
        else:
            self._over_budget_streak = 0
            self._under_budget_streak = 0
            self._budget_throttled = False

        if do_prof:
            prof.tick("processed")
            prof.record("total_process", total_ms)
            prof.maybe_log_summary()

        return display_frame, eye_data, gaze_info, debug_info

    def get_status(self):
        snap = self.profiler.snapshot()
        cal_off = self.get_calibration_offset()
        return {
            "enabled": self.correction_enabled,
            "preset": self.preset_id,
            "mode": "neural" if self.use_neural else "geometric",
            "neural_available": self.neural_available,
            "neural_loaded": self.neural_loaded,
            "neural_model_info": self.get_neural_model_info(),
            "segmenter_available": self.segmenter_available,
            "segmenter_loaded": self.segmenter_loaded,
            "model_loading": self.model_loading,
            "model_load_error": self.model_load_error,
            "virtcam_active": self.virtcam_active,
            "virtcam_device": self.virtcam_device,
            "calibrating": self.calibrating,
            "calibration_samples": (
                len(self.gaze_estimator._calibration_samples) if self.calibrating else 0
            ),
            "calibrated": abs(cal_off["yaw"]) > 0.001 or abs(cal_off["pitch"]) > 0.001,
            "calibration_offset": cal_off,
            "strength": self.eye_corrector.strength,
            "amplification": self.eye_corrector.amplification,
            "attention_offset": self.eye_corrector.attention_offset,
            "adaptive_neural": self.adaptive_neural,
            "neural_interval": self.neural_interval,
            "budget_throttled": self._budget_throttled,
            "hardware": {
                "cpu_count": os.cpu_count() or 1,
                "device": (
                    str(self.neural_corrector.device)
                    if self.neural_corrector is not None
                    else "cpu"
                ),
            },
            "metrics": snap,
        }

    def cleanup(self):
        self.stop_virtcam()
        self.face_detector.cleanup()
