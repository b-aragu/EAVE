"""Eave Eye Contact — Embedded Headless NDJSON-over-stdio Engine Service (v2.0.0).

Supervised directly by Eave's Electron main process (`src/main/video/eyeContactManager.ts`).
No open TCP ports, no competing config files, no hardcoded home-directory paths.

CLI arguments:
  --data-dir <dir>    Directory for Eave-owned lock file (`engine.lock`).
  --models-dir <dir>  Directory containing verified model checkpoints & `manifest.json`.

Protocol:
  stdin:  One JSON object per line: {"id": 1, "cmd": "...", ...}
  stdout: One JSON object per line:
    - {"event": "ready"|"metrics"|"auto_state"|"direct_webcam_detected"|"model_loading"|"error"|"camera_reconnected", ...}
    - {"id": 1, "ok": true|false, "code"?: "...", "error"?: "...", ...}

Commands:
  configure, list_devices, start, stop, set_enabled, set_camera, set_mode,
  set_preset, set_params, set_standby, set_session_active, calibrate_start,
  calibrate_stop, calibrate_reset, set_virtcam, set_profiler, get_status,
  shutdown
"""

import argparse
import base64
import glob
import json
import os
import signal
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from core.presets import get_default_config

_REAL_STDOUT = sys.stdout
_STDOUT_LOCK = threading.Lock()

# Background system daemons that probe V4L2 nodes without actually running a call.
_IGNORED_DEVICE_OPENERS = frozenset({
    "wireplumber",
    "pipewire",
    "pipewire-media",
    "gvfsd",
    "udev",
    "systemd-udevd",
})

ENGINE_VERSION = "2.0.0"


def _emit(obj):
    line = json.dumps(obj) + "\n"
    with _STDOUT_LOCK:
        _REAL_STDOUT.write(line)
        _REAL_STDOUT.flush()


def _scan_device_openers(target_paths, exclude_pid=None):
    """Single-pass /proc/<pid>/fd scan returning {path: [{'pid', 'app'}, ...]} on Linux.

    Scanning all target video nodes in one pass cuts standby I/O and CPU overhead
    roughly in half compared to calling separate scans for virtual camera and webcam.
    """
    targets = {p for p in target_paths if p}
    result = {p: [] for p in targets}
    if sys.platform != "linux" or not targets:
        return result

    me = os.getpid() if exclude_pid is None else exclude_pid
    try:
        proc_iter = os.scandir("/proc")
    except OSError:
        return result

    with proc_iter:
        for entry in proc_iter:
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            if pid == me:
                continue
            fd_dir = f"/proc/{pid}/fd"
            matched_paths = set()
            try:
                with os.scandir(fd_dir) as fds:
                    for fd in fds:
                        try:
                            target = os.readlink(fd.path)
                        except OSError:
                            continue
                        if target in targets:
                            matched_paths.add(target)
                            if len(matched_paths) == len(targets):
                                break
            except OSError:
                continue
            if not matched_paths:
                continue

            comm = "Another app"
            try:
                with open(f"/proc/{pid}/comm", "r", encoding="utf-8") as f:
                    raw = f.read().strip()
                    if raw:
                        comm = raw
            except OSError:
                pass
            if comm.lower() in _IGNORED_DEVICE_OPENERS:
                continue
            info = {"pid": pid, "app": comm}
            for mp in matched_paths:
                result[mp].append(info)
    return result


def _discover_video_devices():
    """List physical cameras and virtual cameras via sysfs without opening /dev/video*."""
    cameras = []
    virtcams = []
    if sys.platform == "linux":
        sysfs_nodes = sorted(glob.glob("/sys/class/video4linux/video*"))
        for node in sysfs_nodes:
            name = os.path.basename(node)
            if not name.startswith("video") or not name[5:].isdigit():
                continue
            idx = int(name[5:])
            dev_path = f"/dev/{name}"
            label = name
            try:
                with open(os.path.join(node, "name"), "r", encoding="utf-8") as f:
                    label = f.read().strip() or name
            except OSError:
                pass
            is_virt = False
            try:
                with open(os.path.join(node, "device", "uevent"), "r", encoding="utf-8") as f:
                    if "v4l2loopback" in f.read().lower():
                        is_virt = True
            except OSError:
                pass
            low = label.lower()
            if not is_virt and ("eave" in low or "openbroadcast" in low or "virtual" in low or "loopback" in low):
                is_virt = True
            entry = {"index": idx, "device": dev_path, "label": label}
            if is_virt:
                virtcams.append(entry)
            else:
                if idx > 0 and any(c["label"] == label and c["index"] == idx - 1 for c in cameras):
                    continue
                cameras.append(entry)
    else:
        cameras.append({"index": 0, "device": "0", "label": "Default Camera"})
    return {"cameras": cameras, "virtcams": virtcams}


class _InstanceLock:
    """Exclusive single-instance lock storing JSON {pid, started_at}."""

    def __init__(self, lock_path):
        self.path = Path(lock_path)
        self._fp = None
        self._fcntl = None
        if sys.platform != "win32":
            try:
                import fcntl
                self._fcntl = fcntl
            except ImportError:
                self._fcntl = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fp = open(self.path, "a+", encoding="utf-8")
            if self._fcntl is not None:
                self._fcntl.flock(fp.fileno(), self._fcntl.LOCK_EX | self._fcntl.LOCK_NB)
            fp.seek(0)
            fp.truncate()
            fp.write(json.dumps({"pid": os.getpid(), "started_at": time.time()}) + "\n")
            fp.flush()
            self._fp = fp
            return True
        except OSError:
            return False

    def release(self):
        if self._fp is not None:
            try:
                if self._fcntl is not None:
                    self._fcntl.flock(self._fp.fileno(), self._fcntl.LOCK_UN)
                self._fp.close()
            except OSError:
                pass
            self._fp = None
            try:
                if self.path.exists():
                    self.path.unlink()
            except OSError:
                pass


class EngineService:
    def __init__(self, data_dir, models_dir):
        if sys.platform == "linux":
            try:
                os.nice(4)
            except OSError:
                pass

        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.config = get_default_config()

        devices = _discover_video_devices()
        self._virtcam_available = len(devices["virtcams"]) > 0
        self._virtcam_label = devices["virtcams"][0]["label"] if self._virtcam_available else None
        if self._virtcam_available:
            self.config["virtcam_device"] = devices["virtcams"][0]["device"]

        with redirect_stdout(sys.stderr):
            import cv2 as _cv2
            import numpy as _np
            from core.engine import GazeEngine, verify_models_manifest
            self._cv2 = _cv2
            self._np = _np
            self._manifest_check = verify_models_manifest(str(self.models_dir))
            if not self._manifest_check["ok"] and "weights/face_landmarker.task" in self._manifest_check["missing"]:
                raise FileNotFoundError(
                    "MODEL_MISSING: Required face landmark model is missing."
                )
            self.engine = GazeEngine(
                self.config,
                base_dir=str(_SCRIPT_DIR),
                models_dir=str(self.models_dir),
                user_models_dir=str(self.data_dir / "models"),
            )

        self._running = False
        self._capturing = False
        self._cap_thread = None
        self._watch_thread = None
        self._loader_thread = None
        self._neural_desired = False
        self._lock = threading.Lock()
        self._camera_index = int(self.config.get("camera_index", 0))
        self._resolution = tuple(self.config.get("processing_resolution", [640, 480]))
        self._camera_state = "idle"  # idle | connected | disconnected | error
        self._last_device_refresh = time.perf_counter()

        # Standby auto-wake & Eave Live Interview sync state
        self._standby_enabled = bool(self.config.get("auto_activate_on_meeting", True))
        self._auto_sync_session = bool(self.config.get("auto_sync_eave_session", True))
        self._manual_hold = False
        self._session_hold = False
        self._preview_hold = False
        self._wake_reason = None  # "manual" | "virtcam_consumer" | "eave_session" | "preview" | None
        self._consumer_app = None
        self._direct_webcam_app = None
        self._standby_frame = None
        self._standby_grace_s = 3.0
        self._consumer_missing_since = None
        self._last_standby_send = 0.0
        self._last_standby_metrics = 0.0
        self._consumer_confirm_count = 0

        # Live preview state (control window only, JPEG-over-stdio)
        self._preview_enabled = False
        self._preview_compare = False
        self._preview_mirror = True
        self._preview_fps = 12
        self._last_preview_t = 0.0

        # Guided personal training state
        self._training_active = False
        self._training_collecting = False
        self._train_cancel_event = threading.Event()
        self._train_thread = None
        self._train_pairs = []
        self._train_step_pairs = 0
        self._train_step_identity = False
        self._train_cal_samples = []
        self._train_cal_offset = (0.0, 0.0)
        self._train_quality_hint = "ok"
        self._train_dataset = None
        self._last_train_sample_t = 0.0

    def _refresh_virtcam_inventory_locked(self):
        devices = _discover_video_devices()
        vlist = devices["virtcams"]
        self._virtcam_available = len(vlist) > 0
        target_dev = self.engine.virtcam_device
        matched = next((v for v in vlist if v["device"] == target_dev), None)
        if matched:
            self._virtcam_label = matched["label"]
        elif vlist:
            self._virtcam_label = vlist[0]["label"]
        else:
            self._virtcam_label = None
        self._last_device_refresh = time.perf_counter()

    def _get_standby_frame(self):
        w, h = int(self._resolution[0]), int(self._resolution[1])
        if self._standby_frame is not None and self._standby_frame.shape[:2] == (h, w):
            return self._standby_frame
        cv2 = self._cv2
        np = self._np
        frame = np.empty((h, w, 3), dtype=np.uint8)
        frame[:] = (24, 18, 16)  # #101218 BGR canvas matching Eave
        title = "Eave Camera - Standby"
        sub = "Eye contact activates when a call opens this camera"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(title, font, 0.72, 1)
        (sw, _), _ = cv2.getTextSize(sub, font, 0.44, 1)
        cx, cy = w // 2, h // 2
        cv2.circle(frame, (cx, cy - 36), 6, (246, 124, 139), -1, cv2.LINE_AA)
        cv2.putText(frame, title, (cx - tw // 2, cy + 4), font, 0.72, (240, 234, 232), 1, cv2.LINE_AA)
        cv2.putText(frame, sub, (cx - sw // 2, cy + 32), font, 0.44, (160, 152, 148), 1, cv2.LINE_AA)
        self._standby_frame = frame
        return frame

    def _ensure_virtcam_open_locked(self, device=None):
        if self.engine.virtcam_active and (not device or device == self.engine.virtcam_device):
            return self.engine.virtcam_device
        w, h = int(self._resolution[0]), int(self._resolution[1])
        dev = self.engine.start_virtcam(
            device=device or self.engine.virtcam_device,
            width=w,
            height=h,
        )
        self._virtcam_available = True
        self.engine.send_virtcam(self._get_standby_frame())
        self._last_standby_send = time.perf_counter()
        return dev

    def _send_standby_frame_locked(self):
        if self.engine.virtcam_active:
            self.engine.send_virtcam(self._get_standby_frame())
            self._last_standby_send = time.perf_counter()

    def _compute_service_mode(self):
        if self._capturing:
            return "active"
        if self._standby_enabled and self.engine.virtcam_active:
            return "standby"
        return "stopped"

    def _open_cap(self):
        cv2 = self._cv2
        backend = cv2.CAP_V4L2 if sys.platform == "linux" else (cv2.CAP_DSHOW if sys.platform == "win32" else 0)
        cap = cv2.VideoCapture(self._camera_index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        w, h = self._resolution
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        return cap

    def _capture_loop(self):
        w, h = self._resolution
        cap = self._open_cap()
        if cap is None:
            self._camera_state = "error"
            dev_path = f"/dev/video{self._camera_index}"
            openers = _scan_device_openers([dev_path], exclude_pid=os.getpid()).get(dev_path, [])
            if openers:
                holder = openers[0]["app"]
                cam_label = self._virtcam_label or "Eave Camera"
                code = "CAMERA_IN_USE"
                msg = (
                    f"Camera {self._camera_index} is in use by {holder}. "
                    f"Switch your call camera to '{cam_label}' first."
                )
            else:
                code = "CAMERA_UNAVAILABLE"
                msg = f"Cannot open camera {self._camera_index}. Check that your webcam is connected."
            _emit({"event": "error", "code": code, "message": msg})
            with self._lock:
                self._capturing = False
                self._manual_hold = False
                self._session_hold = False
                self._wake_reason = None
                self._emit_metrics_locked()
            return

        self._camera_state = "connected"
        consecutive_failures = 0
        last_metrics = time.perf_counter()

        while self._capturing:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    if self._camera_state != "disconnected":
                        self._camera_state = "disconnected"
                        _emit({
                            "event": "error",
                            "code": "CAMERA_DISCONNECTED",
                            "message": f"Camera {self._camera_index} disconnected; retrying…",
                        })
                    cap.release()
                    while self._capturing:
                        time.sleep(1.5)
                        if not self._capturing:
                            break
                        new_cap = self._open_cap()
                        if new_cap is not None:
                            cap = new_cap
                            consecutive_failures = 0
                            self._camera_state = "connected"
                            _emit({"event": "camera_reconnected", "camera_index": self._camera_index})
                            break
                else:
                    time.sleep(0.02)
                continue

            consecutive_failures = 0
            self.engine.profiler.tick("camera")
            self.engine.profiler.record("acquire", (time.perf_counter() - t0) * 1000.0)

            if frame.shape[1] != w or frame.shape[0] != h:
                frame = self._cv2.resize(frame, (w, h), interpolation=self._cv2.INTER_LINEAR)

            raw_for_preview = None
            emit_preview = None
            with redirect_stdout(sys.stderr):
                with self._lock:
                    if not self._capturing:
                        break
                    if self._preview_enabled and self._preview_compare:
                        raw_for_preview = frame.copy()
                    sample_for_train = None
                    if self._training_collecting:
                        now_s = time.perf_counter()
                        if (now_s - self._last_train_sample_t) >= 0.083:  # ~12 Hz sampling
                            self._last_train_sample_t = now_s
                            sample_for_train = frame.copy()
                    corrected, eye_data, gaze_info, _ = self.engine.process_frame(frame)
                    if self.engine.virtcam_active:
                        self.engine.send_virtcam(corrected)
                    if sample_for_train is not None and self._train_dataset is not None:
                        if eye_data is None:
                            self._train_quality_hint = "no_face"
                        else:
                            try:
                                from core.trainer import is_near_duplicate_pair
                                is_id = bool(self._train_step_identity)
                                cal_off = (0.0, 0.0) if is_id else self._train_cal_offset
                                new_items, q_reason = self._train_dataset.generate_pair(
                                    sample_for_train,
                                    eye_data,
                                    min_offset=0.0,
                                    cal_offset=cal_off,
                                    identity_mode=is_id,
                                    check_sharpness=True,
                                    return_reason=True,
                                )
                                self._train_quality_hint = q_reason
                                if new_items and is_id and not eye_data.get("is_blinking", False):
                                    for side in ("left", "right"):
                                        eye = eye_data[f"{side}_eye"]
                                        ew = float(eye["width"])
                                        if ew >= 15.0:
                                            ox = (float(eye["iris"][0]) - float(eye["center"][0])) / (ew + 1e-6)
                                            oy = (float(eye["iris"][1]) - float(eye["center"][1])) / (ew + 1e-6)
                                            self._train_cal_samples.append((ox, oy))
                                for inp_p, tgt_p, off in new_items:
                                    candidate = {"input": inp_p, "target": tgt_p, "offset": off}
                                    if not is_near_duplicate_pair(candidate, self._train_pairs):
                                        self._train_pairs.append(candidate)
                                        self._train_step_pairs += 1
                            except Exception:
                                pass
                    if self._preview_enabled:
                        now_p = time.perf_counter()
                        min_dt = 1.0 / max(4, int(self._preview_fps))
                        if (now_p - self._last_preview_t) >= min_dt:
                            self._last_preview_t = now_p
                            emit_preview = self._encode_preview_locked(
                                raw_for_preview, corrected, eye_data, gaze_info
                            )

            if emit_preview is not None:
                _emit(emit_preview)

            now = time.perf_counter()
            if (now - last_metrics) >= 1.0:
                last_metrics = now
                with self._lock:
                    status = self._status_payload()
                _emit({"event": "metrics", "data": status})

        cap.release()
        self._camera_state = "idle"

    def _encode_preview_locked(self, raw_frame, corrected_frame, eye_data, gaze_info):
        cv2 = self._cv2
        compare = bool(self._preview_compare and raw_frame is not None)
        mirror = bool(self._preview_mirror)
        if compare:
            left = cv2.resize(raw_frame, (320, 240), interpolation=cv2.INTER_AREA)
            right = cv2.resize(corrected_frame, (320, 240), interpolation=cv2.INTER_AREA)
            if mirror:
                left = cv2.flip(left, 1)
                right = cv2.flip(right, 1)
            out = self._np.hstack([left, right])
        else:
            out = cv2.flip(corrected_frame, 1) if mirror else corrected_frame
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return {
            "event": "preview_frame",
            "jpeg": b64,
            "compare": compare,
            "mirror": mirror,
            "width": int(out.shape[1]),
            "height": int(out.shape[0]),
            "gaze": {
                "face_detected": eye_data is not None,
                "blinking": bool(eye_data.get("is_blinking", False)) if eye_data is not None else False,
                "looking_at_camera": bool(gaze_info.get("is_looking_at_camera", False)) if gaze_info is not None else False,
                "yaw": round(float(gaze_info.get("yaw", 0.0)), 1) if gaze_info is not None else 0.0,
                "pitch": round(float(gaze_info.get("pitch", 0.0)), 1) if gaze_info is not None else 0.0,
            },
        }

    def _start_training_locked(self, mode="standard"):
        if self._training_active:
            return False, "Training is already running."
        from core.engine import HAS_TORCH
        if not HAS_TORCH:
            return False, "PyTorch is required for personal model training."

        if mode not in ("quick", "standard", "append"):
            mode = "standard"

        from core.eye_corrector import EyeCorrector
        from core.gaze_model import GazeCorrectionDataset
        from core.trainer import (
            personal_pairs_path,
            summarize_coverage,
            train_personal_gaze_model,
        )

        clean_corrector = EyeCorrector(strength=1.0, amplification=1.0, smoothing=0.0, segmenter=None)
        self._train_dataset = GazeCorrectionDataset(self.engine.face_detector, clean_corrector)
        self._train_pairs = []
        self._train_step_pairs = 0
        self._train_step_identity = False
        self._train_cal_samples = []
        self._train_cal_offset = (
            float(self.engine.gaze_estimator.calibration_offset_yaw),
            float(self.engine.gaze_estimator.calibration_offset_pitch),
        )
        self._train_quality_hint = "ok"
        self._train_cancel_event.clear()
        self._training_active = True
        self._training_collecting = False
        self._last_train_sample_t = 0.0

        # Ensure camera & preview are running while collecting guided frames
        self._preview_hold = True
        self._preview_enabled = True
        if not self._capturing:
            if self._virtcam_available:
                try:
                    self._ensure_virtcam_open_locked()
                except Exception:
                    self._virtcam_available = False
            if not self._wake_reason:
                self._wake_reason = "preview"
            self._start_capture()

        # (key, label, target_x, target_y, pair_quota, max_duration_s)
        if mode == "standard":
            directions = [
                ("center", "Look straight at your webcam lens", 0.50, 0.08, 28, 4.0),
                ("left", "Follow the dot — look LEFT", 0.08, 0.50, 32, 5.0),
                ("right", "Follow the dot — look RIGHT", 0.92, 0.50, 32, 5.0),
                ("up", "Follow the dot — look UP", 0.50, 0.14, 28, 4.5),
                ("down", "Follow the dot — look DOWN", 0.50, 0.88, 28, 4.5),
                ("sweep", "Turn head gently while watching the dot", 0.50, 0.32, 32, 5.0),
            ]
            max_epochs = 35
        else:
            directions = [
                ("center", "Look straight at your webcam lens", 0.50, 0.08, 18, 2.8),
                ("left", "Follow the dot — look LEFT", 0.08, 0.50, 22, 3.2),
                ("right", "Follow the dot — look RIGHT", 0.92, 0.50, 22, 3.2),
                ("up", "Follow the dot — look UP", 0.50, 0.14, 18, 2.8),
                ("down", "Follow the dot — look DOWN", 0.50, 0.88, 18, 2.8),
                ("sweep", "Turn head gently while watching the dot", 0.50, 0.32, 20, 3.2),
            ]
            max_epochs = 25 if mode == "quick" else 35

        def _worker():
            auto_cal_applied = None
            try:
                # Best-effort lazy segmenter load in worker so train_start IPC stays instant
                try:
                    seg = self.engine._ensure_segmenter_loaded()
                    if seg is not None:
                        with self._lock:
                            if self._train_dataset is not None:
                                self._train_dataset.eye_corrector._segmenter = seg
                except Exception:
                    pass

                total_steps = len(directions)
                settle_s = 0.55

                for idx, (step_key, label, tx, ty, quota, duration) in enumerate(directions):
                    if self._train_cancel_event.is_set() or not self._running:
                        _emit({
                            "event": "training_progress",
                            "phase": "cancelled",
                            "progress": 0,
                            "message": "Training cancelled.",
                        })
                        return

                    # 0.55s settle pause: move dot first without sampling mid-saccade blur
                    with self._lock:
                        self._training_collecting = False
                        self._train_step_pairs = 0
                        self._train_step_identity = step_key == "center"
                        n_pairs = len(self._train_pairs)
                        cov = summarize_coverage(self._train_pairs)
                        q_hint = self._train_quality_hint
                    settle_end = time.perf_counter() + settle_s
                    while time.perf_counter() < settle_end:
                        if self._train_cancel_event.is_set() or not self._running:
                            _emit({
                                "event": "training_progress",
                                "phase": "cancelled",
                                "progress": 0,
                                "message": "Training cancelled.",
                            })
                            return
                        _emit({
                            "event": "training_progress",
                            "phase": "collecting",
                            "step": label,
                            "step_index": idx + 1,
                            "total_steps": total_steps,
                            "target": {"x": tx, "y": ty},
                            "remaining_s": round(duration, 1),
                            "pairs": n_pairs,
                            "coverage": cov,
                            "quality_hint": q_hint,
                            "progress": min(40, int(round((idx / float(total_steps)) * 40))),
                            "message": f"Step {idx + 1}/{total_steps} · {label}",
                        })
                        time.sleep(0.18)

                    with self._lock:
                        self._training_collecting = True
                    start_t = time.perf_counter()
                    end_t = start_t + duration
                    while time.perf_counter() < end_t:
                        if self._train_cancel_event.is_set() or not self._running:
                            with self._lock:
                                self._training_collecting = False
                            _emit({
                                "event": "training_progress",
                                "phase": "cancelled",
                                "progress": 0,
                                "message": "Training cancelled.",
                            })
                            return
                        elapsed = time.perf_counter() - start_t
                        rem = max(0.0, end_t - time.perf_counter())
                        cur_tx = tx
                        if step_key == "sweep":
                            import math
                            phase = (elapsed / max(0.1, duration)) * 2.0 * math.pi
                            cur_tx = round(0.50 + 0.24 * math.sin(phase), 3)
                        with self._lock:
                            n_pairs = len(self._train_pairs)
                            step_pairs = self._train_step_pairs
                            cov = summarize_coverage(self._train_pairs)
                            q_hint = self._train_quality_hint
                        step_frac = max(
                            elapsed / max(0.1, duration),
                            min(1.0, step_pairs / float(max(1, quota))),
                        )
                        pct = int(round(((idx + min(1.0, step_frac)) / total_steps) * 40))
                        _emit({
                            "event": "training_progress",
                            "phase": "collecting",
                            "step": label,
                            "step_index": idx + 1,
                            "total_steps": total_steps,
                            "target": {"x": cur_tx, "y": ty},
                            "remaining_s": round(rem, 1),
                            "pairs": n_pairs,
                            "coverage": cov,
                            "quality_hint": q_hint,
                            "progress": min(40, pct),
                            "message": f"Step {idx + 1}/{total_steps} · {label} ({max(1, int(round(rem)))}s)",
                        })
                        if step_pairs >= quota and elapsed >= 1.2:
                            break
                        time.sleep(0.20)

                    with self._lock:
                        self._training_collecting = False
                        # Apply auto-calibration learned from clean neutral Step 1 samples
                        if step_key == "center" and len(self._train_cal_samples) >= 6:
                            arr = self._np.asarray(self._train_cal_samples, dtype=self._np.float32)
                            yaw = float(self._np.clip(self._np.median(arr[:, 0]), -0.5, 0.5))
                            pitch = float(self._np.clip(self._np.median(arr[:, 1]), -0.5, 0.5))
                            self._train_cal_offset = (yaw, pitch)
                            self.engine.set_calibration_offset(yaw, pitch)
                            auto_cal_applied = {"yaw": round(yaw, 6), "pitch": round(pitch, 6)}

                with self._lock:
                    pairs = list(self._train_pairs)
                    cov = summarize_coverage(pairs)
                user_model_path = str(self.data_dir / "models" / "gaze_correction.pth")
                dataset_path = personal_pairs_path(user_model_path)
                min_needed = 20 if (mode == "append" and os.path.isfile(dataset_path)) else 40
                if len(pairs) < min_needed:
                    _emit({
                        "event": "training_progress",
                        "phase": "error",
                        "pairs": len(pairs),
                        "coverage": cov,
                        "progress": 0,
                        "message": f"Only captured {len(pairs)} clean eye pairs (need {min_needed}+). Improve front lighting and keep your face centered.",
                    })
                    return

                _emit({
                    "event": "training_progress",
                    "phase": "training",
                    "pairs": len(pairs),
                    "coverage": cov,
                    "progress": 42,
                    "message": f"Fine-tuning personal model on {len(pairs)} eye pairs…",
                })

                bundled_path = str(self.models_dir / "gaze_correction.pth")
                if mode == "append" and os.path.isfile(user_model_path):
                    init_path = user_model_path
                elif os.path.isfile(bundled_path):
                    init_path = bundled_path
                else:
                    init_path = None

                def _on_epoch(ep, total_ep, val_loss, pct):
                    _emit({
                        "event": "training_progress",
                        "phase": "training",
                        "pairs": len(pairs),
                        "coverage": cov,
                        "epoch": ep,
                        "total_epochs": total_ep,
                        "progress": 40 + int(round(pct * 0.58)),
                        "val_loss": round(val_loss, 5),
                        "message": f"Epoch {ep}/{total_ep} · loss {val_loss:.4f}",
                    })

                with redirect_stdout(sys.stderr):
                    res = train_personal_gaze_model(
                        pairs=pairs,
                        model_path=user_model_path,
                        epochs=max_epochs,
                        batch_size=16,
                        lr=None,
                        num_threads=2,
                        cancel_event=self._train_cancel_event,
                        progress_cb=_on_epoch,
                        init_model_path=init_path,
                        dataset_path=dataset_path,
                        append_existing=(mode == "append"),
                    )

                if res.get("cancelled"):
                    _emit({
                        "event": "training_progress",
                        "phase": "cancelled",
                        "progress": 0,
                        "message": "Training cancelled.",
                    })
                    return

                if res.get("rejected"):
                    _emit({
                        "event": "training_progress",
                        "phase": "error",
                        "pairs": res.get("num_pairs", len(pairs)),
                        "coverage": res.get("coverage", cov),
                        "val_loss": round(res["val_loss"], 5),
                        "baseline_loss": round(res["baseline_loss"], 5),
                        "progress": 0,
                        "message": res.get("error", "Training did not improve eye clarity enough."),
                    })
                    return

                with redirect_stdout(sys.stderr):
                    with self._lock:
                        ok, reload_err = self.engine.reload_neural_model()
                        if ok:
                            self._neural_desired = True
                            self.engine.set_use_neural(True, load_neural_now=False)
                            self._preview_compare = True
                        status = self._status_payload()

                if not ok:
                    _emit({
                        "event": "training_progress",
                        "phase": "error",
                        "progress": 0,
                        "message": f"Model saved but failed to load: {reload_err}",
                    })
                    return

                grade_label = str(res.get("quality_grade", "good")).capitalize()
                gain = res.get("improvement_pct", 0.0)
                completed_payload = {
                    "event": "training_progress",
                    "phase": "completed",
                    "pairs": res["num_pairs"],
                    "coverage": res.get("coverage", cov),
                    "progress": 100,
                    "epoch": res.get("epochs", max_epochs),
                    "total_epochs": max_epochs,
                    "val_loss": round(res["val_loss"], 5),
                    "baseline_loss": round(res["baseline_loss"], 5),
                    "improvement_pct": gain,
                    "sharpness_ratio": res.get("sharpness_ratio"),
                    "quality_grade": res.get("quality_grade"),
                    "message": f"Personal model ready ({grade_label}, +{gain:.0f}% clarity gain on {res['num_pairs']} pairs). Compare view enabled.",
                }
                if auto_cal_applied is not None:
                    completed_payload["calibration_offset"] = auto_cal_applied
                _emit(completed_payload)
                _emit({"event": "metrics", "data": status})
            except Exception as e:
                _emit({
                    "event": "training_progress",
                    "phase": "error",
                    "progress": 0,
                    "message": f"Training failed: {e}",
                })
            finally:
                with self._lock:
                    self._training_collecting = False
                    self._training_active = False
                    self._train_step_identity = False
                    self._train_pairs = []
                    self._train_cal_samples = []
                    self._train_dataset = None

        self._train_thread = threading.Thread(target=_worker, daemon=True)
        self._train_thread.start()
        return True, None

    def _emit_metrics_locked(self):
        _emit({"event": "metrics", "data": self._status_payload()})

    def _start_capture(self):
        if self._capturing:
            return
        self.engine.profiler.set_enabled(True)
        self._capturing = True
        self._cap_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._cap_thread.start()

    def _stop_capture(self):
        """Stop capture thread safely; MUST be called without holding self._lock."""
        self._capturing = False
        thread = self._cap_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._cap_thread = None
        self._camera_state = "idle"

    def _schedule_neural_load_locked(self):
        """Load PyTorch & DeepWarp asynchronously so stdin IPC never blocks or times out."""
        if self.engine.neural_corrector is not None:
            self.engine.use_neural = self._neural_desired
            return False
        if self.engine.model_loading:
            return True
        if not self.engine.neural_available:
            self.engine.model_load_error = "PyTorch or neural checkpoint is unavailable."
            return False

        self.engine.model_loading = True
        self.engine.model_load_error = None
        _emit({"event": "model_loading", "loading": True, "model": "deepwarp"})

        def _worker():
            with redirect_stdout(sys.stderr):
                nc, err = self.engine.load_neural_model()
            with self._lock:
                self.engine.model_loading = False
                if nc is not None:
                    self.engine.neural_corrector = nc
                    self.engine.model_load_error = None
                    if self._neural_desired:
                        self.engine.use_neural = True
                else:
                    self.engine.model_load_error = err or "Failed to load neural model."
                    self.engine.use_neural = False
                status = self._status_payload()
            _emit({
                "event": "model_loading",
                "loading": False,
                "loaded": nc is not None,
                "model": "deepwarp",
                "error": err,
            })
            _emit({"event": "metrics", "data": status})

        self._loader_thread = threading.Thread(target=_worker, daemon=True)
        self._loader_thread.start()
        return True

    def _status_payload(self):
        st = self.engine.get_status()
        st["version"] = ENGINE_VERSION
        st["camera_state"] = self._camera_state
        st["camera_index"] = self._camera_index
        st["capturing"] = self._capturing
        st["service_mode"] = self._compute_service_mode()
        st["standby_enabled"] = self._standby_enabled
        st["auto_sync_session"] = self._auto_sync_session
        st["wake_reason"] = self._wake_reason
        st["consumer_app"] = self._consumer_app
        st["direct_webcam_app"] = self._direct_webcam_app
        st["virtcam_available"] = self._virtcam_available
        st["virtcam_label"] = self._virtcam_label
        st["preview_active"] = self._preview_enabled
        st["training_active"] = self._training_active
        st["models_verified"] = bool(self._manifest_check["ok"])
        st["missing_models"] = list(self._manifest_check["missing"]) + list(self._manifest_check["mismatched"])
        return st

    def _err(self, req_id, code, message):
        return {"id": req_id, "ok": False, "code": code, "error": str(message)}

    def _watch_loop(self):
        """Single-pass /proc watcher for virtcam consumers and direct webcam usage."""
        while self._running:
            time.sleep(0.5)
            if not self._running:
                break

            now = time.perf_counter()
            vcam_dev = self.engine.virtcam_device
            cam_dev = f"/dev/video{self._camera_index}"
            emit_events = []
            need_stop_capture = False
            need_start_capture = False

            watch_paths = []
            if self._standby_enabled or self._capturing:
                watch_paths.append(vcam_dev)
            if not self._capturing:
                watch_paths.append(cam_dev)

            # Single /proc traversal for all watched video nodes
            scanned = _scan_device_openers(watch_paths, exclude_pid=os.getpid())
            consumers = scanned.get(vcam_dev, [])
            direct_openers = scanned.get(cam_dev, [])

            with self._lock:
                if (not self._capturing) and (now - self._last_device_refresh) >= 10.0:
                    self._refresh_virtcam_inventory_locked()

                if self._standby_enabled and not self._capturing:
                    try:
                        if not self.engine.virtcam_active and self._virtcam_available:
                            with redirect_stdout(sys.stderr):
                                self._ensure_virtcam_open_locked()
                        elif self.engine.virtcam_active and (now - self._last_standby_send) >= 0.5:
                            with redirect_stdout(sys.stderr):
                                self._send_standby_frame_locked()
                    except Exception:
                        self._virtcam_available = False

                    if consumers:
                        self._consumer_confirm_count += 1
                        if self._consumer_confirm_count >= 2:
                            self._consumer_confirm_count = 0
                            self._consumer_app = consumers[0]["app"]
                            self._wake_reason = "virtcam_consumer"
                            self._consumer_missing_since = None
                            if self._direct_webcam_app is not None:
                                self._direct_webcam_app = None
                                emit_events.append({
                                    "event": "direct_webcam_detected",
                                    "active": False,
                                    "app": None,
                                    "device": cam_dev,
                                    "virtcam_device": vcam_dev,
                                })
                            need_start_capture = True
                    else:
                        self._consumer_confirm_count = 0
                        self._consumer_app = None
                elif self._capturing:
                    self._consumer_confirm_count = 0
                    self._consumer_app = consumers[0]["app"] if consumers else None
                    if self._direct_webcam_app is not None:
                        self._direct_webcam_app = None
                        emit_events.append({
                            "event": "direct_webcam_detected",
                            "active": False,
                            "app": None,
                            "device": cam_dev,
                            "virtcam_device": vcam_dev,
                        })
                    if (
                        (not self._manual_hold)
                        and (not self._session_hold)
                        and (not self._preview_hold)
                        and (not self._training_active)
                        and self._standby_enabled
                    ):
                        if not consumers:
                            if self._consumer_missing_since is None:
                                self._consumer_missing_since = now
                            elif (now - self._consumer_missing_since) >= self._standby_grace_s:
                                self._consumer_missing_since = None
                                need_stop_capture = True
                        else:
                            self._consumer_missing_since = None

                if not self._capturing:
                    next_direct = direct_openers[0]["app"] if direct_openers else None
                    if next_direct != self._direct_webcam_app:
                        self._direct_webcam_app = next_direct
                        emit_events.append({
                            "event": "direct_webcam_detected",
                            "active": bool(next_direct),
                            "app": next_direct,
                            "device": cam_dev,
                            "virtcam_device": vcam_dev,
                        })
                        emit_events.append({"event": "metrics", "data": self._status_payload()})

                if (not self._capturing) and (now - self._last_standby_metrics) >= 2.0:
                    self._last_standby_metrics = now
                    emit_events.append({"event": "metrics", "data": self._status_payload()})

            if need_start_capture:
                with self._lock:
                    if not self._capturing:
                        self._start_capture()
                        emit_events.append({
                            "event": "auto_state",
                            "state": "active",
                            "reason": "virtcam_consumer",
                            "app": self._consumer_app,
                        })
                        emit_events.append({"event": "metrics", "data": self._status_payload()})

            if need_stop_capture:
                self._stop_capture()
                with self._lock:
                    self._wake_reason = None
                    self._consumer_app = None
                    if self._standby_enabled and self.engine.virtcam_active:
                        with redirect_stdout(sys.stderr):
                            self._send_standby_frame_locked()
                    emit_events.append({
                        "event": "auto_state",
                        "state": "standby",
                        "reason": "consumer_disconnected",
                    })
                    emit_events.append({"event": "metrics", "data": self._status_payload()})

            for ev in emit_events:
                _emit(ev)

    def _apply_configure_locked(self, msg):
        if isinstance(msg.get("enabled"), bool):
            self.engine.correction_enabled = msg["enabled"]
        if isinstance(msg.get("standby_enabled"), bool):
            self._standby_enabled = msg["standby_enabled"]
        if isinstance(msg.get("auto_sync_session"), bool):
            self._auto_sync_session = msg["auto_sync_session"]
        if isinstance(msg.get("camera_index"), int) and 0 <= msg["camera_index"] <= 64:
            self._camera_index = msg["camera_index"]
        if isinstance(msg.get("virtcam_device"), str) and msg["virtcam_device"].strip():
            self.engine._virtcam_device = msg["virtcam_device"].strip()
        if isinstance(msg.get("preset"), str):
            self.engine.apply_preset(msg["preset"], load_neural_now=False)
            self._neural_desired = msg["preset"] == "neural_quality" or msg.get("mode") == "neural"
        self.engine.set_params(
            strength=msg.get("strength"),
            amplification=msg.get("amplification"),
            attention_offset=msg.get("attention_offset"),
            adaptive_neural=msg.get("adaptive_neural"),
            neural_interval=msg.get("neural_interval"),
        )
        cal = msg.get("calibration_offset")
        if isinstance(cal, dict):
            self.engine.set_calibration_offset(cal.get("yaw", 0.0), cal.get("pitch", 0.0))
        if msg.get("mode") == "neural":
            self._neural_desired = True
            self._schedule_neural_load_locked()
        elif msg.get("mode") == "geometric":
            self._neural_desired = False
            self.engine.set_use_neural(False, load_neural_now=False)
        elif self._neural_desired:
            self._schedule_neural_load_locked()

        self._refresh_virtcam_inventory_locked()
        if self._standby_enabled and not self._capturing and self._virtcam_available:
            try:
                self._ensure_virtcam_open_locked()
            except Exception:
                self._virtcam_available = False

    def handle_command(self, msg):
        req_id = msg.get("id")
        cmd = msg.get("cmd", "")
        resp = {"id": req_id, "ok": True}

        try:
            # Commands that stop the capture thread MUST join it outside self._lock
            if cmd == "stop":
                with self._lock:
                    self._train_cancel_event.set()
                    self._training_collecting = False
                    self._preview_enabled = False
                    self._preview_hold = False
                    self._manual_hold = False
                    self._session_hold = False
                    self._consumer_missing_since = None
                    self._wake_reason = None
                self._stop_capture()
                with self._lock:
                    if self._standby_enabled and self._virtcam_available:
                        try:
                            self._ensure_virtcam_open_locked()
                            self._send_standby_frame_locked()
                        except Exception:
                            self._virtcam_available = False
                    else:
                        self.engine.stop_virtcam()
                    resp["status"] = self._status_payload()
                return resp

            if cmd == "set_preview":
                if not isinstance(msg.get("enabled"), bool):
                    return self._err(req_id, "INVALID_PARAMS", "enabled must be boolean")
                enabled = msg["enabled"]
                stop_capture_req = bool(msg.get("stop_capture", True))
                should_stop = False
                with self._lock:
                    if isinstance(msg.get("compare"), bool):
                        self._preview_compare = msg["compare"]
                    if isinstance(msg.get("mirror"), bool):
                        self._preview_mirror = msg["mirror"]
                    if isinstance(msg.get("fps"), (int, float)):
                        self._preview_fps = max(4, min(15, int(msg["fps"])))
                    self._preview_enabled = enabled
                    if enabled:
                        self._preview_hold = True
                        self._last_preview_t = 0.0
                        if not self._capturing:
                            if self._virtcam_available:
                                try:
                                    self._ensure_virtcam_open_locked()
                                except Exception:
                                    self._virtcam_available = False
                            self._wake_reason = "preview"
                            self._start_capture()
                    else:
                        self._preview_hold = False
                        if (
                            (stop_capture_req or self._wake_reason == "preview")
                            and (not self._manual_hold)
                            and (not self._session_hold)
                            and (not self._training_active)
                            and self._capturing
                        ):
                            vcam = self.engine.virtcam_device
                            has_consumer = bool(
                                _scan_device_openers([vcam], exclude_pid=os.getpid()).get(vcam)
                            )
                            if not has_consumer:
                                should_stop = True
                            else:
                                self._wake_reason = "virtcam_consumer"
                    resp["preview_active"] = self._preview_enabled
                    resp["status"] = self._status_payload()
                if should_stop:
                    self._stop_capture()
                    with self._lock:
                        self._wake_reason = None
                        if self._standby_enabled and self._virtcam_available:
                            try:
                                self._ensure_virtcam_open_locked()
                                self._send_standby_frame_locked()
                            except Exception:
                                self._virtcam_available = False
                        else:
                            self.engine.stop_virtcam()
                        resp["status"] = self._status_payload()
                return resp

            if cmd == "set_camera":
                raw_idx = msg.get("camera_index")
                if not isinstance(raw_idx, int) or raw_idx < 0 or raw_idx > 64:
                    return self._err(req_id, "INVALID_PARAMS", "camera_index must be 0..64")
                was_running = self._capturing
                self._stop_capture()
                with self._lock:
                    self._camera_index = raw_idx
                    self.config["camera_index"] = raw_idx
                    if was_running:
                        self._start_capture()
                    resp["camera_index"] = raw_idx
                    resp["status"] = self._status_payload()
                return resp

            if cmd == "set_session_active":
                if not isinstance(msg.get("active"), bool):
                    return self._err(req_id, "INVALID_PARAMS", "active must be boolean")
                active = msg["active"]
                should_stop = False
                with self._lock:
                    if active and self._auto_sync_session:
                        self._session_hold = True
                        if not self._capturing:
                            if self._virtcam_available:
                                try:
                                    self._ensure_virtcam_open_locked()
                                except Exception:
                                    self._virtcam_available = False
                            self._wake_reason = "eave_session"
                            self._start_capture()
                    elif not active:
                        self._session_hold = False
                        if not self._manual_hold and self._capturing:
                            vcam = self.engine.virtcam_device
                            has_consumer = bool(
                                _scan_device_openers([vcam], exclude_pid=os.getpid()).get(vcam)
                            )
                            if not has_consumer:
                                should_stop = True
                            else:
                                # Keep running for the active meeting consumer.
                                self._wake_reason = "virtcam_consumer"
                    resp["status"] = self._status_payload()
                if should_stop:
                    self._stop_capture()
                    with self._lock:
                        self._wake_reason = None
                        if self._standby_enabled and self._virtcam_available:
                            try:
                                self._ensure_virtcam_open_locked()
                                self._send_standby_frame_locked()
                            except Exception:
                                self._virtcam_available = False
                        else:
                            self.engine.stop_virtcam()
                        resp["status"] = self._status_payload()
                return resp

            with self._lock:
                if cmd == "configure":
                    self._apply_configure_locked(msg)
                    resp["status"] = self._status_payload()
                elif cmd == "list_devices":
                    devs = _discover_video_devices()
                    self._virtcam_available = len(devs["virtcams"]) > 0
                    matched = next((v for v in devs["virtcams"] if v["device"] == self.engine.virtcam_device), None)
                    self._virtcam_label = matched["label"] if matched else (devs["virtcams"][0]["label"] if devs["virtcams"] else None)
                    resp["devices"] = devs
                    resp["status"] = self._status_payload()
                elif cmd == "start":
                    self._manual_hold = True
                    self._wake_reason = "manual"
                    self._consumer_missing_since = None
                    if self._virtcam_available:
                        try:
                            self._ensure_virtcam_open_locked()
                        except Exception:
                            self._virtcam_available = False
                    self._start_capture()
                    resp["status"] = self._status_payload()
                elif cmd == "set_enabled":
                    if not isinstance(msg.get("enabled"), bool):
                        return self._err(req_id, "INVALID_PARAMS", "enabled must be boolean")
                    self.engine.correction_enabled = msg["enabled"]
                    resp["enabled"] = self.engine.correction_enabled
                    resp["status"] = self._status_payload()
                elif cmd == "set_mode":
                    mode = str(msg.get("mode", "")).lower()
                    if mode not in ("geometric", "neural"):
                        return self._err(req_id, "INVALID_PARAMS", f"Invalid mode: {mode}")
                    if mode == "neural":
                        self._neural_desired = True
                        if self.engine.neural_corrector is None:
                            started = self._schedule_neural_load_locked()
                            if not started and not self.engine.neural_available:
                                self._neural_desired = False
                                return self._err(
                                    req_id,
                                    "MODEL_LOAD_FAILED",
                                    "Neural mode requires optional PyTorch CPU runtime and model weights.",
                                )
                            resp["model_loading"] = True
                        else:
                            self.engine.set_use_neural(True, load_neural_now=False)
                    else:
                        self._neural_desired = False
                        self.engine.set_use_neural(False, load_neural_now=False)
                    resp["mode"] = "neural" if self.engine.use_neural else "geometric"
                    resp["status"] = self._status_payload()
                elif cmd == "set_preset":
                    preset = str(msg.get("preset", ""))
                    if not self.engine.apply_preset(preset, load_neural_now=False):
                        return self._err(req_id, "INVALID_PARAMS", f"Unknown preset: {preset}")
                    if preset == "neural_quality":
                        self._neural_desired = True
                        if self.engine.neural_corrector is None:
                            started = self._schedule_neural_load_locked()
                            resp["model_loading"] = bool(started)
                        else:
                            self.engine.set_use_neural(True, load_neural_now=False)
                    else:
                        self._neural_desired = False
                        self.engine.set_use_neural(False, load_neural_now=False)
                    resp["preset"] = self.engine.preset_id
                    resp["status"] = self._status_payload()
                elif cmd == "set_params":
                    self.engine.set_params(
                        strength=msg.get("strength"),
                        amplification=msg.get("amplification"),
                        attention_offset=msg.get("attention_offset"),
                        adaptive_neural=msg.get("adaptive_neural"),
                        neural_interval=msg.get("neural_interval"),
                    )
                    resp["status"] = self._status_payload()
                elif cmd == "set_standby":
                    if not isinstance(msg.get("enabled"), bool):
                        return self._err(req_id, "INVALID_PARAMS", "enabled must be boolean")
                    self._standby_enabled = msg["enabled"]
                    if "auto_sync_session" in msg:
                        if not isinstance(msg["auto_sync_session"], bool):
                            return self._err(req_id, "INVALID_PARAMS", "auto_sync_session must be boolean")
                        self._auto_sync_session = msg["auto_sync_session"]
                    if self._standby_enabled and not self._capturing:
                        self._refresh_virtcam_inventory_locked()
                        if not self._virtcam_available:
                            return self._err(
                                req_id,
                                "VIRTCAM_UNAVAILABLE",
                                "No virtual camera device found. Install or load v4l2loopback on Linux.",
                            )
                        try:
                            self._ensure_virtcam_open_locked()
                        except Exception as ve:
                            self._virtcam_available = False
                            return self._err(req_id, "VIRTCAM_FAILED", ve)
                    elif (not self._standby_enabled) and (not self._capturing):
                        self.engine.stop_virtcam()
                    resp["status"] = self._status_payload()
                elif cmd == "calibrate_start":
                    self.engine.start_calibration()
                    resp["calibrating"] = True
                    resp["status"] = self._status_payload()
                elif cmd == "calibrate_stop":
                    calibrated = bool(self.engine.finish_calibration())
                    resp["calibrated"] = calibrated
                    resp["calibrating"] = False
                    resp["calibration_offset"] = self.engine.get_calibration_offset()
                    resp["status"] = self._status_payload()
                elif cmd == "calibrate_reset":
                    self.engine.reset_calibration()
                    resp["calibrated"] = False
                    resp["calibration_offset"] = self.engine.get_calibration_offset()
                    resp["status"] = self._status_payload()
                elif cmd == "set_virtcam":
                    enabled = bool(msg.get("enabled", False))
                    if enabled:
                        self._refresh_virtcam_inventory_locked()
                        if not self._virtcam_available:
                            return self._err(
                                req_id,
                                "VIRTCAM_UNAVAILABLE",
                                "No virtual camera device detected.",
                            )
                        try:
                            dev = self._ensure_virtcam_open_locked(device=msg.get("device"))
                            if msg.get("device") and msg.get("device") != dev:
                                dev = self.engine.start_virtcam(
                                    device=msg.get("device"),
                                    width=self._resolution[0],
                                    height=self._resolution[1],
                                )
                                if not self._capturing:
                                    self._send_standby_frame_locked()
                            resp["device"] = dev
                        except Exception as ve:
                            return self._err(req_id, "VIRTCAM_FAILED", ve)
                    else:
                        self.engine.stop_virtcam()
                    resp["virtcam_active"] = self.engine.virtcam_active
                    resp["status"] = self._status_payload()
                elif cmd == "set_profiler":
                    self.engine.profiler.set_enabled(bool(msg.get("enabled", False)))
                    resp["profiler_enabled"] = self.engine.profiler.enabled
                elif cmd == "train_start":
                    raw_mode = str(msg.get("mode", "standard"))
                    mode = raw_mode if raw_mode in ("quick", "standard", "append") else "standard"
                    ok, err = self._start_training_locked(mode=mode)
                    if not ok:
                        return self._err(req_id, "TRAINING_FAILED", err or "Could not start training.")
                    resp["training_active"] = True
                    resp["mode"] = mode
                    resp["status"] = self._status_payload()
                elif cmd == "train_cancel":
                    self._train_cancel_event.set()
                    self._training_collecting = False
                    resp["training_active"] = self._training_active
                    resp["status"] = self._status_payload()
                elif cmd == "train_reset_model":
                    self._train_cancel_event.set()
                    self._training_collecting = False
                    removed = self.engine.reset_personal_neural_model()
                    resp["removed"] = bool(removed)
                    resp["status"] = self._status_payload()
                elif cmd == "get_status":
                    resp["status"] = self._status_payload()
                elif cmd == "shutdown":
                    self._train_cancel_event.set()
                    self._preview_enabled = False
                    self._running = False
                else:
                    return self._err(req_id, "UNKNOWN_COMMAND", f"Unknown command: {cmd}")
        except Exception as e:
            return self._err(req_id, "INTERNAL_ERROR", e)

        return resp

    def run(self, lock=None):
        def _handle_signal(_sig, _frame):
            self._running = False

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        try:
            self._running = True
            self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
            self._watch_thread.start()
            _emit({"event": "ready", "version": ENGINE_VERSION, "status": self._status_payload()})
            while self._running:
                line = sys.stdin.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict):
                        raise ValueError("JSON root must be an object")
                except Exception as e:
                    _emit({"id": None, "ok": False, "code": "INVALID_JSON", "error": str(e)})
                    continue
                with redirect_stdout(sys.stderr):
                    resp = self.handle_command(msg)
                _emit(resp)
        finally:
            self._running = False
            if self._watch_thread is not None:
                self._watch_thread.join(timeout=2.0)
                self._watch_thread = None
            with redirect_stdout(sys.stderr):
                self._stop_capture()
                self.engine.cleanup()
            if lock is not None:
                lock.release()


def _parse_args():
    parser = argparse.ArgumentParser(description="Eave Eye Contact headless service")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.path.expanduser("~"), ".eave", "eye-contact"),
        help="Directory for Eave-owned lock file",
    )
    parser.add_argument(
        "--models-dir",
        default=str(_SCRIPT_DIR / "models"),
        help="Directory containing verified model files and manifest.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    # Route all accidental print()/library stdout across every thread to stderr
    # so the NDJSON protocol stream on _REAL_STDOUT can never be corrupted.
    sys.stdout = sys.stderr
    lock_path = os.path.join(args.data_dir, "engine.lock")
    _lock = _InstanceLock(lock_path)
    if not _lock.acquire():
        _emit({
            "event": "error",
            "code": "ALREADY_RUNNING",
            "message": "Another Eave Eye Contact engine instance is already running.",
        })
        sys.exit(2)
    try:
        svc = EngineService(data_dir=args.data_dir, models_dir=args.models_dir)
    except FileNotFoundError as e:
        _emit({"event": "error", "code": "MODEL_MISSING", "message": str(e)})
        _lock.release()
        sys.exit(3)
    except Exception as e:
        _emit({"event": "error", "code": "INTERNAL_ERROR", "message": str(e)})
        _lock.release()
        sys.exit(1)
    try:
        svc.run(lock=_lock)
    finally:
        _lock.release()
