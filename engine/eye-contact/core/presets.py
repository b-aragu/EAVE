"""Eave Eye Contact — CPU performance presets and default configuration.

Configuration persistence is owned exclusively by Eave's Electron main process
(`settings.json`); Python receives authoritative settings via the `configure` command.
"""

PERFORMANCE_PRESETS = {
    "ultra_low": {
        "label": "Ultra Low CPU",
        "short_label": "Ultra Low",
        "description": "Minimal CPU usage for long calls and multitasking.",
        "use_neural": False,
        "detection_interval": 3,
        "detect_scale_width": 320,
        "max_landmark_age_ms": 150.0,
        "use_segmenter": False,
        "adaptive_neural": False,
        "neural_interval": 2,
        "preview_fps_cap": 20,
        "torch_threads": 1,
        "cv2_threads": 1,
        "temporal_blend": True,
    },
    "balanced": {
        "label": "Balanced",
        "short_label": "Balanced",
        "description": "Smooth geometric correction with adaptive tracking.",
        "use_neural": False,
        "detection_interval": 2,
        "detect_scale_width": 320,
        "max_landmark_age_ms": 110.0,
        "use_segmenter": False,
        "adaptive_neural": True,
        "neural_interval": 2,
        "preview_fps_cap": 30,
        "torch_threads": 2,
        "cv2_threads": 2,
        "temporal_blend": True,
    },
    "neural_quality": {
        "label": "Neural Quality",
        "short_label": "Neural",
        "description": "Batched DeepWarp neural correction with CPU fusion.",
        "use_neural": True,
        "detection_interval": 2,
        "detect_scale_width": 320,
        "max_landmark_age_ms": 100.0,
        "use_segmenter": False,
        "adaptive_neural": True,
        "neural_interval": 1,
        "preview_fps_cap": 30,
        "torch_threads": 2,
        "cv2_threads": 2,
        "temporal_blend": True,
    },
}


def get_default_config():
    return {
        "enabled": True,
        "camera_index": 0,
        "processing_resolution": [640, 480],
        "correction_strength": 0.85,
        "amplification": 1.0,
        "attention_offset": 0.0,
        "performance_preset": "balanced",
        "mode": "geometric",
        "detect_scale_width": 320,
        "detection_interval": 2,
        "max_landmark_age_ms": 110.0,
        "adaptive_neural": True,
        "neural_interval": 2,
        "preview_fps_cap": 30,
        "profiler_enabled": False,
        "virtcam_enabled": False,
        "virtcam_device": "/dev/video10",
        "auto_activate_on_meeting": True,
        "auto_sync_eave_session": True,
        "show_landmarks": False,
        "calibration_offset": {"yaw": 0.0, "pitch": 0.0},
    }
