"""OpenBroadcast — FPS Counter & Lightweight Pipeline Profiler."""

import time
from collections import deque

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


class FPSCounter:
    def __init__(self, window_size=30):
        self.frame_times = deque(maxlen=window_size)
        self.last_time = None
        self.fps = 0.0

    def update(self):
        now = time.perf_counter()
        if self.last_time is not None:
            self.frame_times.append(now - self.last_time)
        self.last_time = now
        if len(self.frame_times) > 2:
            avg = sum(self.frame_times) / len(self.frame_times)
            self.fps = 1.0 / avg if avg > 0 else 0.0

    @property
    def frame_time_ms(self):
        if not self.frame_times:
            return 0.0
        return (sum(self.frame_times) / len(self.frame_times)) * 1000.0


class _RateTracker:
    __slots__ = ("_times", "_last", "fps")

    def __init__(self, window_size=60):
        self._times = deque(maxlen=window_size)
        self._last = None
        self.fps = 0.0

    def tick(self, now=None):
        t = time.perf_counter() if now is None else now
        if self._last is not None:
            dt = t - self._last
            if dt > 0:
                self._times.append(dt)
        self._last = t
        if len(self._times) >= 2:
            total = sum(self._times)
            self.fps = len(self._times) / total if total > 0 else 0.0

    def reset(self):
        self._times.clear()
        self._last = None
        self.fps = 0.0


STAGES = (
    "acquire",
    "resize_convert",
    "face_detect",
    "landmarks",
    "gaze",
    "geometric",
    "neural",
    "segmenter",
    "blend",
    "preview",
    "virtcam",
    "total_process",
    "queue_delay",
)


def _percentile_sorted(vals, pct):
    if not vals:
        return 0.0
    n = len(vals)
    idx = int(round((pct / 100.0) * (n - 1)))
    idx = 0 if idx < 0 else (n - 1 if idx >= n else idx)
    return vals[idx]


class PipelineProfiler:
    """Lightweight opt-in pipeline profiler with periodic summaries.

    When `enabled=False`, `record()` and `tick()` are minimal attribute checks
    so live performance overhead is effectively zero.
    """

    def __init__(self, enabled=False, window_size=120, summary_interval_s=5.0):
        self.enabled = bool(enabled)
        self.window_size = int(window_size)
        self.summary_interval_s = float(summary_interval_s)

        self._samples = {s: deque(maxlen=self.window_size) for s in STAGES}
        self._rates = {
            "camera": _RateTracker(60),
            "processed": _RateTracker(60),
            "display": _RateTracker(60),
            "virtcam": _RateTracker(60),
        }
        self.dropped_frames = 0
        self.neural_fallbacks = 0
        self._last_summary = time.perf_counter()
        self._last_resource_poll = 0.0
        self._cpu_percent = 0.0
        self._memory_mb = 0.0
        self._proc = psutil.Process() if _HAS_PSUTIL else None
        if self._proc is not None:
            try:
                self._proc.cpu_percent(interval=None)
            except Exception:
                self._proc = None

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        if self.enabled:
            self._last_summary = time.perf_counter()

    def reset(self):
        for dq in self._samples.values():
            dq.clear()
        for rt in self._rates.values():
            rt.reset()
        self.dropped_frames = 0
        self.neural_fallbacks = 0
        self._last_summary = time.perf_counter()

    def record(self, stage, duration_ms):
        if not self.enabled:
            return
        dq = self._samples.get(stage)
        if dq is not None:
            dq.append(float(duration_ms))

    def tick(self, stream):
        if not self.enabled:
            return
        rt = self._rates.get(stream)
        if rt is not None:
            rt.tick()

    def record_drop(self, count=1):
        if not self.enabled:
            return
        self.dropped_frames += int(count)

    def record_fallback(self):
        if not self.enabled:
            return
        self.neural_fallbacks += 1

    def _poll_resources(self):
        if self._proc is None:
            return
        now = time.perf_counter()
        if (now - self._last_resource_poll) < 0.75:
            return
        self._last_resource_poll = now
        try:
            self._cpu_percent = float(self._proc.cpu_percent(interval=None))
            self._memory_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
        except Exception:
            pass

    def snapshot(self):
        self._poll_resources()
        stages = {}
        for name, dq in self._samples.items():
            if not dq:
                continue
            vals = sorted(dq)
            stages[name] = {
                "avg_ms": sum(vals) / len(vals),
                "p95_ms": _percentile_sorted(vals, 95),
                "max_ms": vals[-1],
                "count": len(vals),
            }
        return {
            "fps": {k: round(v.fps, 1) for k, v in self._rates.items()},
            "stages": stages,
            "dropped_frames": self.dropped_frames,
            "neural_fallbacks": self.neural_fallbacks,
            "cpu_percent": round(self._cpu_percent, 1),
            "memory_mb": round(self._memory_mb, 1),
        }

    def format_summary(self, snap=None):
        s = self.snapshot() if snap is None else snap
        fps = s["fps"]
        lines = [
            f"[Profile] FPS cam={fps['camera']:.1f} proc={fps['processed']:.1f} "
            f"disp={fps['display']:.1f} vcam={fps['virtcam']:.1f} | "
            f"drops={s['dropped_frames']} | CPU={s['cpu_percent']:.1f}% | "
            f"RAM={s['memory_mb']:.1f} MB"
        ]
        for name in STAGES:
            st = s["stages"].get(name)
            if st:
                lines.append(
                    f"  {name:<16s} avg={st['avg_ms']:5.2f} ms  "
                    f"p95={st['p95_ms']:5.2f} ms  max={st['max_ms']:5.2f} ms"
                )
        return "\n".join(lines)

    def maybe_log_summary(self):
        if not self.enabled:
            return None
        now = time.perf_counter()
        if (now - self._last_summary) < self.summary_interval_s:
            return None
        self._last_summary = now
        summary = self.format_summary()
        print(summary)
        return summary
