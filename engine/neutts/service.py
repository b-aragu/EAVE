"""Eave NeuTTS Mini 1 — Embedded Headless NDJSON-over-stdio TTS & Voice Cloning Service (v1.0.0).

Supervised directly by Eave's Electron main process (`src/main/tts/localNeuTtsManager.ts`).
No open TCP ports, no telemetry, no hardcoded home-directory paths, zero PyTorch/GPU deps.

CLI arguments:
  --models-dir <dir>   Directory containing verified GGUF weights, config.json, LICENSE, SHA256SUMS.
  --voices-dir <dir>   Directory containing user-cloned `.mtv` voice files and `profiles.json`.
  --threads <int>      CPU threads for inference (default: 2, clamped 1..4).

Protocol:
  stdin:  One JSON object per line: {"id": "...", "cmd": "...", ...}
  stdout: One JSON object per line:
    - {"event": "ready"|"install_progress"|"audio_chunk"|"audio_done"|"error", ...}
    - {"id": "...", "ok": true|false, "code"?: "...", "error"?: "...", ...}

Commands:
  get_status, install_models, cancel_install, verify, synthesize_stream, cancel,
  clone_voice, list_profiles, rename_profile, delete_profile, set_threads, shutdown
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any

# Hard-disable upstream telemetry BEFORE importing neutts anywhere.
os.environ["NEUTTS_TELEMETRY"] = "0"
os.environ["DO_NOT_TRACK"] = "1"

_REAL_STDOUT = sys.stdout
_STDOUT_LOCK = threading.Lock()

ENGINE_VERSION = "1.0.0"
MODEL_ID = "neuphonic/neutts-mini-1"
SAMPLE_RATE = 24_000
MAX_TEXT_CHARS = 2_000
MAX_CJK_CHARS = 600
MAX_SAMPLE_SECONDS = 20.0
MIN_SAMPLE_SECONDS = 0.5
PROFILES_FILE = "profiles.json"
MANIFEST_FILE = "manifest.json"
REQUIRED_MODEL_FILES = (
    "neutts-backbone-q8_0.gguf",
    "neutts-decoder-q8_0.gguf",
)
VOICE_ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"
OPTIONAL_MODEL_FILES = (
    "config.json",
    "LICENSE",
    "SHA256SUMS",
)
BUILTIN_SPEAKERS = frozenset(
    {
        "arthur",
        "nora",
        "jonas",
        "lena",
        "javier",
        "valeria",
        "camille",
        "louis",
        "elise",
        "giulia",
        "luca",
        "haruka",
        "ren",
        "minji",
        "junho",
        "rafael",
        "sofia",
        "wei",
        "lin",
        "jun",
    }
)
SUPPORTED_LANGUAGES = frozenset({"en", "de", "es", "fr", "it", "ja", "ko", "pt", "zh"})
# Stream slice target: ~0.35s-0.5s of 24kHz mono PCM16 (16,800 - 24,000 bytes).
TARGET_SLICE_SAMPLES = 9_600  # 0.40s @ 24kHz
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def _emit(obj: dict[str, Any]) -> None:
    line = json.dumps(obj, separators=(",", ":")) + "\n"
    with _STDOUT_LOCK:
        _REAL_STDOUT.write(line)
        _REAL_STDOUT.flush()


def _log(msg: str) -> None:
    sys.stderr.write(f"[neutts-service] {msg}\n")
    sys.stderr.flush()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_sha256sums(sums_path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not sums_path.is_file():
        return mapping
    for raw in sums_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].strip().lower(), parts[1].strip().lstrip("*./")
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            mapping[fname] = digest
    return mapping


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clamp_threads(value: Any, default: int = 2) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(4, n))


def _normalize_language(lang: Any) -> str:
    if not isinstance(lang, str):
        return "en"
    code = lang.strip().lower().replace("_", "-").split("-")[0]
    return code if code in SUPPORTED_LANGUAGES else "en"


def _is_cjk_language(lang: str) -> bool:
    return lang in {"ja", "ko", "zh"}


def _is_safe_path_under(root: Path, candidate: Path) -> bool:
    try:
        root_res = root.resolve()
        cand_res = candidate.resolve()
        cand_res.relative_to(root_res)
        return True
    except (ValueError, OSError):
        return False


def _float32_to_pcm16_b64(samples: Any) -> str:
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def _load_wav_mono_float32(wav_path: Path) -> tuple[Any, int, float]:
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.size == 0 or sr <= 0:
        raise ValueError("Audio file is empty or unreadable.")
    mono = data.mean(axis=1).astype(np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
    duration_s = float(len(mono)) / float(sr)
    return mono, int(sr), duration_s


def _make_profile_id(name: str, existing_ids: set[str]) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")[:32] or "voice"
    stamp = hex(int(time.time() * 1000) & 0xFFFFFF)[2:]
    base = f"cloned-{slug}-{stamp}"
    if not SAFE_ID_RE.match(base):
        base = f"cloned-{stamp}"
    candidate = base
    n = 1
    while candidate in existing_ids or candidate in BUILTIN_SPEAKERS:
        candidate = f"{base[:56]}-{n}"
        n += 1
    return candidate


def _classify_hub_error(exc: Exception) -> tuple[str, str]:
    msg = str(exc)
    low = msg.lower()
    if "401" in msg or "unauthorized" in low or "token" in low and "invalid" in low:
        return (
            "HF_AUTH_REQUIRED",
            "Hugging Face sign-in is required to download NeuTTS Mini 1. Sign in locally with `hf auth login` (or `huggingface-cli login`) after accepting the model license on huggingface.co/neuphonic/neutts-mini-1.",
        )
    if "403" in msg or "gated" in low or "access to model" in low or "forbidden" in low:
        return (
            "HF_LICENSE_REQUIRED",
            "Please accept the NeuTTS Open License on https://huggingface.co/neuphonic/neutts-mini-1 while signed in to your Hugging Face account, then retry.",
        )
    if "connection" in low or "timeout" in low or "dns" in low or "name resolution" in low or "network" in low:
        return (
            "NETWORK_ERROR",
            f"Could not reach Hugging Face to download NeuTTS Mini 1: {msg[:240]}",
        )
    return ("INSTALL_ERROR", f"Failed to install NeuTTS Mini 1: {msg[:280]}")


class NeuTtsEngineService:
    def __init__(self, models_dir: Path, voices_dir: Path, threads: int = 2) -> None:
        self.models_dir = models_dir.resolve()
        self.voices_dir = voices_dir.resolve()
        self.threads = _clamp_threads(threads, 2)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)

        self._model_lock = threading.Lock()
        self._model: Any = None
        self._model_threads: int = self.threads
        self._loaded_profiles: set[str] = set()

        self._synth_lock = threading.Lock()
        self._active_request_id: str | None = None
        self._cancel_event = threading.Event()
        self._synth_thread: threading.Thread | None = None

        self._install_lock = threading.Lock()
        self._install_cancel = threading.Event()
        self._installing = False

        self._profiles_lock = threading.Lock()
        self._profiles_path = self.voices_dir / PROFILES_FILE
        self._shutdown_requested = False

    def _voice_encoder_present(self) -> bool:
        p = self.models_dir / VOICE_ENCODER_FILE
        return p.is_file() and p.stat().st_size >= 1024

    def _models_present(self) -> tuple[bool, list[str], int]:
        missing: list[str] = []
        total_bytes = 0
        for fname in REQUIRED_MODEL_FILES:
            p = self.models_dir / fname
            if not p.is_file() or p.stat().st_size < 1024:
                missing.append(fname)
            else:
                total_bytes += p.stat().st_size
        enc_p = self.models_dir / VOICE_ENCODER_FILE
        if enc_p.is_file():
            total_bytes += enc_p.stat().st_size
        for fname in OPTIONAL_MODEL_FILES:
            p = self.models_dir / fname
            if p.is_file():
                total_bytes += p.stat().st_size
        return (len(missing) == 0, missing, total_bytes)

    def _ensure_voice_encoder_downloaded(self) -> None:
        if self._voice_encoder_present():
            return
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ["NEUTTS_TELEMETRY"] = "0"
        os.environ["DO_NOT_TRACK"] = "1"
        from huggingface_hub import hf_hub_download

        _emit(
            {
                "event": "install_progress",
                "state": "downloading",
                "progressPct": 15,
                "downloadedBytes": 0,
                "totalBytes": 49 * 1024 * 1024,
                "currentFile": VOICE_ENCODER_FILE,
                "message": "Downloading voice cloning encoder (~47 MB, one-time)...",
            }
        )
        try:
            cached = Path(hf_hub_download(repo_id=MODEL_ID, filename=VOICE_ENCODER_FILE))
            target = self.models_dir / VOICE_ENCODER_FILE
            tmp = self.models_dir / f".tmp-{VOICE_ENCODER_FILE}"
            shutil.copyfile(cached, tmp)
            sums = _parse_sha256sums(self.models_dir / "SHA256SUMS")
            expected = sums.get(VOICE_ENCODER_FILE)
            if expected and _sha256_file(tmp) != expected:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise RuntimeError("Checksum mismatch for voice encoder.")
            os.replace(tmp, target)
            _emit(
                {
                    "event": "install_progress",
                    "state": "ready",
                    "progressPct": 100,
                    "downloadedBytes": target.stat().st_size,
                    "totalBytes": target.stat().st_size,
                    "message": "Voice cloning encoder ready offline.",
                }
            )
        finally:
            os.environ["HF_HUB_OFFLINE"] = "1"

    def _read_manifest(self) -> dict[str, Any] | None:
        p = self.models_dir / MANIFEST_FILE
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("modelId") == MODEL_ID:
                return data
        except Exception:
            return None
        return None

    def _cpu_problem(self) -> str | None:
        try:
            from neutts import _runtime

            return _runtime._cpu_problem()
        except Exception as exc:
            return f"Could not probe CPU capabilities: {exc}"

    def _read_profiles(self) -> list[dict[str, Any]]:
        with self._profiles_lock:
            if not self._profiles_path.is_file():
                return []
            try:
                raw = json.loads(self._profiles_path.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    return []
                out: list[dict[str, Any]] = []
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    pid = str(item.get("id", "")).strip()
                    if not pid or not SAFE_ID_RE.match(pid):
                        continue
                    mtv_name = str(item.get("mtvFile", "")).strip()
                    if not mtv_name or "/" in mtv_name or "\\" in mtv_name or not mtv_name.endswith(".mtv"):
                        continue
                    mtv_path = self.voices_dir / mtv_name
                    if not _is_safe_path_under(self.voices_dir, mtv_path) or not mtv_path.is_file():
                        continue
                    out.append(
                        {
                            "id": pid,
                            "name": str(item.get("name", pid)).strip() or pid,
                            "language": _normalize_language(item.get("language", "en")),
                            "transcript": str(item.get("transcript", "")),
                            "mtvFile": mtv_name,
                            "createdAt": int(item.get("createdAt", 0) or 0),
                            "durationSec": float(item.get("durationSec", 0.0) or 0.0),
                            "warnings": list(item.get("warnings", [])) if isinstance(item.get("warnings"), list) else [],
                            "byteSize": int(mtv_path.stat().st_size),
                        }
                    )
                return out
            except Exception as exc:
                _log(f"Failed reading profiles.json: {exc}")
                return []

    def _write_profiles(self, profiles: list[dict[str, Any]]) -> None:
        with self._profiles_lock:
            _atomic_write_json(self._profiles_path, profiles)

    def _ensure_model(self, allow_offline: bool = True) -> Any:
        with self._model_lock:
            if self._model is not None and self._model_threads == self.threads:
                return self._model
            if self._model is not None:
                try:
                    self._model.close()
                except Exception:
                    pass
                self._model = None
                self._loaded_profiles.clear()

            present, missing, _ = self._models_present()
            if not present:
                raise FileNotFoundError(f"Missing NeuTTS model files: {', '.join(missing)}")

            if allow_offline:
                os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["NEUTTS_TELEMETRY"] = "0"
            os.environ["DO_NOT_TRACK"] = "1"

            from neutts import NeuTTSMini

            t0 = time.monotonic()
            model = NeuTTSMini(
                backbone_repo=str(self.models_dir),
                language="en",
                n_threads=self.threads,
                neural_engine="off",
                watermark=False,
                telemetry=False,
            )
            self._model = model
            self._model_threads = self.threads
            self._loaded_profiles.clear()
            _log(f"Loaded NeuTTSMini (threads={self.threads}) in {(time.monotonic() - t0)*1000:.0f} ms")
            return model

    def _close_model(self) -> None:
        with self._model_lock:
            if self._model is not None:
                try:
                    self._model.close()
                except Exception:
                    pass
                self._model = None
                self._loaded_profiles.clear()

    def _ensure_profile_loaded(self, model: Any, speaker_id: str) -> dict[str, Any] | None:
        if speaker_id in BUILTIN_SPEAKERS:
            return None
        profiles = self._read_profiles()
        target = next((p for p in profiles if p["id"] == speaker_id), None)
        if target is None:
            return None
        if speaker_id in self._loaded_profiles:
            return target
        mtv_path = self.voices_dir / target["mtvFile"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.add_voice(
                name=speaker_id,
                audio=str(mtv_path),
                transcript=target["transcript"],
                language=target["language"],
            )
        if caught:
            _log(f"Profile reload warning ({speaker_id}): {caught[0].message}")
        self._loaded_profiles.add(speaker_id)
        return target

    def _status_payload(self) -> dict[str, Any]:
        cpu_issue = self._cpu_problem()
        present, missing, total_bytes = self._models_present()
        manifest = self._read_manifest()
        profiles = self._read_profiles()
        if cpu_issue:
            state = "unsupported-cpu"
            detail = cpu_issue
        elif self._installing:
            state = "downloading"
            detail = "Downloading NeuTTS Mini 1 weights..."
        elif present and manifest:
            state = "ready"
            detail = f"NeuTTS Mini 1 ready offline ({self.threads} CPU threads, {len(profiles)} custom voice{'s' if len(profiles) != 1 else ''})."
        elif present and not manifest:
            state = "ready"
            detail = "NeuTTS Mini 1 model files found offline. Click Verify to confirm checksums."
        else:
            state = "not-installed"
            detail = f"Missing {len(missing)} model file(s) (~128 MB one-time download)."
        return {
            "engineVersion": ENGINE_VERSION,
            "modelId": MODEL_ID,
            "state": state,
            "modelsDir": str(self.models_dir),
            "voicesDir": str(self.voices_dir),
            "downloadedBytes": total_bytes,
            "missingFiles": missing,
            "verifiedAt": manifest.get("verifiedAt") if manifest else None,
            "smokeTestDurationMs": manifest.get("smokeTestDurationMs") if manifest else None,
            "threads": self.threads,
            "cpuProblem": cpu_issue,
            "modelLoaded": self._model is not None,
            "profileCount": len(profiles),
            "voiceEncoderInstalled": self._voice_encoder_present(),
            "telemetryDisabled": True,
            "detail": detail,
        }

    def cmd_get_status(self, _req: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "status": self._status_payload()}

    def cmd_set_threads(self, req: dict[str, Any]) -> dict[str, Any]:
        next_threads = _clamp_threads(req.get("threads"), 2)
        if next_threads != self.threads:
            self.threads = next_threads
            # Cancel any active stream before swapping model threads
            self._cancel_active_synth(wait=True)
            self._close_model()
        return {"ok": True, "threads": self.threads, "status": self._status_payload()}

    def cmd_cancel_install(self, _req: dict[str, Any]) -> dict[str, Any]:
        self._install_cancel.set()
        return {"ok": True}

    def cmd_install_models(self, _req: dict[str, Any]) -> dict[str, Any]:
        with self._install_lock:
            if self._installing:
                return {"ok": False, "code": "BUSY", "error": "An install is already running."}
            self._installing = True
            self._install_cancel.clear()

        try:
            cpu_issue = self._cpu_problem()
            if cpu_issue:
                return {"ok": False, "code": "UNSUPPORTED_CPU", "error": cpu_issue, "status": self._status_payload()}

            # Temporarily allow hub access for explicit user-initiated install (never telemetry).
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ["NEUTTS_TELEMETRY"] = "0"
            os.environ["DO_NOT_TRACK"] = "1"

            from huggingface_hub import hf_hub_download

            all_files = (*OPTIONAL_MODEL_FILES, *REQUIRED_MODEL_FILES)
            total_files = len(all_files)
            downloaded_bytes = 0
            approx_total_bytes = 128 * 1024 * 1024

            _emit(
                {
                    "event": "install_progress",
                    "state": "downloading",
                    "progressPct": 2,
                    "downloadedBytes": 0,
                    "totalBytes": approx_total_bytes,
                    "message": "Connecting to Hugging Face for NeuTTS Mini 1 (~128 MB)...",
                }
            )

            for idx, filename in enumerate(all_files):
                if self._install_cancel.is_set():
                    _emit(
                        {
                            "event": "install_progress",
                            "state": "cancelled",
                            "progressPct": 0,
                            "downloadedBytes": downloaded_bytes,
                            "totalBytes": approx_total_bytes,
                            "message": "Download cancelled.",
                        }
                    )
                    return {"ok": False, "cancelled": True, "code": "CANCELLED", "error": "Download cancelled.", "status": self._status_payload()}

                pct = min(88, int(((idx) / total_files) * 85) + 4)
                _emit(
                    {
                        "event": "install_progress",
                        "state": "downloading",
                        "progressPct": pct,
                        "downloadedBytes": downloaded_bytes,
                        "totalBytes": approx_total_bytes,
                        "currentFile": filename,
                        "message": f"Downloading {filename}...",
                    }
                )

                cached_path = Path(
                    hf_hub_download(
                        repo_id=MODEL_ID,
                        filename=filename,
                    )
                )
                target = self.models_dir / filename
                tmp_target = self.models_dir / f".tmp-{filename}"
                shutil.copyfile(cached_path, tmp_target)
                os.replace(tmp_target, target)
                downloaded_bytes += target.stat().st_size

            # Re-enable offline mode immediately after download
            os.environ["HF_HUB_OFFLINE"] = "1"

            _emit(
                {
                    "event": "install_progress",
                    "state": "verifying",
                    "progressPct": 90,
                    "downloadedBytes": downloaded_bytes,
                    "totalBytes": downloaded_bytes,
                    "message": "Verifying SHA-256 checksums...",
                }
            )

            sums = _parse_sha256sums(self.models_dir / "SHA256SUMS")
            for fname in REQUIRED_MODEL_FILES:
                expected = sums.get(fname)
                fpath = self.models_dir / fname
                if not fpath.is_file():
                    return {"ok": False, "code": "CORRUPTED", "error": f"Missing {fname} after download.", "status": self._status_payload()}
                if expected:
                    actual = _sha256_file(fpath)
                    if actual != expected:
                        return {
                            "ok": False,
                            "code": "CHECKSUM_MISMATCH",
                            "error": f"Checksum mismatch for {fname}. Delete and retry the download.",
                            "status": self._status_payload(),
                        }

            _emit(
                {
                    "event": "install_progress",
                    "state": "verifying",
                    "progressPct": 95,
                    "downloadedBytes": downloaded_bytes,
                    "totalBytes": downloaded_bytes,
                    "message": "Running offline speech synthesis check...",
                }
            )

            smoke_ms = self._run_smoke_test()
            manifest = {
                "schemaVersion": 1,
                "modelId": MODEL_ID,
                "installedAt": int(time.time() * 1000),
                "verifiedAt": int(time.time() * 1000),
                "smokeTestDurationMs": smoke_ms,
                "totalBytes": downloaded_bytes,
                "sha256": {f: _sha256_file(self.models_dir / f) for f in REQUIRED_MODEL_FILES},
            }
            _atomic_write_json(self.models_dir / MANIFEST_FILE, manifest)

            _emit(
                {
                    "event": "install_progress",
                    "state": "ready",
                    "progressPct": 100,
                    "downloadedBytes": downloaded_bytes,
                    "totalBytes": downloaded_bytes,
                    "message": f"NeuTTS Mini 1 ready offline ({smoke_ms} ms check).",
                }
            )
            return {"ok": True, "smokeLatencyMs": smoke_ms, "status": self._status_payload()}
        except Exception as exc:
            code, message = _classify_hub_error(exc)
            _emit(
                {
                    "event": "install_progress",
                    "state": "error",
                    "progressPct": 0,
                    "downloadedBytes": 0,
                    "totalBytes": 128 * 1024 * 1024,
                    "message": message,
                }
            )
            return {"ok": False, "code": code, "error": message, "status": self._status_payload()}
        finally:
            os.environ["HF_HUB_OFFLINE"] = "1"
            with self._install_lock:
                self._installing = False

    def _run_smoke_test(self) -> int:
        model = self._ensure_model(allow_offline=True)
        t0 = time.monotonic()
        total_samples = 0
        for chunk in model.infer_stream("Ready.", speaker="nora", language="en", sentences=False):
            total_samples += len(chunk)
            if total_samples >= 4800:
                break
        if total_samples <= 0:
            raise RuntimeError("Offline smoke test produced empty audio.")
        return int((time.monotonic() - t0) * 1000)

    def cmd_verify(self, _req: dict[str, Any]) -> dict[str, Any]:
        try:
            present, missing, total_bytes = self._models_present()
            if not present:
                return {
                    "ok": False,
                    "code": "NOT_INSTALLED",
                    "error": f"Missing model files: {', '.join(missing)}",
                    "status": self._status_payload(),
                }
            sums = _parse_sha256sums(self.models_dir / "SHA256SUMS")
            for fname in REQUIRED_MODEL_FILES:
                expected = sums.get(fname)
                if expected:
                    actual = _sha256_file(self.models_dir / fname)
                    if actual != expected:
                        return {
                            "ok": False,
                            "code": "CHECKSUM_MISMATCH",
                            "error": f"Checksum mismatch for {fname}. Delete and reinstall the model.",
                            "status": self._status_payload(),
                        }
            smoke_ms = self._run_smoke_test()
            existing = self._read_manifest() or {}
            manifest = {
                "schemaVersion": 1,
                "modelId": MODEL_ID,
                "installedAt": int(existing.get("installedAt") or time.time() * 1000),
                "verifiedAt": int(time.time() * 1000),
                "smokeTestDurationMs": smoke_ms,
                "totalBytes": total_bytes,
                "sha256": {f: _sha256_file(self.models_dir / f) for f in REQUIRED_MODEL_FILES},
            }
            _atomic_write_json(self.models_dir / MANIFEST_FILE, manifest)
            return {"ok": True, "smokeLatencyMs": smoke_ms, "status": self._status_payload()}
        except Exception as exc:
            return {"ok": False, "code": "VERIFY_FAILED", "error": str(exc), "status": self._status_payload()}

    def _cancel_active_synth(self, request_id: str | None = None, wait: bool = False) -> None:
        thread_to_join: threading.Thread | None = None
        with self._synth_lock:
            if request_id is None or self._active_request_id == request_id:
                self._cancel_event.set()
                thread_to_join = self._synth_thread
        if wait and thread_to_join is not None and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=3.0)

    def cmd_cancel(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("requestId")
        self._cancel_active_synth(req_id if isinstance(req_id, str) and req_id else None, wait=False)
        return {"ok": True}

    def cmd_synthesize_stream(self, req: dict[str, Any]) -> dict[str, Any]:
        import numpy as np

        request_id = str(req.get("requestId", "")).strip()
        text = str(req.get("text", "")).strip()
        requested_voice = str(req.get("voice", "") or "nora").strip()
        language = _normalize_language(req.get("language", "en"))

        if not request_id:
            return {"ok": False, "code": "INVALID_PARAMS", "error": "requestId is required."}
        if not text:
            return {"ok": False, "code": "INVALID_PARAMS", "error": "text is empty."}

        char_limit = MAX_CJK_CHARS if _is_cjk_language(language) else MAX_TEXT_CHARS
        if len(text) > char_limit:
            text = text[:char_limit]

        # Cancel any prior synthesis cleanly before launching the new one.
        self._cancel_active_synth(wait=True)

        cancel_event = threading.Event()
        with self._synth_lock:
            self._active_request_id = request_id
            self._cancel_event = cancel_event

        def worker() -> None:
            t0 = time.monotonic()
            ttfa_ms: int | None = None
            total_samples = 0
            seq = 0
            used_fallback = False
            fallback_voice_id: str | None = None

            try:
                model = self._ensure_model(allow_offline=True)
                speaker = requested_voice
                if speaker not in BUILTIN_SPEAKERS:
                    prof = self._ensure_profile_loaded(model, speaker)
                    if prof is None:
                        speaker = "nora"
                        used_fallback = True
                        fallback_voice_id = "nora"
                    elif not req.get("language"):
                        language_eff = prof["language"]
                    else:
                        language_eff = language
                else:
                    language_eff = language

                if speaker in BUILTIN_SPEAKERS:
                    language_eff = language

                pending: list[np.ndarray] = []
                pending_len = 0

                def flush_pending() -> None:
                    nonlocal pending, pending_len, ttfa_ms, total_samples, seq
                    if not pending:
                        return
                    buf = np.concatenate(pending) if len(pending) > 1 else pending[0]
                    pending = []
                    pending_len = 0
                    if buf.size == 0:
                        return
                    if ttfa_ms is None:
                        ttfa_ms = int((time.monotonic() - t0) * 1000)
                    total_samples += int(buf.size)
                    _emit(
                        {
                            "event": "audio_chunk",
                            "requestId": request_id,
                            "seq": seq,
                            "sampleRate": SAMPLE_RATE,
                            "samples": int(buf.size),
                            "pcm16B64": _float32_to_pcm16_b64(buf),
                        }
                    )
                    seq += 1

                for piece in model.infer_stream(
                    text,
                    speaker=speaker,
                    language=language_eff,
                    sentences=True,
                ):
                    if cancel_event.is_set() or self._shutdown_requested:
                        _emit(
                            {
                                "event": "audio_done",
                                "requestId": request_id,
                                "ok": False,
                                "cancelled": True,
                                "chunks": seq,
                                "ttfaMs": ttfa_ms,
                                "durationMs": int((time.monotonic() - t0) * 1000),
                                "audioMs": int((total_samples / SAMPLE_RATE) * 1000),
                            }
                        )
                        return

                    arr = np.asarray(piece, dtype=np.float32)
                    if arr.size == 0:
                        continue
                    pending.append(arr)
                    pending_len += int(arr.size)
                    if pending_len >= TARGET_SLICE_SAMPLES:
                        flush_pending()

                flush_pending()

                _emit(
                    {
                        "event": "audio_done",
                        "requestId": request_id,
                        "ok": True,
                        "cancelled": False,
                        "chunks": seq,
                        "usedFallback": used_fallback,
                        **({"fallbackVoiceId": fallback_voice_id} if fallback_voice_id else {}),
                        "ttfaMs": ttfa_ms,
                        "durationMs": int((time.monotonic() - t0) * 1000),
                        "audioMs": int((total_samples / SAMPLE_RATE) * 1000),
                    }
                )
            except Exception as exc:
                _emit(
                    {
                        "event": "audio_done",
                        "requestId": request_id,
                        "ok": False,
                        "cancelled": False,
                        "error": str(exc)[:300],
                        "chunks": seq,
                        "ttfaMs": ttfa_ms,
                        "durationMs": int((time.monotonic() - t0) * 1000),
                        "audioMs": int((total_samples / SAMPLE_RATE) * 1000),
                    }
                )
            finally:
                with self._synth_lock:
                    if self._active_request_id == request_id:
                        self._active_request_id = None
                        self._synth_thread = None

        t = threading.Thread(target=worker, daemon=True)
        with self._synth_lock:
            self._synth_thread = t
        t.start()
        return {"ok": True, "requestId": request_id, "started": True}

    def cmd_list_profiles(self, _req: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "profiles": self._read_profiles()}

    def cmd_clone_voice(self, req: dict[str, Any]) -> dict[str, Any]:
        name = str(req.get("name", "")).strip()
        transcript = str(req.get("transcript", "")).strip()
        language = _normalize_language(req.get("language", "en"))
        wav_path_raw = str(req.get("wavPath", "")).strip()

        if not name or len(name) > 80:
            return {"ok": False, "code": "INVALID_PARAMS", "error": "Voice name must be 1–80 characters."}
        if name.lower() in BUILTIN_SPEAKERS:
            return {"ok": False, "code": "INVALID_PARAMS", "error": f"'{name}' conflicts with a built-in voice name."}
        if not transcript or len(transcript) > 1000:
            return {"ok": False, "code": "INVALID_PARAMS", "error": "Please enter the exact transcript spoken in the sample."}
        if not wav_path_raw:
            return {"ok": False, "code": "INVALID_PARAMS", "error": "A WAV audio sample file is required."}

        wav_path = Path(wav_path_raw).expanduser().resolve()
        if not wav_path.is_file():
            return {"ok": False, "code": "FILE_NOT_FOUND", "error": "The selected audio file could not be found."}

        try:
            mono, sr, duration_s = _load_wav_mono_float32(wav_path)
        except Exception as exc:
            return {"ok": False, "code": "INVALID_AUDIO", "error": f"Could not read audio file: {exc}"}

        if duration_s < MIN_SAMPLE_SECONDS:
            return {"ok": False, "code": "AUDIO_TOO_SHORT", "error": "Sample is too short. Record at least 3 seconds (5–8 seconds works best)."}
        if duration_s > MAX_SAMPLE_SECONDS:
            return {"ok": False, "code": "AUDIO_TOO_LONG", "error": f"Sample is {duration_s:.1f}s long. NeuTTS accepts up to 20 seconds (5–8 seconds works best)."}

        self._cancel_active_synth(wait=True)

        profiles = self._read_profiles()
        existing_ids = {p["id"] for p in profiles}
        profile_id = _make_profile_id(name, existing_ids)
        mtv_name = f"{profile_id}.mtv"
        mtv_path = self.voices_dir / mtv_name
        if not _is_safe_path_under(self.voices_dir, mtv_path):
            return {"ok": False, "code": "INVALID_PATH", "error": "Invalid destination voice path."}

        t0 = time.monotonic()
        caught_warnings: list[str] = []
        try:
            self._ensure_voice_encoder_downloaded()
            model = self._ensure_model(allow_offline=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.add_voice(
                    name=profile_id,
                    audio=(mono, sr),
                    transcript=transcript,
                    language=language,
                    save_as=str(mtv_path),
                )
            for w in caught:
                msg = str(w.message).strip()
                if msg and msg not in caught_warnings:
                    caught_warnings.append(msg)
            self._loaded_profiles.add(profile_id)
        except Exception as exc:
            try:
                if mtv_path.exists():
                    mtv_path.unlink()
            except OSError:
                pass
            return {"ok": False, "code": "CLONE_FAILED", "error": f"Voice cloning failed: {exc}"}

        encode_ms = int((time.monotonic() - t0) * 1000)
        profile = {
            "id": profile_id,
            "name": name,
            "language": language,
            "transcript": transcript,
            "mtvFile": mtv_name,
            "createdAt": int(time.time() * 1000),
            "durationSec": round(duration_s, 2),
            "warnings": caught_warnings,
            "byteSize": int(mtv_path.stat().st_size) if mtv_path.is_file() else 0,
        }
        profiles.append(profile)
        self._write_profiles(profiles)
        return {
            "ok": True,
            "profile": profile,
            "warnings": caught_warnings,
            "encodeDurationMs": encode_ms,
        }

    def cmd_rename_profile(self, req: dict[str, Any]) -> dict[str, Any]:
        pid = str(req.get("profileId", "")).strip()
        new_name = str(req.get("name", "")).strip()
        if not pid or not SAFE_ID_RE.match(pid):
            return {"ok": False, "code": "INVALID_PARAMS", "error": "Invalid voice profile ID."}
        if not new_name or len(new_name) > 80:
            return {"ok": False, "code": "INVALID_PARAMS", "error": "Voice name must be 1–80 characters."}

        profiles = self._read_profiles()
        found = next((p for p in profiles if p["id"] == pid), None)
        if not found:
            return {"ok": False, "code": "NOT_FOUND", "error": "Voice profile not found."}
        found["name"] = new_name
        self._write_profiles(profiles)
        return {"ok": True, "profile": found, "profiles": profiles}

    def cmd_delete_profile(self, req: dict[str, Any]) -> dict[str, Any]:
        pid = str(req.get("profileId", "")).strip()
        if not pid or not SAFE_ID_RE.match(pid):
            return {"ok": False, "code": "INVALID_PARAMS", "error": "Invalid voice profile ID."}

        profiles = self._read_profiles()
        target = next((p for p in profiles if p["id"] == pid), None)
        if not target:
            return {"ok": False, "code": "NOT_FOUND", "error": "Voice profile not found."}

        self._cancel_active_synth(wait=True)
        mtv_path = self.voices_dir / target["mtvFile"]
        if _is_safe_path_under(self.voices_dir, mtv_path) and mtv_path.is_file():
            try:
                mtv_path.unlink()
            except OSError:
                pass
        with self._model_lock:
            if self._model is not None and pid in self._loaded_profiles:
                try:
                    self._model.remove_voice(pid)
                except Exception:
                    pass
                self._loaded_profiles.discard(pid)

        remaining = [p for p in profiles if p["id"] != pid]
        self._write_profiles(remaining)
        return {"ok": True, "profiles": remaining}

    def cmd_shutdown(self, _req: dict[str, Any]) -> dict[str, Any]:
        self._shutdown_requested = True
        self._install_cancel.set()
        self._cancel_active_synth(wait=True)
        self._close_model()
        return {"ok": True}

    def dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", "")).strip()
        handlers = {
            "get_status": self.cmd_get_status,
            "install_models": self.cmd_install_models,
            "cancel_install": self.cmd_cancel_install,
            "verify": self.cmd_verify,
            "synthesize_stream": self.cmd_synthesize_stream,
            "cancel": self.cmd_cancel,
            "clone_voice": self.cmd_clone_voice,
            "list_profiles": self.cmd_list_profiles,
            "rename_profile": self.cmd_rename_profile,
            "delete_profile": self.cmd_delete_profile,
            "set_threads": self.cmd_set_threads,
            "shutdown": self.cmd_shutdown,
        }
        fn = handlers.get(cmd)
        if fn is None:
            return {"ok": False, "code": "UNKNOWN_CMD", "error": f"Unknown command: {cmd}"}
        return fn(req)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eave NeuTTS Mini 1 headless NDJSON service")
    parser.add_argument("--models-dir", required=True, help="Directory for NeuTTS GGUF model files")
    parser.add_argument("--voices-dir", required=True, help="Directory for user-cloned .mtv voices")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads (1..4)")
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args()
    # Redirect ordinary stdout prints (e.g. "Loading NeuTTS Mini 1 from...") to stderr
    # so `_REAL_STDOUT` carries strictly valid NDJSON messages.
    sys.stdout = sys.stderr

    service = NeuTtsEngineService(
        models_dir=Path(args.models_dir),
        voices_dir=Path(args.voices_dir),
        threads=args.threads,
    )
    _emit({"event": "ready", "version": ENGINE_VERSION, "status": service._status_payload()})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("Request must be a JSON object.")
            req_id = req.get("id")
        except Exception as exc:
            _emit({"id": req_id, "ok": False, "code": "INVALID_JSON", "error": str(exc)})
            continue

        try:
            result = service.dispatch(req)
        except Exception as exc:
            result = {"ok": False, "code": "INTERNAL_ERROR", "error": str(exc)[:300]}

        reply = {"id": req_id, **result}
        _emit(reply)
        if req.get("cmd") == "shutdown":
            break

    service.cmd_shutdown({})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
