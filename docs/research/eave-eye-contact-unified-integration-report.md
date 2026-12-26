# Eave × Open-Broadcast Unified Integration Report

## 1. Decision Summary

**Architecture chosen:** **Option C — Hybrid Unified Subsystem** inside `/home/starnex/Documents/keet`.

- Open-Broadcast's proven headless Python gaze-correction engine (`GazeEngine`, MediaPipe 478-landmark detector, Telea/iris-transplant geometric corrector, lazy-loaded DeepWarp neural corrector, eye-ROI temporal smoother) is now embedded directly inside Eave at `engine/eye-contact/`.
- Electron Main (`EyeContactManager` + `settings.ts` + `diagnostics.ts` + `tray.ts`) is the **single authoritative owner** of configuration, lifecycle, hold arbitration, crash recovery, stale-lock cleanup, diagnostics, and UI.
- `/home/starnex/Documents/Open-Broadcast` was kept completely untouched as the historical repository and training source.
- `/etc/modprobe.d/v4l2loopback.conf` was kept untouched; Eave dynamically discovers any `v4l2loopback` device regardless of card label (`"OpenBroadcast"` or `"Eave Camera"`).

## 2. Active Verified Model Inventory (`engine/eye-contact/models/`)

Verified via `engine/eye-contact/models/manifest.json` (SHA-256). Legacy backup checkpoints (`models/backups/*.legacy.pth`, 7.7 MB) and training datasets (`data/*.npz`) are excluded from Eave.

| File | Size | SHA-256 | Purpose |
|---|---:|---|---|
| `weights/face_landmarker.task` | 3,758,596 B | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` | MediaPipe FaceLandmarker (required) |
| `gaze_correction.pth` | 348,339 B | `cb4430ccc753370756de18e93008fd5a3caa32cf9364f0e6db4012a746be2a1e` | DeepWarp Neural Quality (79K params, lazy) |
| `iris_segmenter.pth` | 248,757 B | `e7e5d9dc87321cf1561ffdba2ff28255be52e678a0e64a5ebb6b1e946fe57925` | Clipped iris segmenter (56K params, optional) |

## 3. Authoritative 8-State Machine

Derived deterministically by `deriveEyeContactState()` in `src/shared/eyeContact.ts`:

`disconnected` · `initializing` · `standby` · `active` · `model_loading` · `camera_unavailable` · `virtcam_unavailable` · `recovering`

### Hold Arbitration Rules
- Independent holds: `manualHold`, `sessionHold` (Eave Live Interview), and `consumerApp` (external call reading the virtual camera).
- Stopping Live Interview clears `sessionHold` only — active video calls remain uninterrupted.
- Leaving a video call clears `consumerApp` after a 3 s grace period — active Live Interviews or manual sessions remain uninterrupted.
- Clicking **Pause camera** (Settings or System Tray) clears holds immediately and releases the physical webcam.
- `before-quit` awaits `eyeContactManager.shutdown()` cleanly, preventing orphan processes holding `/dev/video0`.

## 4. Packaging & Cross-Platform Status

- `electron-builder.yml` bundles `engine/eye-contact/` into `resources/eye-contact` (excluding `.venv/`, `__pycache__/`, `*.pyc`, and `models/backups/`).
- Lean runtime manifests provided:
  - `engine/eye-contact/requirements-runtime.txt` (CPU-only headless: `opencv-python-headless`, `mediapipe`, `numpy`, `pyvirtualcam`, `psutil`; excludes PyQt6 and 5.2 GB of unused CUDA/Triton wheels).
  - `engine/eye-contact/requirements-neural-cpu.txt` (optional CPU-only PyTorch `torch==2.16.0+cpu`).
- Verified isolated venv (`engine/eye-contact/.venv`, Python 3.12 via `uv`, gitignored): **1.5 GB** total (down from **6.3 GB** — saved **4.8 GB**; `mediapipe` pulls `opencv-contrib-python` and `matplotlib` transitively).
- Verified real Linux hardware benchmarks (`/dev/video0` ↔ `/dev/video10`, isolated temp `--data-dir`):
  - Cold startup: **1.34 s** | Warm startup: **5.45 s** | `models_verified=True` (SHA-256)
  - Standby idle: **148.5–149.0 MB RAM**, **7.5% CPU**, `video10_state=capture` (webcam LED off)
  - Active streaming (Balanced): **26.4–27.8 cam / 26.6–27.7 proc / 26.6–27.7 virtcam FPS**, **27.0–48.6% CPU**, **161.7–161.8 MB RAM**
  - Direct `/dev/video0` detection + clear: **PASS**
  - Auto-wake on `/dev/video10` → **57 live frames** → 3 s auto-sleep: **PASS**
  - Hold arbitration (Eave session stop kept active consumer running): **PASS**
  - Non-blocking async neural load: **1.5 ms** IPC reply (`model_loading=True`), `loaded=True` (**365.1 MB RAM** after lazy `torch 2.16.0+cpu` load): **PASS**
  - Duplicate lock rejection: **exit `2`, `ALREADY_RUNNING`** | Clean shutdown: **exit `0`, `lock_exists=False`**
- Platform support matrix (honest):
  - **Linux**: Verified end-to-end with `/dev/video0` + `v4l2loopback` (`/dev/video10`).
  - **Windows**: Compatible via DirectShow + OBS Virtual Camera (driver required; standby consumer scan is Linux-only).
  - **macOS**: Compatible via OBS Virtual Camera; native `CMIOExtension` remains a future milestone.

## 5. Additional Reliability Fixes

- Fixed the intermittent 220/221 Eave test failure in `src/main/audio/linuxSystemAudio.ts` by replacing `execFileSync("which", ...)` (1.5 s timeout cached permanently on flake) with pure-Node `hasExecutableInPath()`.
- Replaced double full `/proc/<pid>/fd` scans in `service.py` with a single-pass `_scan_device_openers()`.
- Switched neural PyTorch loading to a non-blocking background loader thread emitting `model_loading` events so IPC never times out.
- Added unified `eyeContact` settings persistence in `settings.ts` (with non-destructive one-time import from `~/.openbroadcast/config.json`), persisted gaze calibration offsets, `app:eraseAllData` cleanup, and redacted safe diagnostics export.
