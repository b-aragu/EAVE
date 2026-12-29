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
- Added process-wide `sys.stdout = sys.stderr` redirection in `service.py` after `_parse_args()` (preserving `_REAL_STDOUT` exclusively for `_emit()`), fixing a thread-race NDJSON stdout leak caught during concurrent preview + training verification.

## 6. Live Camera Preview & Guided Personal Neural Training

Added directly inside **Settings → Eye contact** (also linked via **Live Interview Setup → Preview & setup**):

- **Live in-app camera preview (`set_preview` / `preview_frame`)**:
  - Dedicated in-memory `subscribePreview` fast path routed exclusively to the control window (never forwarded to the overlay, diagnostics, tray, or status listeners).
  - Supports **Side-by-side Compare** (`640×240` JPEG, original vs. corrected), **Single view** (`640×480` JPEG), **Mirror**, live gaze metadata pill, and calibration/training overlays.
  - Auto-stops and releases `/dev/video0` cleanly on component unmount, control window close, or renderer crash (`setPreview(false, { stopCapture: true })`).
- **Pure-Python guided personal model training (`engine/eye-contact/core/trainer.py`)**:
  - Zero PyQt6 dependencies; 6-step ~20 s capture schedule (10 Hz eye-pair sampling) with live `training_progress` events (`collecting` → `training` → `completed` / `cancelled` / `error`).
  - Writes personalized checkpoints atomically to `<userData>/eye-contact/models/gaze_correction.pth` alongside a tiny `gaze_correction.meta.json` sidecar so PyTorch stays 100% lazy on startup (`HAS_TORCH` uses `importlib.util.find_spec("torch")`).
  - Never overwrites bundled checkpoints; supports **Cancel** and **Reset to bundled**, and clears `<userData>/eye-contact/models` on `eraseLocalData()`.
- **Do you need training?**
  - **Balanced (Geometric)** needs **no training** — just a 2 s calibration and good front lighting; it remains the crispest, lowest-CPU default.
  - **Neural Quality (DeepWarp)** benefits from a well-lit 20 s personal training pass because the bundled 184-pair checkpoint is softer/blurrier on real eye crops.
- **Verification (2026-12-29)**:
  - `npm run typecheck && npm run lint && npm test && npm run build`: **PASS** (**228/228** tests passing, including new preview fast-path and training lifecycle unit tests in `tests/eyeContact.test.ts`).
  - `py_compile` on `service.py`, `core/engine.py`, `core/trainer.py`: **PASS**.
  - Isolated Linux hardware check (`/dev/video0`, temp `--data-dir`, `engine/eye-contact/.venv/bin/python`): `ready` (`models_verified=True`, `neural_loaded=False`, `source="bundled"`) → `configure(standby)` → `set_preview(compare=True)` **`(240, 640, 3)` JPEG** → `set_preview(compare=False)` **`(480, 640, 3)` JPEG** → `train_start` (`collecting` `"Look LEFT"`) → `train_cancel` (`cancelled`) → `set_preview(False, stop_capture=True)` (`service_mode="standby"`, `capturing=False`) → `shutdown` (`exit_code=0`, `lock_exists=False`, bundled `gaze_correction.pth` SHA-256 unchanged, zero orphan processes).
  - Visually inspected decoded compare JPEG (`640×240`).
  - Note: Full end-to-end 20 s training completion with a lit face in frame was not run during automated verification (camera pointed upward at wall/ceiling), and Windows/macOS virtual camera paths remain unverified on Linux.

## 7. Training Pipeline v2 — Sharper Targets, Warm-Start & Guided UX

Upgraded the entire Eye Contact personal training pipeline (keeping zero PyQt6 dependencies and lazy PyTorch imports):

- **Sharper geometric targets (`core/eye_corrector.py`)**: Upgraded RGB iris warp from `cv2.INTER_LINEAR` to `cv2.INTER_CUBIC` (clipped to `[0, 255]`), while keeping alpha masks linear to avoid halos.
- **Improved DeepWarp loss & quality filtering (`core/gaze_model.py`)**:
  - `GazeCorrectionNet.forward(..., return_aux=True)` exposes `(corrected, flow, delta)` for training regularizers (default `return_aux=False` keeps inference unchanged).
  - Upgraded `compute_gaze_loss()` to **Charbonnier loss** (`10×` weight on changed iris/sclera pixels) + **skin-identity anchor** (`1.5×` on static skin/eyelids) + **eye-focused gradient loss** (`0.75×`) + **DeepWarp flow TV smoothness** (`0.08×`) + **delta sparsity regularization** (`0.15×`).
  - Added `assess_eye_patch_quality()` checking luminance, glare, and Laplacian sharpness, plus `identity_mode=True` for exact zero-artifact center-gaze pairs and `cal_offset` alignment with `NeuralCorrector`.
- **Upgraded trainer (`core/trainer.py`)**:
  - 5-direction bucketing (`center`/`left`/`right`/`up`/`down`), near-duplicate frame filtering, and atomic incremental dataset storage (`personal_pairs.npz`, capped per bucket at 120 pairs / 600 max).
  - Warm-start fine-tuning from bundled/existing checkpoint, stratified 80/20 train/val split, balanced `WeightedRandomSampler`, richer brightness/contrast/color-temp/gamma/noise/flip augmentations, warmup + cosine LR, EMA shadow weights, early stopping, and a validation safety gate (refuses to overwrite a working model unless `val_loss < baseline_loss * 0.98`).
  - Emits `improvement_pct`, `sharpness_ratio`, `quality_grade` (`excellent` / `good` / `fair`), and per-direction `coverage` into `gaze_correction.meta.json`.
- **Guided visual target UX (`service.py`, `EyeContactSettingsPanel.tsx`)**:
  - `0.55 s` settle pause before sampling each step (prevents mid-saccade blur), ~12 Hz capture, optional lazy `IrisSegmenter` mask support, and automatic neutral `cal_offset` calibration from Step 1.
  - Animated glowing target dot inside the live camera preview, live amber coaching pills for dark/glare/blur/no-face frames, 5-direction coverage indicators (`C`/`L`/`R`/`U`/`D`), **Quick (~18s)** / **Train personal model (~30s)** / **Add lighting / samples (~18s)** modes, auto-switch to Compare view on completion, and inline Quality / Clarity gain / Sharpness / Directions summary strip.
- **Verification (2026-12-29)**:
  - `py_compile` on all 5 Python files: **PASS**.
  - Synthetic warm-start CPU training (`engine/eye-contact/.venv/bin/python`, 2-core Intel i5-7200U):
    - `RUN1_STANDARD` (120 pairs, 35 ep, contended CPU): **`ok=True`**, `warm_started=True`, **`+66.0%`** clarity gain, **`78.7%`** sharpness, grade **`good`**.
    - `RUN2_APPEND` (170 pairs via `personal_pairs.npz`, 20 ep): **`ok=True`**, **`+86.8%`** clarity gain, **`86.3%`** sharpness, grade **`excellent`**, loaded cleanly by `NeuralCorrector`.
    - `IDLE_CPU_25EP` (120 pairs, 25 ep, idle CPU): **`38.98 s`**, **`ok=True`**, **`+77.8%`** clarity gain, **`82.0%`** sharpness, grade **`excellent`**.
  - Real `/dev/video0` hardware check (`train_start(mode="quick")`): emitted `step_index: 1/6`, `target: {x: 0.5, y: 0.08}`, `quality_hint: "ok"`, `coverage` → `train_cancel` (`cancelled`) → `set_preview(False, stop_capture=True)` (`standby`) → `shutdown` (`exit_code=0`, `lock_exists=False`, bundled `gaze_correction.pth` SHA-256 unchanged).
  - `npm run typecheck && npm run lint && npm test && npm run build`: **PASS** (**228/228** tests passing).
  - Note: Full end-to-end training completion with a lit face in frame was not run during automated verification (webcam aimed upward at wall/ceiling), and Windows/macOS virtual camera paths remain unverified on Linux.
