# NeuTTS Mini 1 Evaluation & Eave Integration Report

**Date:** January 2027  
**Target Model:** `neuphonic/neutts-mini-1` (`neutts==2.1.0`, rev `0d00c58515ae2063ef41a9781a64005a0bab6ed0`)  
**Official Sources:**
- Model card: https://huggingface.co/neuphonic/neutts-mini-1
- Repository: https://github.com/neuphonic/neutts

---

## 1. Executive Summary

NeuTTS Mini 1 passed every hardware, quality, latency, memory, privacy, and voice-cloning check on the target CPU-only laptop and is now integrated into Eave as a first-class, offline, streaming text-to-speech provider (`provider: "neutts"`) alongside Kokoro-82M, OpenAI, Gemini, Groq, and System Speech.

- **Zero PyTorch / zero GPU:** The embedded Python 3.12 virtualenv (`engine/neutts/.venv`) contains only 20 CPU-only packages (~114 MB). `libneutts.so` links strictly against standard C/C++ system libraries (`libdl`, `libpthread`, `libstdc++`, `libm`, `libgcc_s`, `libc`).
- **Small offline footprint:** All three quantized GGUF files total **122 MiB** (`127,744,256` bytes), SHA-256 verified against upstream `SHA256SUMS`.
- **Fast on dual-core CPU:** Real-time factor (RTF) of **0.337** (`nora`) and **0.472** (`arthur`) at `n_threads=2`, with streaming **TTFA of 0.378 s** on a long interview paragraph.
- **Steady memory, no leak:** Cold load adds `+167.0 MB` RSS (`33.8 MB → 200.8 MB`); warm calls stay flat at **283.0 MB**; peak HWM across the entire benchmark suite was **350.3 MB**.
- **Privacy enforced:** Upstream telemetry is **ON by default** (`telemetry_enabled: 1`). Eave hard-disables it with all three controls (`NEUTTS_TELEMETRY=0`, `DO_NOT_TRACK=1`, and `NeuTTSMini(..., telemetry=False)`), confirmed `telemetry_enabled: 0`.
- **Existing providers preserved:** Kokoro, OpenAI, Gemini, Groq, and System Speech remain intact and unchanged.

---

## 2. Target Hardware & Baseline

| Component | Measured Value |
| --- | --- |
| CPU | Intel Core i5-7200U (`2 cores / 4 threads`, `x86_64`) |
| SIMD Support | `avx2`, `fma`, `f16c`, `sse4_2` (`neutts._runtime._cpu_problem()` → `None`) |
| RAM / Swap | `7.0 GiB` RAM (~2.8 GiB available), `4.0 GiB` swap |
| Disk (`/`) | `231 GB` total, `13 GB` free (95% used) |
| Audio Stack | `pw-play`, `aplay`, `spd-say` (Speech Dispatcher + `espeak-ng 1.52.0`) |

### Baseline Comparison Caveat (Kokoro vs System Speech)

- **System Speech baseline:** `spd-say -o espeak-ng -L` returned **14,806 lines in 6.172 s**, outputting robotic eSpeak-NG synthesis on Linux.
- **Kokoro-82M caveat:** Although `kokoro-js` and `onnxruntime-node` are installed in `node_modules`, Kokoro's **~92 MB** model pack was **not downloaded** in `~/.config/eave/models/kokoro/` on this machine during evaluation. Therefore, side-by-side runtime comparison was measured directly against System Speech (`spd-say`), while Kokoro comparison is architectural only (Kokoro: 27 US/UK English voices, non-streaming chunk synthesis, no voice cloning, ~92 MB download; NeuTTS Mini 1: 20 voices across 9 languages, true token/sentence streaming, local `.mtv` voice cloning, ~128 MB download including voice encoder).

---

## 3. Standalone Real-Hardware Benchmarks (`n_threads=2`, Offline)

All runs executed with `HF_HUB_OFFLINE=1`, `NEUTTS_TELEMETRY=0`, `DO_NOT_TRACK=1`, `neural_engine="off"`, `telemetry=False`, `sample_rate=24000`, `compute="cpu"`.

| Benchmark | Duration | Gen Time | TTFA | RTF | RMS / Peak | Clip % / NaN | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Cold model load | — | `0.486 s` | — | — | — | — | RSS `33.8 → 200.8 MB` (`+167.0 MB`) |
| Short sentence (`arthur`, UK male) | `3.00 s` | `1.416 s` | — | `0.472` | `0.1080 / 0.6231` | `0.0% / false` | `184.5%` CPU (1-core equiv.) |
| Short sentence (`nora`, US female) | `3.12 s` | `1.050 s` | — | `0.337` | `0.0879 / 0.6493` | `0.0% / false` | Recommended default voice |
| Long interview paragraph (`nora`, streaming) | `18.36 s` | `6.195 s` | `0.378 s` | `0.337` | `0.0609 / 0.5425` | `0.0% / false` | 37 chunks (first 5: `0.378, 0.454, 0.496, 0.626, 0.822 s`) |
| Numbers/dates/currency (`arthur`, `infer_with_words`) | `10.46 s` | `3.699 s` | — | `0.354` | `0.1004 / 0.6689` | `0.0% / false` | 14 word timings cleanly aligned |
| Mid-stream cancel (break after 2 chunks) | — | `0.621 s` | — | — | — | — | Clean early abort |

### Warm Stability (5 Consecutive Calls, `nora`)

| Call | Gen Time | Audio Duration | RTF | RSS (MB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `1.057 s` | `2.76 s` | `0.383` | `283.0` |
| 2 | `1.135 s` | `3.00 s` | `0.378` | `283.0` |
| 3 | `0.674 s` | `2.76 s` | `0.244` | `283.0` |
| 4 | `1.507 s` | `3.12 s` | `0.483` | `283.0` |
| 5 | `1.366 s` | `2.92 s` | `0.468` | `283.0` |

Memory remained completely flat at **283.0 MB** across all 5 calls (zero leak).

### CPU Thread Sweep (`n_threads = 1..4`)

| Threads | Load Time | TTFA | Gen Time | Audio | RTF | CPU (1-core %) | RSS (MB) | HWM (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.373 s` | `1.219 s` | `3.576 s` | `3.18 s` | `1.125` | `78.9%` | `298.2` | `350.3` |
| **2 (default)** | `0.352 s` | **`0.457 s`** | `1.694 s` | `2.94 s` | **`0.576`** | `194.8%` | `300.1` | `350.3` |
| 3 | `0.334 s` | `0.367 s` | `1.363 s` | `3.08 s` | `0.442` | `272.0%` | `321.1` | `350.3` |
| 4 | `0.496 s` | `0.157 s` | `2.835 s` | `2.96 s` | `0.958` | `270.6%` | `339.9` | `350.3` |

`n_threads=2` is chosen as the default because `n_threads=1` falls below real-time (`RTF 1.125`), while `n_threads=4` **regresses** to `RTF 0.958` due to hyperthread contention on this 2-core CPU. `n_threads=2` leaves headroom for Live Interview audio capture and transcription. Users can tune `1–4` under **Advanced** in Voice Settings.

### Voice Cloning (`.mtv`) Standalone Round-Trip

- Reference audio: `4.6 s`
- Encode time: **`13.156 s`** → **`115,136` bytes** `.mtv` file
- Quality warning surfaced: *"There may be a sound just before the first word or after the last; trimming it can help."*
- `tts.close()` dropped RSS to **`137.9 MB`**
- Offline re-init: **`0.953 s`**, `.mtv` reload: **`392.28 ms`** (no encoder rerun)
- Output audio: `2.26 s`, RMS `0.0864`, peak `0.4634`, `0.0%` clip, no NaN

### Output Quality Verification

All 5 generated WAVs (`arthur_short.wav`, `nora_short.wav`, `nora_interview.wav`, `arthur_numbers.wav`, `cloned_test.wav`) were inspected via audio playback/transcription and rendered accurately, including `"May 3rd, 2026, Dr. Patel cut P99 API latency by 42.5% and saved $12,500 per month on AWS"`, `"PostgreSQL"`, `"idempotency key"`, and `"120 milliseconds"`.

---

## 4. Integrated `engine/neutts/service.py` End-to-End Smoke Tests

Tested directly against `~/.config/eave/models/neutts/` (all 3 GGUFs + `config.json` + `LICENSE` + `SHA256SUMS` copied from the SHA-256 verified eval download) with `HF_HUB_OFFLINE=1 NEUTTS_TELEMETRY=0 DO_NOT_TRACK=1`:

- **Offline `verify`:** `ok: true`, `smokeLatencyMs: 1619`, wrote verified `manifest.json`.
- **`synthesize_stream` (`nora`):** `ok: true`, `chunks: 6`, `ttfaMs: 867`, `durationMs: 2626`, `audioMs: 3600`.
- **`cancel` mid-stream:** `cancelled: true`, `chunks: 1`, `durationMs: 1371`.
- **Clean `shutdown`:** `EXIT: 0`.
- **Isolated `clone_voice` / `synthesize_stream` / `rename_profile` / `delete_profile` round-trip** (temp `--voices-dir` `/tmp/eave-neutts-clone-check`, removed afterward):
  - `clone_voice`: `ok: true`, `byteSize: 74024`, `encodeDurationMs: 6778`, surfaced 3 real NeuTTS recording warnings.
  - `synthesize_stream` with cloned ID: `ok: true`, `chunks: 4`, `ttfaMs: 784`, `audioMs: 2420`, `usedFallback: false`.
  - `rename_profile`: `ok: true`, updated name in `profiles.json`.
  - `delete_profile`: `ok: true`, `remaining: 0`, `mtvExists: false`.

> **Bug caught and fixed during round-trip testing:** `cmd_rename_profile` and `cmd_delete_profile` initially read `req["id"]` as the profile ID, colliding with the JSON-RPC correlation `id` in `LocalNeuTtsManager.sendRpc()`. Fixed cleanly in both `engine/neutts/service.py` and `src/main/tts/localNeuTtsManager.ts` by passing `profileId`.

---

## 5. Privacy, Telemetry & Licensing

### Telemetry Opt-Out
Upstream `neutts` enables telemetry by default (`telemetry_enabled: 1`, posting usage counts to `https://gwyaqyqxbqlunjszxhyf.supabase.co/functions/v1/neutts-telemetry`). Eave disables it in three layers:
1. `NEUTTS_TELEMETRY=0` in process env (in both `localNeuTtsManager.ts` and before imports in `service.py`).
2. `DO_NOT_TRACK=1` in process env.
3. `NeuTTSMini(..., telemetry=False)`.

Verified result: `telemetry_enabled: 0`.

### License & Redistribution (`NeuTTS Open License v1.1`)
- Free for research, non-profits, and commercial use **below \$1,000,000/year annual revenue** (paid license required above that threshold).
- Redistribution of weights must retain `LICENSE` and third-party notices (FLEURS CC BY 4.0, FLoRes CC BY-SA 4.0, VCTK CC BY 4.0, Qwen3-TTS encoder/projections Apache 2.0).
- Model repo on Hugging Face is gated: users must accept the license on Hugging Face and authenticate locally (`hf auth login`). **Eave never stores, logs, or embeds any Hugging Face token.**

---

## 6. Supported Languages & Honest Limitations

- **20 built-in voices across 9 languages:** English (`nora` US, `arthur` UK), German (`jonas`, `lena`), Spanish (`javier`, `valeria`), French (`camille`, `louis`, `elise`), Italian (`giulia`, `luca`), Japanese (`haruka`, `ren`), Korean (`minji`, `junho`), Portuguese (`rafael`, `sofia`), and Chinese (`wei`, `lin`, `jun`).
- **No Swahili support:** Swahili is NOT advertised anywhere in Eave's NeuTTS catalogs; selecting `"sw"` triggers an honest fallback notice in `MainTtsService.getStatus()`.
- **Japanese extra download:** Japanese synthesis requires an extra ~107 MB dictionary (noted in the UI language selector).
- **Speed/pitch control:** NeuTTS Mini 1 has no native `speed` or `pitch` parameter. Speed is applied client-side via `AudioBufferSourceNode.playbackRate` (or `HTMLAudioElement.playbackRate` in WAV fallback mode); pitch remains disabled for neural providers.
- **API caps:** 30 s max per call, 2,000 chars max (600 CJK). Eave splits speech cleanly at `chunkMax = 240`.
- **Voice sample limits:** 20 s max WAV (5–8 s recommended). Recorder auto-stops at 18 s.

---

## 7. Architecture Summary

| File | Responsibility |
| --- | --- |
| `engine/neutts/requirements.txt` | CPU-only `neutts>=2.1.0,<3.0.0` dependency pin |
| `engine/neutts/service.py` | Headless NDJSON-over-stdio engine (lazy model, telemetry off, SHA-256 verify, streaming, cancel, `.mtv` cloning & CRUD, `set_threads`) |
| `src/shared/tts.ts` | `"neutts"` provider, 20 voices, 9 languages (no Swahili), stream/profile/clone types |
| `src/shared/ipc.ts` | IPC channel definitions for NeuTTS lifecycle, streaming chunks, and profile CRUD |
| `src/shared/ipcValidation.ts` | Input validators for settings (`neuttsThreads` 1–4, `neuttsLanguage`), synthesis, cloning, rename/delete profile IDs |
| `src/shared/api.ts` & `src/preload/index.ts` | Typed `window.eave.tts.neutts*` bridge |
| `src/main/tts/localNeuTtsManager.ts` | Main-process supervisor, crash recovery, safe path checks, telemetry env enforcement, cleanup & shutdown |
| `src/main/tts/index.ts` | Integrates NeuTTS status, cloned profiles, Swahili notice, and `abortAll()` |
| `src/main/ipc.ts` & `src/main/index.ts` | Control-window-only IPC handlers, WAV file picker, `app:eraseAllData`, thread sync, graceful quit |
| `src/renderer/src/lib/ttsController.ts` | Web Audio `AudioContext` gapless streaming (`GainNode`, `playbackRate`), WAV fallback, cancel & echo-feedback integration |
| `src/renderer/src/components/VoiceSettingsPanel.tsx` | NeuTTS setup card, Advanced CPU thread slider, Voice Cloning & Saved Profiles UI (recorder + WAV import + preview + rename/delete) |
| `.gitignore` & `electron-builder.yml` | Excludes `.venv/` and bytecode from git and packaged `extraResources` |
| `tests/voiceWhisperTts.test.ts` | Unit tests for catalog, no-Swahili guard, validators, manager states & traversal protection, and `TtsController` streaming/cancel/echo-feedback |

---

## 8. Cleanup

Removed temporary evaluation artifacts (`/tmp/eave-neutts-eval-venv`, `/tmp/eave-neutts-eval-models`, `/tmp/eave-neutts-clone-check`) after copying verified weights into `~/.config/eave/models/neutts/`.
