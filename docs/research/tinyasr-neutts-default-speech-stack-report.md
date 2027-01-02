# Eave Default Local Speech Stack: TinyASR + NeuTTS Mini 1

**Date:** January 2027  
**Default STT:** `tinyasr` (`dkaraush/tinyasr`, commit `82df8aaa266baacd80f54f80459028dd24e55b31`, v10, **Apache-2.0**)  
**Default TTS:** `neutts` (`neuphonic/neutts-mini-1`, `neutts==2.1.0`, **NeuTTS Open License v1.1**)

---

## 1. Architecture Overview

Both engines run strictly **on-device on CPU**, with **zero cloud API keys**, **zero GPU/PyTorch requirements**, and **managed headless NDJSON-over-stdio sidecars** supervised by Electron's main process:

- **TinyASR Sidecar (`engine/tinyasr/`):**
  - Pure Rust crate with **zero external dependencies** besides `tinyasr` itself.
  - Compiles to a **1.5 MB stripped native binary** (`engine/tinyasr/bin/eave-tinyasr`).
  - Fetches only the 25 Rust source files (~700 KB) from GitHub during `npm run build:tinyasr`, avoiding the 1.3 GB `models/` folder in the upstream Git repo.
  - Models (`en-ru-uk.tzf`, `silero_vad.onnx`, `tinylid.bin`, `tinypar.tpar`) are downloaded directly from Hugging Face via the official `models.json` manifest using the exact v10 resolution rule (`version <= tinyasr_version()`, highest version per code, case/`_`/`-` insensitive), unpacked atomically from `.gz`, and cached under `<userData>/models/tinyasr/` (**44 MB** for English + all 3 helpers).
  - Supports concurrent streaming sessions (`session_start` / `session_push` / `session_finish` / `session_cancel`), full-context `transcribe_file` with word timestamps, `tinypar` paragraph formatting, and `tinylid` language detection with confidence thresholds (1s ≥ 0.85, 2s ≥ 0.75, 5s+ ≥ 0.60, final ≥ 0.40).
  - `src/renderer/src/lib/pipeline.ts` preserves all existing Live Interview safeguards (mic/system channel separation, PipeWire/PulseAudio loopback, speaker attribution, cross-channel bleed suppression, question/follow-up detection, deduplication, and TTS echo suppression via `ttsController.getFeedbackState()`).
- **NeuTTS Mini 1 Service (`engine/neutts/`):**
  - Lightweight CPU-only Python 3.12 virtualenv (~114 MB, 20 packages, zero PyTorch).
  - **Core TTS pack:** `neutts-backbone-q8_0.gguf` + `neutts-decoder-q8_0.gguf` (**~76 MB**).
  - **Lazy voice encoder:** `neutts-voice-encoder-q8_0.gguf` (**~47 MB**) is downloaded only when voice cloning is requested (if not already present offline).
  - **Telemetry hard-disabled:** `NEUTTS_TELEMETRY=0`, `DO_NOT_TRACK=1`, and `NeuTTSMini(..., telemetry=False)`.
  - **Streaming & Live Interview read-aloud:** `TtsController` streams 24 kHz mono PCM16 chunks via Web Audio `AudioContext` (`GainNode` volume, `playbackRate` speed) with WAV fallback, plus an incremental sentence-level queue (`startStreamingAnswer` / `pushStreamingDelta` / `finishStreamingAnswer`) for opt-in Live Interview read-aloud that stops immediately when the user or interviewer speaks.

---

## 2. Measured Real-Hardware Benchmarks (Simultaneous Stack)

**Hardware:** Intel Core i5-7200U (`2c/4t`, `avx2`/`fma`/`f16c`/`sse4_2`), `7.0 GiB` RAM, Ubuntu Linux, no GPU.  
**Config:** Offline (`HF_HUB_OFFLINE=1`), `n_threads=2` on both engines, `NEUTTS_TELEMETRY=0`, `DO_NOT_TRACK=1`.

| Metric | Measured Value |
| --- | ---: |
| `eave-tinyasr` binary size | **`1.5 MB`** (stripped release) |
| TinyASR spawn time | `2,616.0 ms` |
| TinyASR RSS before model load | **`2.9 MB`** |
| TinyASR cold load (`en-ru-uk.tzf` + VAD + LID + Para) | **`1,363 ms`** |
| TinyASR RSS after load | **`68.2 MB`** |
| NeuTTS Mini 1 spawn time | `1,883.7 ms` |
| NeuTTS RSS before model load | `35.4 MB` |
| NeuTTS RSS after load (warm) | **`245.7 MB`** |
| **Combined idle RSS (both engines loaded)** | **`313.9 MB`** |
| TinyASR `transcribe_file` (10.14s interview audio, `beam=4`) | **`1,190 ms` (`RTF 0.117`, ~8.5× real-time)** |
| TinyLID detection (`["en","fr","de","es"]` on 10.14s clip) | **`299 ms` (`"en"`, `p = 0.8961`)** |
| TinyASR streaming first partial latency (0.32s chunks) | **`2.6 ms`** (19 partials, 1 commit, 1 EOU) |
| TinyASR streaming cancel latency | **`0.17 ms`** |
| Concurrent NeuTTS synth + TinyASR transcribe wall time | **`1,473.1 ms` (`0` errors)** |
| Peak HWM (TinyASR / NeuTTS) | `121.3 MB` / `247.4 MB` |
| **Final combined RSS after concurrent run** | **`352.7 MB`** |

### Transcription Accuracy Note (Real Audio)
- On NeuTTS `nora` audio (`"Hello from Eave. TinyASR and NeuTTS Mini are running together completely offline on CPU."`), TinyASR transcribed: `"Hello from Eve. Tiny ASR and new TTS mini are running together completely offline on CPU."`
- On NeuTTS `arthur` interview audio (`"To handle high write throughput in PostgreSQL, I would add idempotency keys, batch updates inside short transactions, and monitor P99 latency closely."`), TinyASR transcribed: `"To handle high-ride throughput in Postgre SQL, I would add identity keys, batch updates inside short transactions, and monitor P99 latency closely."`
- **Note on CPU contention during benchmark:** NeuTTS's initial cold `neutts_short` call ran concurrently with `tsc`/`eslint` in the background (`ttfa_ms: 13531` under heavy load); on idle CPU (see [neutts-mini-1-evaluation-and-integration-report.md](neutts-mini-1-evaluation-and-integration-report.md)) NeuTTS cold load was `0.486 s`, warm short RTF `0.337`, and streaming TTFA `0.378–0.867 s`.

---

## 3. Defaults & Safe Migration (`speechStackSchemaVersion = 1`)

- **New installs:**
  - STT default: `provider: "tinyasr"`, `model: "tinyasr-v10"`, `language: "auto"`, `tinyasrThreads: 2`, `allowCloudFallback: false`.
  - TTS default: `provider: "neutts"`, `voice: "nora"`, `model: "neuphonic/neutts-mini-1"`, `autoReadLiveInterview: false`, `neuttsThreads: 2`, `neuttsLanguage: "en"`.
- **Existing users:** One-time migration upgrades legacy default `local-whisper` / `webspeech` → `tinyasr` and `system` → `neutts` while **preserving all explicit cloud STT choices, Kokoro/cloud TTS choices, and API keys**. Future overrides persist permanently.
- **No silent cloud fallback:** When `allowCloudFallback` is `false` (default), Eave never silently sends microphone or call audio to cloud STT providers on local errors.

---

## 4. Setup, Downloads, Voice Cloning & Offline Operation

1. **Build TinyASR native sidecar (one-time per platform):**
   ```bash
   npm run build:tinyasr
   ```
   Requires Rust stable (`https://rustup.rs`). Installs the stripped binary to `engine/tinyasr/bin/eave-tinyasr`.
2. **Download TinyASR language pack:** Open **Settings → Speech recognition** (or Onboarding Step 2) and click **Install** beside English (or any supported language). Downloads fetch only the selected pack plus Silero VAD, TinyLID, and TinyPar into `<userData>/models/tinyasr/`.
3. **NeuTTS Mini 1 authentication & download:** Accept the license on `https://huggingface.co/neuphonic/neutts-mini-1` while signed into Hugging Face, run `hf auth login` locally (no token is ever stored in Eave), then click **Install NeuTTS** in **Settings → Speech recognition / Speech playback**. The voice cloning encoder (~47 MB) downloads automatically only when you create your first cloned voice.
4. **Voice cloning:** Record 5–8 s from your microphone or import a `.wav`, enter the exact transcript, choose a language, and click **Create cloned voice**. Profiles are stored locally as `.mtv` files + `profiles.json` under `<userData>/models/neutts/voices/`.
5. **Offline operation:** Once model files are downloaded, both TinyASR and NeuTTS Mini 1 run completely offline with zero network calls.

---

## 5. Language Support & Honest Limitations

- **Swahili (`sw`) is NOT currently supported** by either TinyASR v10 (`models.json`) or NeuTTS Mini 1. Eave does not advertise Swahili for either engine and warns clearly if selected.
- **TinyASR v10:** ~75 languages grouped into shared `.tzf` packs (~30–38 MB each, e.g., `en-ru-uk.tzf` covers English, Russian, and Ukrainian with one download).
- **NeuTTS Mini 1:** 20 built-in voices across 9 languages (`en`, `de`, `es`, `fr`, `it`, `ja`, `ko`, `pt`, `zh`). Japanese requires an additional ~107 MB dictionary. No native `speed` or `pitch` API (speed is applied client-side via `playbackRate`).

---

## 6. Licensing & Attribution

- **TinyASR (`dkaraush/tinyasr`):** **Apache License 2.0** (copy preserved in [engine/tinyasr/LICENSE-TINYASR](../../engine/tinyasr/LICENSE-TINYASR) and packaged in `extraResources`).
- **NeuTTS Mini 1 (`neuphonic/neutts-mini-1`):** **NeuTTS Open License v1.1** — free for research, non-profits, and commercial use below **\$1,000,000/year** annual revenue. Model weight redistribution must retain `LICENSE` and third-party notices (FLEURS CC BY 4.0, FLoRes CC BY-SA 4.0, VCTK CC BY 4.0, Qwen3-TTS encoder/projections Apache 2.0).

---

## 7. Packaging & Troubleshooting

- **Ignored from Git:** `engine/tinyasr/target/`, `engine/tinyasr/bin/`, `engine/tinyasr/.upstream/`, `engine/neutts/.venv/`, and all downloaded model packs (`*.tzf`, `*.onnx`, `*.bin`, `*.tpar`, `*.gguf`, `*.mtv`).
- **Packaged builds (`electron-builder.yml`):** Bundles `engine/tinyasr/bin` and `engine/tinyasr/LICENSE-TINYASR` alongside `engine/neutts` (excluding `.venv` and bytecode).
- **If TinyASR reports "sidecar not built":** Run `npm run build:tinyasr` (requires Rust stable).
- **If NeuTTS fails to download:** Confirm you accepted the gated model terms on Hugging Face and ran `hf auth login` in your terminal.
- **If CPU feels tight during Live Interview:** Keep both TinyASR and NeuTTS at `2` CPU threads (default) under **Advanced speech settings**.
