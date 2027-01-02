import { useSyncExternalStore } from "react";
import {
  DEFAULT_TTS_SETTINGS,
  getDefaultModelForProvider,
  getVoicesForProvider,
  isCloudTtsProvider,
  prepareTextForSpeech,
  resolveVoiceWithFallback,
  splitSpeechChunks,
  wrapPcm16MonoAsWav,
  type CloudTtsProviderId,
  type NeuTtsStreamChunk,
  type NeuTtsVoiceProfile,
  type TtsPlaybackSnapshot,
  type TtsProviderId,
  type TtsSettings,
} from "../../../shared/tts";
import type { RendererSettings } from "../../../shared/types";

export interface TtsBackendBridge {
  speakChunk: (req: {
    requestId: string;
    text: string;
    rate: number;
    pitch?: number;
    volume?: number;
    voice?: string;
  }) => Promise<{
    ok: boolean;
    cancelled?: boolean;
    usedFallback?: boolean;
    fallbackVoiceId?: string;
    error?: string;
  }>;
  stopSystem: () => void;
  synthesizeCloud: (req: {
    requestId: string;
    provider?: CloudTtsProviderId;
    text: string;
    model: string;
    voice: string;
    rate: number;
    userConfirmedExternalSend?: boolean;
  }) => Promise<{
    ok: boolean;
    audio?: Uint8Array;
    mimeType?: string;
    cancelled?: boolean;
    usedFallback?: boolean;
    fallbackVoiceId?: string;
    error?: string;
    errorCode?: string;
  }>;
  cancelCloud: (requestId?: string) => void;
  synthesizeKokoro?: (req: {
    requestId: string;
    text: string;
    voice: string;
    rate: number;
  }) => Promise<{
    ok: boolean;
    audio?: Uint8Array;
    mimeType?: string;
    cancelled?: boolean;
    usedFallback?: boolean;
    fallbackVoiceId?: string;
    error?: string;
    errorCode?: string;
  }>;
  cancelKokoro?: (requestId?: string) => void;
  synthesizeNeuTts?: (req: {
    requestId: string;
    text: string;
    voice: string;
    language?: string;
    rate: number;
  }) => Promise<{
    ok: boolean;
    started?: boolean;
    cancelled?: boolean;
    error?: string;
    code?: string;
  }>;
  cancelNeuTts?: (requestId?: string) => void;
  onNeuTtsAudioChunk?: (cb: (chunk: NeuTtsStreamChunk) => void) => () => void;
  getStatus: () => Promise<{
    systemBackendAvailable: boolean;
    neuttsProfiles?: NeuTtsVoiceProfile[];
  }>;
}

function decodeBase64ToBytes(b64: string): Uint8Array {
  if (typeof atob === "function") {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }
  return new Uint8Array(Buffer.from(b64, "base64"));
}

function pcm16BytesToFloat32(pcmBytes: Uint8Array): Float32Array<ArrayBuffer> {
  const count = Math.floor(pcmBytes.byteLength / 2);
  const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, count * 2);
  const out = new Float32Array(new ArrayBuffer(count * 4));
  for (let i = 0; i < count; i++) {
    out[i] = view.getInt16(i * 2, true) / 32768;
  }
  return out;
}

export interface TtsControllerDeps {
  bridge?: TtsBackendBridge | null;
  createAudio?: (url: string) => HTMLAudioElement;
}

const INITIAL_SNAPSHOT: TtsPlaybackSnapshot = {
  activeId: null,
  status: "idle",
  chunkIndex: 0,
  totalChunks: 0,
  error: null,
  fallbackNotice: null,
  isPreview: false,
};

interface SynthesizedChunkResult {
  ok: boolean;
  audio?: Uint8Array;
  mimeType?: string;
  cancelled?: boolean;
  usedFallback?: boolean;
  fallbackVoiceId?: string;
  error?: string;
  errorCode?: string;
}

/**
 * Single authoritative renderer Text-to-Speech controller.
 * Guarantees at most one answer speaks at a time, supports local Kokoro Neural,
 * OpenAI/Gemini/Groq Cloud Neural, and local OS speech, prefetches upcoming chunks
 * for gapless playback, respects session boundaries, and supports Play/Pause/Resume/Stop/Replay.
 */
export class TtsController {
  private snapshot: TtsPlaybackSnapshot = { ...INITIAL_SNAPSHOT };
  private listeners = new Set<() => void>();
  private playSeq = 0;

  private activeRawText = "";
  private lastSpokenText = "";
  private lastEndedAt = 0;
  private activeSettings: RendererSettings | null = null;
  private activeProvider: TtsProviderId = "system";
  private activeSessionKey: string | null = null;
  private chunks: string[] = [];
  private activeCloudRequestIds = new Set<string>();
  private activeKokoroRequestIds = new Set<string>();
  private activeNeuTtsRequestIds = new Set<string>();
  private activeAudio: HTMLAudioElement | null = null;
  private activeBlobUrl: string | null = null;
  private activeChunkWaitResolve: ((ok: boolean) => void) | null = null;
  private streamCtx: AudioContext | null = null;
  private streamGain: GainNode | null = null;
  private streamSources = new Set<AudioBufferSourceNode>();
  private streamUnsub: (() => void) | null = null;
  private streamNextStartTime = 0;
  private paused = false;

  // Incremental sentence-level streaming answer queue (Live Interview low-latency read-aloud).
  private liveStreamId: string | null = null;
  private liveStreamSeq = 0;
  private liveStreamBuffer = "";
  private liveStreamQueue: string[] = [];
  private liveStreamEnded = false;
  private liveStreamPumping = false;
  private liveStreamSettings: RendererSettings | null = null;
  private liveStreamSessionKey: string | null = null;

  private readonly customBridge?: TtsBackendBridge | null;
  private readonly createAudioFn?: (url: string) => HTMLAudioElement;

  constructor(deps?: TtsControllerDeps) {
    this.customBridge = deps?.bridge;
    this.createAudioFn = deps?.createAudio;
  }

  private getBridge(): TtsBackendBridge | null {
    if (this.customBridge !== undefined) return this.customBridge;
    if (typeof window !== "undefined" && window.eave?.tts) {
      return window.eave.tts;
    }
    return null;
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getSnapshot = (): TtsPlaybackSnapshot => {
    return this.snapshot;
  };

  getFeedbackState(): { active: boolean; lastSpokenText: string; lastEndedAt: number } {
    const active =
      this.snapshot.status === "playing" || this.snapshot.status === "loading";
    return {
      active,
      lastSpokenText: this.activeRawText || this.lastSpokenText,
      lastEndedAt: this.lastEndedAt,
    };
  }

  private setSnapshot(next: Partial<TtsPlaybackSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...next };
    for (const listener of this.listeners) {
      listener();
    }
  }

  private cleanupAudioElement(): void {
    if (this.activeAudio) {
      try {
        this.activeAudio.onended = null;
        this.activeAudio.onerror = null;
        this.activeAudio.pause();
        this.activeAudio.src = "";
      } catch {
        // Ignore cleanup errors.
      }
      this.activeAudio = null;
    }
    if (this.activeBlobUrl && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
      try {
        URL.revokeObjectURL(this.activeBlobUrl);
      } catch {
        // Ignore URL cleanup errors.
      }
      this.activeBlobUrl = null;
    }
    if (this.activeChunkWaitResolve) {
      const resolve = this.activeChunkWaitResolve;
      this.activeChunkWaitResolve = null;
      resolve(false);
    }
    if (this.streamUnsub) {
      try {
        this.streamUnsub();
      } catch {
        // Ignore unsubscribe error.
      }
      this.streamUnsub = null;
    }
    for (const src of this.streamSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // Ignore stop errors on already-ended nodes.
      }
    }
    this.streamSources.clear();
    this.streamNextStartTime = 0;
  }

  private ensureStreamAudioContext(volume: number): { ctx: AudioContext; gain: GainNode } | null {
    if (typeof window === "undefined") return null;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;
    try {
      if (!this.streamCtx || this.streamCtx.state === "closed") {
        this.streamCtx = new AudioCtx();
        this.streamGain = this.streamCtx.createGain();
        this.streamGain.connect(this.streamCtx.destination);
      }
      if (this.streamCtx.state === "suspended") {
        void this.streamCtx.resume().catch(() => undefined);
      }
      if (this.streamGain) {
        this.streamGain.gain.value = Math.max(0.1, Math.min(1.0, volume));
      }
      return this.streamGain ? { ctx: this.streamCtx, gain: this.streamGain } : null;
    } catch {
      return null;
    }
  }

  private cancelHardwarePlayback(): void {
    const bridge = this.getBridge();
    bridge?.stopSystem();
    for (const reqId of this.activeCloudRequestIds) {
      bridge?.cancelCloud(reqId);
    }
    this.activeCloudRequestIds.clear();
    for (const reqId of this.activeKokoroRequestIds) {
      bridge?.cancelKokoro?.(reqId);
    }
    this.activeKokoroRequestIds.clear();
    for (const reqId of this.activeNeuTtsRequestIds) {
      bridge?.cancelNeuTts?.(reqId);
    }
    this.activeNeuTtsRequestIds.clear();

    if (typeof window !== "undefined" && "speechSynthesis" in window && window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore browser speechSynthesis errors.
      }
    }
    this.cleanupAudioElement();
  }

  stop(): void {
    this.playSeq += 1;
    this.paused = false;
    this.chunks = [];
    this.liveStreamId = null;
    this.liveStreamSeq += 1;
    this.liveStreamBuffer = "";
    this.liveStreamQueue = [];
    this.liveStreamEnded = true;
    this.liveStreamPumping = false;
    if (this.activeRawText) {
      this.lastSpokenText = this.activeRawText;
      this.lastEndedAt = Date.now();
    }
    this.activeRawText = "";
    this.activeSessionKey = null;
    this.cancelHardwarePlayback();
    this.setSnapshot({
      activeId: null,
      status: "idle",
      chunkIndex: 0,
      totalChunks: 0,
      error: null,
      errorAction: undefined,
      fallbackNotice: null,
      isPreview: false,
    });
  }

  /** Stops playback only if the specified answer ID is currently active. */
  stopIfActive(id: string): void {
    if (this.snapshot.activeId === id) {
      this.stop();
    }
  }

  /** Stops playback only if currently bound to the specified session/workspace scope key. */
  stopForSession(sessionKey: string): void {
    if (this.activeSessionKey && this.activeSessionKey === sessionKey) {
      this.stop();
    }
  }

  /**
   * Begins an incremental sentence-level streaming read-aloud session (used in Live Interview).
   * Audio synthesis starts as soon as the first complete sentence arrives from the LLM instead
   * of waiting for the entire answer to finish generating.
   */
  startStreamingAnswer(
    id: string,
    settings: RendererSettings | null,
    opts?: { sessionKey?: string },
  ): void {
    this.stop();
    const ttsCfg: TtsSettings = { ...DEFAULT_TTS_SETTINGS, ...(settings?.tts ?? {}) };
    if (!ttsCfg.enabled) return;

    this.liveStreamSeq += 1;
    this.liveStreamId = id;
    this.liveStreamBuffer = "";
    this.liveStreamQueue = [];
    this.liveStreamEnded = false;
    this.liveStreamPumping = false;
    this.liveStreamSettings = settings;
    this.liveStreamSessionKey = opts?.sessionKey ?? null;
    this.activeProvider = ttsCfg.provider;
    this.activeSettings = settings;
    this.activeSessionKey = opts?.sessionKey ?? null;
    this.activeRawText = "";
    this.setSnapshot({
      activeId: id,
      status: "loading",
      chunkIndex: 0,
      totalChunks: 0,
      error: null,
      errorAction: undefined,
      fallbackNotice: null,
      isPreview: false,
    });
  }

  /** Appends an LLM text delta to the active streaming answer and flushes completed sentences. */
  pushStreamingDelta(id: string, delta: string): void {
    if (!delta || this.liveStreamId !== id || this.liveStreamEnded) return;
    this.liveStreamBuffer += delta;
    this.activeRawText += delta;

    // Extract complete sentences (min ~24 chars before flushing to avoid choppy fragments).
    while (this.liveStreamBuffer.length >= 24) {
      const match = this.liveStreamBuffer.match(/^([\s\S]{20,}?[.!?]+(?:\s+|\n+))/);
      if (!match) break;
      const rawSentence = match[1];
      this.liveStreamBuffer = this.liveStreamBuffer.slice(rawSentence.length);
      const clean = prepareTextForSpeech(rawSentence);
      if (clean) {
        this.liveStreamQueue.push(clean);
      }
    }
    this.pumpLiveStreamQueue(this.liveStreamSeq);
  }

  /** Flushes any trailing incomplete sentence once LLM generation finishes. */
  finishStreamingAnswer(id: string): void {
    if (this.liveStreamId !== id) return;
    this.liveStreamEnded = true;
    const tail = prepareTextForSpeech(this.liveStreamBuffer);
    this.liveStreamBuffer = "";
    if (tail) {
      this.liveStreamQueue.push(tail);
    }
    this.pumpLiveStreamQueue(this.liveStreamSeq);
  }

  private pumpLiveStreamQueue(streamSeq: number): void {
    if (this.liveStreamPumping || this.liveStreamSeq !== streamSeq || !this.liveStreamId) return;
    const nextSentence = this.liveStreamQueue.shift();
    if (!nextSentence) {
      if (this.liveStreamEnded && this.liveStreamSeq === streamSeq) {
        this.liveStreamId = null;
        this.activeSessionKey = null;
        this.setSnapshot({
          activeId: null,
          status: "idle",
          chunkIndex: 0,
          totalChunks: 0,
          error: null,
          errorAction: undefined,
          fallbackNotice: null,
          isPreview: false,
        });
      }
      return;
    }

    this.liveStreamPumping = true;
    const activeId = this.liveStreamId;
    const settings = this.liveStreamSettings;
    const sessionKey = this.liveStreamSessionKey ?? undefined;
    const myPlaySeq = ++this.playSeq;
    const ttsCfg: TtsSettings = { ...DEFAULT_TTS_SETTINGS, ...(settings?.tts ?? {}) };
    this.chunks = [nextSentence];
    this.activeProvider = ttsCfg.provider;
    this.activeSettings = settings;
    this.activeSessionKey = sessionKey ?? null;

    void this.runFromChunk(myPlaySeq, activeId, 0)
      .catch(() => undefined)
      .finally(() => {
        if (this.liveStreamSeq !== streamSeq) return;
        this.liveStreamPumping = false;
        if (this.liveStreamQueue.length > 0 || this.liveStreamEnded) {
          this.pumpLiveStreamQueue(streamSeq);
        }
      });
  }

  async play(
    id: string,
    rawMarkdown: string,
    settings: RendererSettings | null,
    opts?: {
      userConfirmedExternalSend?: boolean;
      sessionKey?: string;
      isPreview?: boolean;
    },
  ): Promise<void> {
    const ttsCfg: TtsSettings = { ...DEFAULT_TTS_SETTINGS, ...(settings?.tts ?? {}) };
    const clean = prepareTextForSpeech(rawMarkdown);
    if (clean) {
      this.lastSpokenText = clean;
    }
    if (!clean) {
      this.setSnapshot({
        activeId: id,
        status: "error",
        chunkIndex: 0,
        totalChunks: 0,
        error: "Nothing readable to speak in this response.",
        errorAction: undefined,
        fallbackNotice: null,
        isPreview: Boolean(opts?.isPreview),
      });
      return;
    }

    const provider: TtsProviderId = ttsCfg.provider;
    const chunkMax =
      provider === "neutts"
        ? 240
        : provider === "kokoro"
          ? 180
          : isCloudTtsProvider(provider)
            ? 1000
            : 260;
    const chunks = splitSpeechChunks(clean, chunkMax);
    if (chunks.length === 0) {
      this.setSnapshot({
        activeId: id,
        status: "error",
        error: "Nothing readable to speak in this response.",
      });
      return;
    }

    this.playSeq += 1;
    const mySeq = this.playSeq;
    this.paused = false;
    this.cancelHardwarePlayback();

    this.activeRawText = rawMarkdown;
    this.activeSettings = settings;
    this.activeProvider = provider;
    this.activeSessionKey = opts?.sessionKey ?? null;
    this.chunks = chunks;

    // Pre-check voice fallback for providers with static catalogs (cloned NeuTTS voices resolved in engine).
    let initialFallbackNotice: string | null = null;
    if (provider !== "system" && provider !== "neutts") {
      const resolution = resolveVoiceWithFallback(
        provider,
        ttsCfg.voice || "",
        getVoicesForProvider(provider),
      );
      if (resolution.usedFallback && resolution.fallbackReason) {
        initialFallbackNotice = resolution.fallbackReason;
      }
    }

    const asyncBufferProvider =
      provider === "neutts" || provider === "kokoro" || isCloudTtsProvider(provider);

    this.setSnapshot({
      activeId: id,
      status: asyncBufferProvider ? "loading" : "playing",
      chunkIndex: 0,
      totalChunks: chunks.length,
      error: null,
      errorAction: undefined,
      fallbackNotice: initialFallbackNotice,
      isPreview: Boolean(opts?.isPreview),
    });

    await this.runFromChunk(mySeq, id, 0, opts?.userConfirmedExternalSend);
  }

  /**
   * Plays a brief preview sample using an arbitrary provider & voice without overwriting saved settings.
   * Calling again for the same preview stops it cleanly (toggle behavior).
   */
  async previewVoice(
    provider: TtsProviderId,
    voiceId: string,
    settings: RendererSettings | null,
    sampleText?: string,
  ): Promise<void> {
    const previewId = `preview:${provider}:${voiceId || "default"}`;
    if (
      this.snapshot.activeId === previewId &&
      (this.snapshot.status === "playing" ||
        this.snapshot.status === "loading" ||
        this.snapshot.status === "paused")
    ) {
      this.stop();
      return;
    }

    const baseTts: TtsSettings = { ...DEFAULT_TTS_SETTINGS, ...(settings?.tts ?? {}) };
    const overriddenSettings: RendererSettings | null = settings
      ? {
          ...settings,
          tts: {
            ...baseTts,
            enabled: true,
            provider,
            voice: voiceId,
            model:
              baseTts.provider === provider && baseTts.model
                ? baseTts.model
                : getDefaultModelForProvider(provider),
          },
        }
      : ({
          tts: {
            ...baseTts,
            enabled: true,
            provider,
            voice: voiceId,
            model: getDefaultModelForProvider(provider),
          },
        } as RendererSettings);

    const phrase =
      sampleText ||
      "Hello! Eave is ready to read your conversation answers and interview feedback aloud naturally.";
    await this.play(previewId, phrase, overriddenSettings, { isPreview: true });
  }

  async pause(): Promise<void> {
    if (
      !this.snapshot.activeId ||
      (this.snapshot.status !== "playing" && this.snapshot.status !== "loading")
    ) {
      return;
    }
    this.paused = true;
    this.playSeq += 1;

    const audioBufferProvider =
      this.activeProvider === "kokoro" || isCloudTtsProvider(this.activeProvider);

    if (audioBufferProvider && this.activeAudio && !this.activeAudio.paused) {
      try {
        this.activeAudio.pause();
      } catch {
        // Ignore audio pause errors.
      }
      // Cancel any background prefetch requests while paused.
      const bridge = this.getBridge();
      for (const reqId of this.activeCloudRequestIds) bridge?.cancelCloud(reqId);
      this.activeCloudRequestIds.clear();
      for (const reqId of this.activeKokoroRequestIds) bridge?.cancelKokoro?.(reqId);
      this.activeKokoroRequestIds.clear();
      this.setSnapshot({ status: "paused" });
      return;
    }

    // For system speech or while initial buffer loads, cancel active hardware work cleanly at chunkIndex.
    this.cancelHardwarePlayback();
    this.setSnapshot({ status: "paused" });
  }

  async resume(): Promise<void> {
    const activeId = this.snapshot.activeId;
    if (!activeId || this.snapshot.status !== "paused") {
      return;
    }
    this.paused = false;
    const mySeq = ++this.playSeq;

    const audioBufferProvider =
      this.activeProvider === "kokoro" || isCloudTtsProvider(this.activeProvider);

    if (audioBufferProvider && this.activeAudio) {
      this.setSnapshot({ status: "playing", error: null });
      const audio = this.activeAudio;
      const resumedOk = await new Promise<boolean>((resolve) => {
        this.activeChunkWaitResolve = resolve;
        audio.onended = () => {
          this.activeChunkWaitResolve = null;
          resolve(true);
        };
        audio.onerror = () => {
          this.activeChunkWaitResolve = null;
          resolve(false);
        };
        void audio.play().catch(() => {
          this.activeChunkWaitResolve = null;
          resolve(false);
        });
      });
      if (this.playSeq !== mySeq) return;
      if (!resumedOk) {
        this.setSnapshot({
          status: "error",
          error: "Could not resume audio playback.",
          errorAction: "open-tts-settings",
        });
        return;
      }
      this.cleanupAudioElement();
      const nextIndex = this.snapshot.chunkIndex + 1;
      await this.runFromChunk(mySeq, activeId, nextIndex);
      return;
    }

    this.setSnapshot({ status: "playing", error: null });
    await this.runFromChunk(mySeq, activeId, this.snapshot.chunkIndex);
  }

  async replay(
    id?: string,
    rawMarkdown?: string,
    settings?: RendererSettings | null,
  ): Promise<void> {
    const targetId = id ?? this.snapshot.activeId;
    const targetText = rawMarkdown ?? this.activeRawText;
    const targetSettings = settings !== undefined ? settings : this.activeSettings;
    if (!targetId || !targetText) return;
    await this.play(targetId, targetText, targetSettings, {
      sessionKey: this.activeSessionKey ?? undefined,
      isPreview: this.snapshot.isPreview,
    });
  }

  private async synthesizeBufferedChunk(
    mySeq: number,
    provider: TtsProviderId,
    chunkText: string,
    ttsCfg: TtsSettings,
    userConfirmedExternalSend?: boolean,
  ): Promise<SynthesizedChunkResult> {
    const bridge = this.getBridge();
    if (!bridge) {
      return {
        ok: false,
        error: "Speech synthesis bridge is unavailable.",
        errorCode: "unknown",
      };
    }
    if (this.playSeq !== mySeq || this.paused) {
      return { ok: false, cancelled: true };
    }

    if (provider === "kokoro") {
      if (!bridge.synthesizeKokoro) {
        return {
          ok: false,
          error: "Kokoro local neural voice bridge is unavailable.",
          errorCode: "unknown",
        };
      }
      const requestId = `tts-kokoro-${crypto.randomUUID()}`;
      this.activeKokoroRequestIds.add(requestId);
      try {
        const res = await bridge.synthesizeKokoro({
          requestId,
          text: chunkText,
          voice: ttsCfg.voice || "af_heart",
          rate: ttsCfg.rate || 1.0,
        });
        return res;
      } finally {
        this.activeKokoroRequestIds.delete(requestId);
      }
    }

    const cloudProvider: CloudTtsProviderId =
      provider === "gemini" || provider === "groq" ? provider : "openai";
    const requestId = `tts-cloud-${crypto.randomUUID()}`;
    this.activeCloudRequestIds.add(requestId);
    try {
      const res = await bridge.synthesizeCloud({
        requestId,
        provider: cloudProvider,
        text: chunkText,
        model: ttsCfg.model || getDefaultModelForProvider(cloudProvider),
        voice: ttsCfg.voice || "",
        rate: ttsCfg.rate || 1.0,
        ...(userConfirmedExternalSend !== undefined ? { userConfirmedExternalSend } : {}),
      });
      return res;
    } finally {
      this.activeCloudRequestIds.delete(requestId);
    }
  }

  private async runFromChunk(
    mySeq: number,
    id: string,
    startIdx: number,
    userConfirmedExternalSend?: boolean,
  ): Promise<void> {
    const bridge = this.getBridge();
    const ttsCfg: TtsSettings = { ...DEFAULT_TTS_SETTINGS, ...(this.activeSettings?.tts ?? {}) };
    const volume = Math.max(
      0.1,
      Math.min(1.0, typeof ttsCfg.volume === "number" && Number.isFinite(ttsCfg.volume) ? ttsCfg.volume : 1.0),
    );
    const pitch = Math.max(
      0.75,
      Math.min(1.25, typeof ttsCfg.pitch === "number" && Number.isFinite(ttsCfg.pitch) ? ttsCfg.pitch : 1.0),
    );

    const isStreamingNeuTts = this.activeProvider === "neutts";
    const isBufferedNeural =
      this.activeProvider === "kokoro" || isCloudTtsProvider(this.activeProvider);

    let prefetchedPromise: Promise<SynthesizedChunkResult> | null = null;
    let prefetchedIndex = -1;

    for (let idx = startIdx; idx < this.chunks.length; idx++) {
      if (this.playSeq !== mySeq || this.paused) return;
      const chunkText = this.chunks[idx];
      this.setSnapshot({
        activeId: id,
        status: isBufferedNeural || isStreamingNeuTts ? "loading" : "playing",
        chunkIndex: idx,
        totalChunks: this.chunks.length,
        error: null,
        errorAction: undefined,
      });

      if (isStreamingNeuTts) {
        const streamOk = await this.playNeuTtsChunkStream(
          mySeq,
          chunkText,
          ttsCfg,
          volume,
        );
        if (this.playSeq !== mySeq || this.paused) return;
        if (!streamOk) {
          return;
        }
      } else if (isBufferedNeural) {
        const synth =
          prefetchedPromise && prefetchedIndex === idx
            ? await prefetchedPromise
            : await this.synthesizeBufferedChunk(
                mySeq,
                this.activeProvider,
                chunkText,
                ttsCfg,
                userConfirmedExternalSend,
              );
        prefetchedPromise = null;
        prefetchedIndex = -1;

        if (this.playSeq !== mySeq || this.paused || synth.cancelled) return;

        if (synth.usedFallback && !this.snapshot.fallbackNotice) {
          this.setSnapshot({
            fallbackNotice: `Requested voice unavailable; speaking with ${synth.fallbackVoiceId || "default voice"}.`,
          });
        }

        if (!synth.ok || !synth.audio) {
          prefetchedPromise = null;
          prefetchedIndex = -1;
          this.cancelHardwarePlayback();
          this.setSnapshot({
            status: "error",
            error: synth.error || "Speech synthesis failed.",
            errorAction:
              synth.errorCode === "missing-key" || synth.errorCode === "auth"
                ? this.activeProvider === "kokoro"
                  ? "open-tts-settings"
                  : "open-ai-settings"
                : "open-tts-settings",
          });
          return;
        }

        // Start synthesizing next chunk while this chunk plays so multi-chunk responses flow smoothly.
        if (idx + 1 < this.chunks.length) {
          prefetchedIndex = idx + 1;
          prefetchedPromise = this.synthesizeBufferedChunk(
            mySeq,
            this.activeProvider,
            this.chunks[idx + 1],
            ttsCfg,
            userConfirmedExternalSend,
          ).catch((err) => ({
            ok: false,
            error: err instanceof Error ? err.message : "Speech synthesis failed.",
          }));
        }

        const playedOk = await this.playAudioBytes(
          mySeq,
          synth.audio,
          synth.mimeType || "audio/mpeg",
          volume,
          ttsCfg.rate || 1.0,
        );
        if (this.playSeq !== mySeq || this.paused) return;
        if (!playedOk) {
          prefetchedPromise = null;
          prefetchedIndex = -1;
          this.cancelHardwarePlayback();
          this.setSnapshot({
            status: "error",
            error: "Audio device could not play the synthesized speech.",
            errorAction: "open-tts-settings",
          });
          return;
        }
      } else {
        if (bridge) {
          const res = await bridge.speakChunk({
            requestId: `tts-sys-${crypto.randomUUID()}`,
            text: chunkText,
            rate: ttsCfg.rate || 1.0,
            pitch,
            volume,
            voice: ttsCfg.voice || undefined,
          });
          if (this.playSeq !== mySeq || this.paused || res.cancelled) return;
          if (res.usedFallback && !this.snapshot.fallbackNotice) {
            this.setSnapshot({
              fallbackNotice: `Selected system voice unavailable; using ${res.fallbackVoiceId || "default system voice"}.`,
            });
          }
          if (!res.ok) {
            const webSpoke = await this.tryWebSpeechFallback(
              mySeq,
              chunkText,
              ttsCfg.rate || 1.0,
              pitch,
              volume,
            );
            if (this.playSeq !== mySeq || this.paused) return;
            if (!webSpoke) {
              this.setSnapshot({
                status: "error",
                error:
                  res.error ||
                  "Speech playback is unavailable on this device. Check Speech playback settings.",
                errorAction: "open-tts-settings",
              });
              return;
            }
          }
        } else {
          const webSpoke = await this.tryWebSpeechFallback(
            mySeq,
            chunkText,
            ttsCfg.rate || 1.0,
            pitch,
            volume,
          );
          if (this.playSeq !== mySeq || this.paused) return;
          if (!webSpoke) {
            this.setSnapshot({
              status: "error",
              error: "Speech synthesis is unavailable in this environment.",
              errorAction: "open-tts-settings",
            });
            return;
          }
        }
      }
    }

    if (this.playSeq === mySeq && !this.paused) {
      this.cleanupAudioElement();
      this.activeSessionKey = null;
      this.setSnapshot({
        activeId: null,
        status: "idle",
        chunkIndex: 0,
        totalChunks: 0,
        error: null,
        errorAction: undefined,
        fallbackNotice: null,
        isPreview: false,
      });
    }
  }

  private async playNeuTtsChunkStream(
    mySeq: number,
    chunkText: string,
    ttsCfg: TtsSettings,
    volume: number,
  ): Promise<boolean> {
    const bridge = this.getBridge();
    if (!bridge?.synthesizeNeuTts || !bridge.onNeuTtsAudioChunk) {
      this.setSnapshot({
        status: "error",
        error: "NeuTTS streaming bridge is unavailable.",
        errorAction: "open-tts-settings",
      });
      return false;
    }

    const requestId = `tts-neutts-${crypto.randomUUID()}`;
    const rate = Math.max(0.5, Math.min(2.0, ttsCfg.rate || 1.0));
    const webAudio = this.ensureStreamAudioContext(volume);
    const fallbackPcmParts: Uint8Array[] = [];
    let fallbackSampleRate = 24_000;
    let gotFirstChunk = false;
    let streamDone = false;
    let streamError: string | null = null;
    let streamCancelled = false;
    let pendingSources = 0;

    this.activeNeuTtsRequestIds.add(requestId);
    this.streamNextStartTime = 0;

    const finished = await new Promise<boolean>((resolve) => {
      let settled = false;
      const settle = (ok: boolean): void => {
        if (settled) return;
        settled = true;
        if (this.streamUnsub) {
          this.streamUnsub();
          this.streamUnsub = null;
        }
        this.activeNeuTtsRequestIds.delete(requestId);
        resolve(ok);
      };

      this.activeChunkWaitResolve = (ok) => settle(ok);

      const maybeFinishAfterAudio = (): void => {
        if (streamDone && pendingSources <= 0) {
          settle(!streamError && !streamCancelled);
        }
      };

      this.streamUnsub = bridge.onNeuTtsAudioChunk!((ev: NeuTtsStreamChunk) => {
        if (ev.requestId !== requestId) return;
        if (this.playSeq !== mySeq || this.paused) {
          streamCancelled = true;
          bridge.cancelNeuTts?.(requestId);
          settle(false);
          return;
        }

        if (ev.event === "audio_chunk" && ev.pcm16B64) {
          const pcmBytes = decodeBase64ToBytes(ev.pcm16B64);
          const sr = ev.sampleRate || 24_000;
          fallbackSampleRate = sr;

          if (!gotFirstChunk) {
            gotFirstChunk = true;
            this.setSnapshot({ status: "playing" });
          }

          if (webAudio) {
            try {
              const floatSamples = pcm16BytesToFloat32(pcmBytes);
              const buffer = webAudio.ctx.createBuffer(1, floatSamples.length, sr);
              buffer.copyToChannel(floatSamples, 0);
              const src = webAudio.ctx.createBufferSource();
              src.buffer = buffer;
              src.playbackRate.value = rate;
              src.connect(webAudio.gain);

              const now = webAudio.ctx.currentTime;
              const startAt = Math.max(now + 0.015, this.streamNextStartTime || now + 0.015);
              const duration = buffer.duration / rate;
              this.streamNextStartTime = startAt + duration;

              pendingSources += 1;
              this.streamSources.add(src);
              src.onended = () => {
                this.streamSources.delete(src);
                pendingSources = Math.max(0, pendingSources - 1);
                maybeFinishAfterAudio();
              };
              src.start(startAt);
            } catch {
              fallbackPcmParts.push(pcmBytes);
            }
          } else {
            fallbackPcmParts.push(pcmBytes);
          }
          return;
        }

        if (ev.event === "audio_done") {
          streamDone = true;
          streamCancelled = Boolean(ev.cancelled);
          if (ev.usedFallback && !this.snapshot.fallbackNotice) {
            this.setSnapshot({
              fallbackNotice: `Requested voice unavailable; speaking with ${ev.fallbackVoiceId || "nora"}.`,
            });
          }
          if (!ev.ok && !ev.cancelled) {
            streamError = ev.error || "NeuTTS synthesis failed.";
            settle(false);
            return;
          }
          if (streamCancelled) {
            settle(false);
            return;
          }
          if (!webAudio || fallbackPcmParts.length > 0) {
            settle(true);
            return;
          }
          maybeFinishAfterAudio();
        }
      });

      void bridge
        .synthesizeNeuTts!({
          requestId,
          text: chunkText,
          voice: ttsCfg.voice || "nora",
          language: ttsCfg.neuttsLanguage || "en",
          rate,
        })
        .then((res) => {
          if (this.playSeq !== mySeq || this.paused) {
            settle(false);
            return;
          }
          if (!res.ok) {
            streamError = res.cancelled ? null : res.error || "NeuTTS synthesis failed.";
            streamCancelled = Boolean(res.cancelled);
            settle(false);
          }
        })
        .catch((err) => {
          streamError = err instanceof Error ? err.message : "NeuTTS synthesis failed.";
          settle(false);
        });
    });

    if (this.playSeq !== mySeq || this.paused || streamCancelled) {
      return false;
    }

    if (streamError) {
      this.cancelHardwarePlayback();
      this.setSnapshot({
        status: "error",
        error: streamError,
        errorAction: "open-tts-settings",
      });
      return false;
    }

    if (fallbackPcmParts.length > 0) {
      const totalBytes = fallbackPcmParts.reduce((acc, p) => acc + p.byteLength, 0);
      const merged = new Uint8Array(totalBytes);
      let offset = 0;
      for (const p of fallbackPcmParts) {
        merged.set(p, offset);
        offset += p.byteLength;
      }
      const wav = wrapPcm16MonoAsWav(merged, fallbackSampleRate);
      return this.playAudioBytes(mySeq, wav, "audio/wav", volume, rate);
    }

    return finished;
  }

  private async playAudioBytes(
    mySeq: number,
    bytes: Uint8Array,
    mimeType: string,
    volume: number,
    playbackRate = 1.0,
  ): Promise<boolean> {
    this.cleanupAudioElement();
    if (typeof Blob === "undefined" || typeof URL === "undefined") {
      return false;
    }
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const blob = new Blob([copy], { type: mimeType });
    const url = URL.createObjectURL(blob);
    this.activeBlobUrl = url;

    const audio = this.createAudioFn ? this.createAudioFn(url) : new Audio(url);
    audio.volume = Math.max(0.1, Math.min(1.0, volume));
    if (typeof audio.playbackRate === "number") {
      audio.playbackRate = Math.max(0.5, Math.min(2.0, playbackRate));
    }
    this.activeAudio = audio;
    this.setSnapshot({ status: "playing" });

    const ok = await new Promise<boolean>((resolve) => {
      this.activeChunkWaitResolve = resolve;
      audio.onended = () => {
        this.activeChunkWaitResolve = null;
        resolve(true);
      };
      audio.onerror = () => {
        this.activeChunkWaitResolve = null;
        resolve(false);
      };
      void audio.play().catch(() => {
        this.activeChunkWaitResolve = null;
        resolve(false);
      });
    });

    if (this.playSeq === mySeq && !this.paused) {
      this.cleanupAudioElement();
    }
    return ok;
  }

  private async tryWebSpeechFallback(
    mySeq: number,
    text: string,
    rate: number,
    pitch: number,
    volume: number,
  ): Promise<boolean> {
    if (
      typeof window === "undefined" ||
      !("speechSynthesis" in window) ||
      typeof SpeechSynthesisUtterance === "undefined"
    ) {
      return false;
    }
    const synth = window.speechSynthesis;
    const voices = synth.getVoices();
    if (!voices || voices.length === 0) {
      return false;
    }

    return new Promise<boolean>((resolve) => {
      try {
        synth.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = Math.max(0.5, Math.min(2.0, rate));
        utter.pitch = Math.max(0.75, Math.min(1.25, pitch));
        utter.volume = Math.max(0.1, Math.min(1.0, volume));
        utter.onend = () => resolve(this.playSeq === mySeq);
        utter.onerror = () => resolve(false);
        synth.speak(utter);
      } catch {
        resolve(false);
      }
    });
  }
}

export const ttsController = new TtsController();

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("beforeunload", () => ttsController.stop());
}

export function useTtsPlayback(): TtsPlaybackSnapshot {
  return useSyncExternalStore(ttsController.subscribe, ttsController.getSnapshot);
}
