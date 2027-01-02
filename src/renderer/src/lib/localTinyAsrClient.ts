import { CategorizedSttError, formatSttError } from "../../../shared/feedback";
import {
  applyTinyAsrEvents,
  createInitialTinyAsrTranscriptState,
  getTinyAsrDisplayText,
  type TinyAsrTranscriptState,
} from "../../../shared/tinyAsrModels";
import type { SttTranscribeResult } from "../../../shared/types";

export interface LocalTinyAsrTranscribeMeta {
  requestId?: string;
  sessionGeneration?: number;
  fallbackLanguage?: string;
  candidates?: string[];
  contextPhrases?: string[];
}

function toAudioBytes(samples16k: Float32Array): Uint8Array {
  return new Uint8Array(
    samples16k.buffer,
    samples16k.byteOffset,
    samples16k.byteLength,
  ).slice();
}

/**
 * Runs full-context on-device TinyASR transcription (with optional TinyLID auto-detection)
 * over the main-process managed Rust sidecar. Never falls back silently to cloud STT.
 */
export async function localTinyAsrTranscribeDetailed(
  samples16k: Float32Array,
  language: string,
  signal?: AbortSignal,
  meta?: LocalTinyAsrTranscribeMeta,
): Promise<SttTranscribeResult> {
  if (signal?.aborted) {
    throw new DOMException("Aborted", "AbortError");
  }
  const bridge = typeof window !== "undefined" ? window.eave?.tinyasr : undefined;
  if (!bridge?.transcribe) {
    throw new CategorizedSttError(
      "TinyASR bridge is unavailable.",
      "unsupported-provider",
      { retryable: false },
    );
  }

  const requestId = meta?.requestId?.trim() || crypto.randomUUID();
  const onAbort = (): void => {
    bridge.cancelTranscribe(requestId);
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    const res = await bridge.transcribe({
      requestId,
      audio: toAudioBytes(samples16k),
      language: language || "auto",
      ...(meta?.fallbackLanguage ? { fallbackLanguage: meta.fallbackLanguage } : {}),
      ...(meta?.candidates && meta.candidates.length > 0 ? { candidates: meta.candidates } : {}),
      ...(meta?.contextPhrases && meta.contextPhrases.length > 0
        ? { contextPhrases: meta.contextPhrases }
        : {}),
      ...(meta?.sessionGeneration !== undefined
        ? { sessionGeneration: meta.sessionGeneration }
        : {}),
    });

    if (signal?.aborted || res.cancelled) {
      throw new DOMException("Aborted", "AbortError");
    }

    if (!res.ok) {
      const category =
        res.errorCode === "not-installed"
          ? "missing-key"
          : res.errorCode === "runtime-missing"
            ? "server"
            : res.errorCode === "invalid-audio"
              ? "invalid-audio"
              : "unknown";
      throw new CategorizedSttError(
        res.error || formatSttError("tinyasr", res.error).message,
        category,
        {
          retryable: false,
          latencyMs: res.latencyMs,
          providerModel: res.providerModel,
        },
      );
    }

    return {
      text: res.text,
      detectedLanguage: res.detectedLanguage,
      latencyMs: res.latencyMs,
      providerModel: res.providerModel,
    };
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }
}

export interface TinyAsrLiveStreamHandle {
  sessionId: string;
  language: string;
  push: (samples16k: Float32Array) => Promise<{
    committedText: string;
    partialText: string;
    fullText: string;
    eouProb: number;
  }>;
  finish: () => Promise<{
    committedText: string;
    fullText: string;
    eouProb: number;
  }>;
  cancel: () => void;
}

/**
 * Opens an incremental streaming TinyASR session for live dictation partial previews.
 * Properly applies `commit`, `partial`, `replace`, and `eou` events without duplicating text.
 */
export async function startTinyAsrStreamSession(opts: {
  language: string;
  lowCpu?: boolean;
  contextPhrases?: string[];
}): Promise<TinyAsrLiveStreamHandle | null> {
  const bridge = typeof window !== "undefined" ? window.eave?.tinyasr : undefined;
  if (!bridge?.sessionStart) return null;

  const sessionId = `tinyasr-live-${crypto.randomUUID()}`;
  const start = await bridge.sessionStart({
    sessionId,
    language: opts.language || "auto",
    lowCpu: opts.lowCpu ?? true,
    ...(opts.contextPhrases && opts.contextPhrases.length > 0
      ? { contextPhrases: opts.contextPhrases }
      : {}),
  });
  if (!start.ok) return null;

  let state: TinyAsrTranscriptState = createInitialTinyAsrTranscriptState();
  let closed = false;

  return {
    sessionId,
    language: start.language || opts.language || "en",
    async push(samples16k: Float32Array) {
      if (closed || samples16k.length === 0) {
        const display = getTinyAsrDisplayText(state);
        return { ...display, eouProb: state.lastEouProb };
      }
      const res = await bridge.sessionPush(sessionId, toAudioBytes(samples16k));
      if (res.ok && Array.isArray(res.events) && res.events.length > 0) {
        state = applyTinyAsrEvents(state, res.events);
      }
      const display = getTinyAsrDisplayText(state);
      return { ...display, eouProb: state.lastEouProb };
    },
    async finish() {
      if (closed) {
        const display = getTinyAsrDisplayText(state);
        return {
          committedText: display.committedText,
          fullText: display.fullText,
          eouProb: state.lastEouProb,
        };
      }
      closed = true;
      const res = await bridge.sessionFinish(sessionId);
      if (res.ok && Array.isArray(res.events) && res.events.length > 0) {
        state = applyTinyAsrEvents(state, res.events);
      }
      const display = getTinyAsrDisplayText(state);
      return {
        committedText: display.committedText,
        fullText: display.fullText,
        eouProb: state.lastEouProb,
      };
    },
    cancel() {
      if (closed) return;
      closed = true;
      bridge.sessionCancel(sessionId);
    },
  };
}
