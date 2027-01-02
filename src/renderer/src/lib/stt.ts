import { CategorizedSttError } from "../../../shared/feedback";
import {
  isCloudSttProvider,
  STT_PROVIDER_CATALOG,
  type RendererSettings,
  type Speaker,
  type SttTranscribeResult,
} from "../../../shared/types";
import { encodeWav16 } from "./audioUtils";
import { localTinyAsrTranscribeDetailed } from "./localTinyAsrClient";
import { localWhisperTranscribe } from "./localWhisperClient";

export interface TranscribeUtteranceMeta {
  requestId?: string;
  sessionGeneration?: number;
  userConfirmedExternalSend?: boolean;
}

/** Generates a short quiet 16 kHz PCM WAV buffer for testing online STT connectivity & latency. */
export function createSyntheticTestWav(durationSec = 0.5, sampleRate = 16000): ArrayBuffer {
  const samples = new Float32Array(Math.max(1600, Math.round(durationSec * sampleRate)));
  return encodeWav16(samples, sampleRate);
}

/**
 * Transcribe one finalized utterance (16 kHz mono) and return full speech metadata
 * (detected language, confidence, no_speech_prob, avg_logprob, compression_ratio).
 */
export async function transcribeUtteranceDetailed(
  settings: RendererSettings,
  _speaker: Speaker,
  samples16k: Float32Array,
  signal?: AbortSignal,
  meta?: TranscribeUtteranceMeta,
): Promise<SttTranscribeResult> {
  if (signal?.aborted) {
    throw new DOMException("Aborted", "AbortError");
  }

  const { provider, model, language } = settings.stt;

  if (provider === "tinyasr") {
    return localTinyAsrTranscribeDetailed(samples16k, language || "auto", signal, {
      ...meta,
      fallbackLanguage: settings.stt.tinyasrLastLanguage,
    });
  }

  if (provider === "local-whisper") {
    const text = await localWhisperTranscribe(
      samples16k,
      model || "Xenova/whisper-tiny.en",
      language,
      signal,
      meta,
    );
    return { text };
  }

  if (isCloudSttProvider(provider)) {
    const wav = encodeWav16(samples16k, 16000);
    const requestId = meta?.requestId?.trim() || crypto.randomUUID();
    const onAbort = (): void => {
      window.eave?.stt?.cancel?.(requestId);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    try {
      const res = await window.eave.stt.transcribe({
        provider,
        model,
        language,
        wav,
        requestId,
        ...(meta?.sessionGeneration !== undefined
          ? { sessionGeneration: meta.sessionGeneration }
          : {}),
        ...(meta?.userConfirmedExternalSend !== undefined
          ? { userConfirmedExternalSend: meta.userConfirmedExternalSend }
          : {}),
      });
      if (signal?.aborted || res.cancelled) {
        throw new DOMException("Aborted", "AbortError");
      }
      if (res.error) {
        throw new CategorizedSttError(
          res.error,
          res.errorCategory ?? "unknown",
          {
            httpStatus: res.httpStatus,
            retryable: res.retryable,
            retryAfterMs: res.retryAfterMs,
            latencyMs: res.latencyMs,
            providerModel: res.providerModel,
          },
        );
      }
      return res;
    } finally {
      signal?.removeEventListener("abort", onAbort);
    }
  }

  const supported = Object.values(STT_PROVIDER_CATALOG)
    .map((entry) => entry.shortLabel)
    .join(", ");
  throw new Error(
    `Voice engine "${provider}" is not supported. Choose ${supported} in Settings.`,
  );
}

/** Transcribe one finalized utterance (16 kHz mono) using the selected provider. */
export async function transcribeUtterance(
  settings: RendererSettings,
  speaker: Speaker,
  samples16k: Float32Array,
  signal?: AbortSignal,
  meta?: TranscribeUtteranceMeta,
): Promise<string> {
  const res = await transcribeUtteranceDetailed(settings, speaker, samples16k, signal, meta);
  return res.text;
}
