import { randomUUID } from "node:crypto";
import { classifySttError, formatSttError, redactSecrets } from "../../shared/feedback";
import {
  isCloudSttProvider,
  STT_DEFAULT_MODELS,
  STT_MODEL_SUGGESTIONS,
  type ApiKeyProvider,
  type AttributionConfidence,
  type CloudSttProviderId,
  type SttErrorCategory,
  type SttProviderId,
  type SttTranscribeRequest,
  type SttTranscribeResult,
} from "../../shared/types";

export const NVIDIA_STT_NVCF_FUNCTIONS: Record<string, string> = {
  "nvidia/parakeet-tdt-0.6b-v2": "d3fe9151-442b-4204-a70d-5fcc597fd610",
  "nvidia/parakeet-ctc-1.1b-asr": "1598d209-5e27-4d3c-8079-4751568b1081",
};

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function resolveNvidiaSttUrl(model: string): string {
  const clean = model.trim();
  const functionId =
    NVIDIA_STT_NVCF_FUNCTIONS[clean] ??
    (UUID_RE.test(clean) ? clean : NVIDIA_STT_NVCF_FUNCTIONS["nvidia/parakeet-tdt-0.6b-v2"]);
  return `https://${functionId}.invocation.api.nvcf.nvidia.com/v1/audio/transcriptions`;
}

const NVIDIA_BCP47_MAP: Record<string, string> = {
  en: "en-US",
  es: "es-ES",
  fr: "fr-FR",
  de: "de-DE",
  it: "it-IT",
  pt: "pt-BR",
  nl: "nl-NL",
  ru: "ru-RU",
  ja: "ja-JP",
  ko: "ko-KR",
  zh: "zh-CN",
  hi: "hi-IN",
  ar: "ar-SA",
};

export function normalizeNvidiaLanguage(lang: string): string {
  const clean = lang.trim();
  if (!clean || clean.toLowerCase() === "auto") return "en-US";
  if (/^[a-z]{2}-[A-Z]{2}$/.test(clean)) return clean;
  if (/^[a-z]{2}[-_][a-z]{2}$/i.test(clean)) {
    const [a, b] = clean.split(/[-_]/);
    return `${a.toLowerCase()}-${b.toUpperCase()}`;
  }
  const iso = clean.split(/[-_]/)[0]?.toLowerCase() ?? "";
  return NVIDIA_BCP47_MAP[iso] ?? "en-US";
}

export const CLOUD_STT_ENDPOINTS: Record<
  CloudSttProviderId,
  { url: string; keyName: ApiKeyProvider; defaultModel: string }
> = {
  groq: {
    url: "https://api.groq.com/openai/v1/audio/transcriptions",
    keyName: "groq",
    defaultModel: STT_DEFAULT_MODELS.groq,
  },
  nvidia: {
    url: resolveNvidiaSttUrl(STT_DEFAULT_MODELS.nvidia),
    keyName: "nvidia",
    defaultModel: STT_DEFAULT_MODELS.nvidia,
  },
  deepgram: {
    url: "https://api.deepgram.com/v1/listen",
    keyName: "deepgram",
    defaultModel: STT_DEFAULT_MODELS.deepgram,
  },
  fireworks: {
    url: "https://audio-turbo.us-virginia-1.direct.fireworks.ai/v1/audio/transcriptions",
    keyName: "fireworks",
    defaultModel: STT_DEFAULT_MODELS.fireworks,
  },
  gemini: {
    url: "https://generativelanguage.googleapis.com/v1beta/models",
    keyName: "gemini",
    defaultModel: STT_DEFAULT_MODELS.gemini,
  },
  openai: {
    url: "https://api.openai.com/v1/audio/transcriptions",
    keyName: "openai",
    defaultModel: STT_DEFAULT_MODELS.openai,
  },
};

export function resolveFireworksSttUrl(model: string): string {
  return model.toLowerCase().includes("turbo")
    ? "https://audio-turbo.us-virginia-1.direct.fireworks.ai/v1/audio/transcriptions"
    : "https://audio-prod.us-virginia-1.direct.fireworks.ai/v1/audio/transcriptions";
}

/**
 * Resolves a provider-compatible cloud STT model ID, rejecting local HuggingFace IDs
 * (`owner/model`) and preset models belonging exclusively to a different STT provider.
 */
export function resolveCloudSttModel(
  provider: SttProviderId,
  requestedModel: string,
  fallbackModel: string,
): string {
  const clean = requestedModel.trim();
  if (!clean) {
    return fallbackModel;
  }
  const ownPresets = STT_MODEL_SUGGESTIONS[provider] ?? [];
  if (ownPresets.includes(clean)) {
    return clean;
  }
  if (provider === "nvidia" && (UUID_RE.test(clean) || /^nvidia\/[a-z0-9._-]+$/i.test(clean))) {
    return clean;
  }
  if (clean.includes("/")) {
    return fallbackModel;
  }
  for (const [otherProvider, models] of Object.entries(STT_MODEL_SUGGESTIONS)) {
    if (otherProvider !== provider && models.includes(clean)) {
      return fallbackModel;
    }
  }
  return clean;
}

export interface CloudSttCoordinatorDeps {
  getSenderGeneration: (senderId: number) => number;
  runTranscribe: (req: SttTranscribeRequest, signal: AbortSignal) => Promise<SttTranscribeResult>;
  createId?: () => string;
}

export interface CloudSttCoordinator {
  transcribe: (
    senderId: number,
    req: SttTranscribeRequest,
    isSenderAlive: () => boolean,
  ) => Promise<SttTranscribeResult>;
  cancel: (senderId: number, requestId?: string) => number;
  invalidateSender: (senderId: number) => number;
  abortAll: () => number;
  activeCount: () => number;
}

/**
 * Tracks active main-process cloud STT requests per sender and session generation,
 * ensuring pause/stop cancellation, session invalidation, window destruction, and app quit
 * immediately abort in-flight uploads and block stale late completions.
 */
export function createCloudSttCoordinator(deps: CloudSttCoordinatorDeps): CloudSttCoordinator {
  const active = new Map<
    string,
    { controller: AbortController; senderId: number; sessionGeneration?: number }
  >();
  const makeId = deps.createId ?? (() => randomUUID());

  const makeKey = (senderId: number, requestId: string): string => `${senderId}:${requestId}`;

  const abortByKey = (key: string): boolean => {
    const entry = active.get(key);
    if (!entry) return false;
    entry.controller.abort();
    active.delete(key);
    return true;
  };

  const cancel = (senderId: number, requestId?: string): number => {
    const trimmed = requestId?.trim();
    if (trimmed) {
      return abortByKey(makeKey(senderId, trimmed)) ? 1 : 0;
    }
    let count = 0;
    for (const [key, entry] of active.entries()) {
      if (entry.senderId === senderId) {
        entry.controller.abort();
        active.delete(key);
        count += 1;
      }
    }
    return count;
  };

  const invalidateSender = (senderId: number): number => cancel(senderId);

  const abortAll = (): number => {
    const count = active.size;
    for (const entry of active.values()) {
      entry.controller.abort();
    }
    active.clear();
    return count;
  };

  const transcribe = async (
    senderId: number,
    req: SttTranscribeRequest,
    isSenderAlive: () => boolean,
  ): Promise<SttTranscribeResult> => {
    const currentGen = deps.getSenderGeneration(senderId);
    if (req.sessionGeneration !== undefined && req.sessionGeneration < currentGen) {
      return { text: "", cancelled: true, error: "Cancelled" };
    }
    if (!isSenderAlive()) {
      return { text: "", cancelled: true, error: "Cancelled" };
    }

    const requestId = req.requestId?.trim() || makeId();
    const key = makeKey(senderId, requestId);
    abortByKey(key);

    const controller = new AbortController();
    active.set(key, {
      controller,
      senderId,
      sessionGeneration: req.sessionGeneration,
    });

    try {
      const result = await deps.runTranscribe(req, controller.signal);
      const stillCurrent =
        !controller.signal.aborted &&
        isSenderAlive() &&
        (req.sessionGeneration === undefined ||
          req.sessionGeneration >= deps.getSenderGeneration(senderId));

      if (!stillCurrent || result.cancelled) {
        return { text: "", cancelled: true, error: "Cancelled" };
      }
      return result;
    } catch {
      if (controller.signal.aborted || !isSenderAlive()) {
        return { text: "", cancelled: true, error: "Cancelled" };
      }
      return {
        text: "",
        error: "Eave couldn't finish speech transcription. Check Speech recognition settings.",
      };
    } finally {
      if (active.get(key)?.controller === controller) {
        active.delete(key);
      }
    }
  };

  return {
    transcribe,
    cancel,
    invalidateSender,
    abortAll,
    activeCount: () => active.size,
  };
}

export interface CloudSttExecutionDeps {
  getApiKey: (keyName: ApiKeyProvider) => string;
  getAllSecrets: () => string[];
  timeoutMs?: number;
}

const DEFAULT_STT_TIMEOUT_MS = 20_000;

interface ExtractedCloudTranscriptMeta {
  text: string;
  detectedLanguage?: string;
  noSpeechProb?: number;
  avgLogprob?: number;
  compressionRatio?: number;
  confidence?: AttributionConfidence;
}

function extractCloudTranscriptMeta(
  provider: CloudSttProviderId,
  payload: unknown,
): ExtractedCloudTranscriptMeta {
  if (!payload || typeof payload !== "object") return { text: "" };
  if (provider === "deepgram") {
    const dg = payload as {
      results?: {
        channels?: Array<{
          detected_language?: unknown;
          alternatives?: Array<{ transcript?: unknown; confidence?: unknown }>;
        }>;
      };
    };
    const ch = dg.results?.channels?.[0];
    const alt = ch?.alternatives?.[0];
    const transcript = alt?.transcript;
    const rawConf = typeof alt?.confidence === "number" ? alt.confidence : undefined;
    const confidence: AttributionConfidence | undefined =
      rawConf !== undefined
        ? rawConf >= 0.8
          ? "high"
          : rawConf >= 0.5
            ? "medium"
            : "low"
        : undefined;
    return {
      text: typeof transcript === "string" ? transcript.trim() : "",
      ...(typeof ch?.detected_language === "string" ? { detectedLanguage: ch.detected_language } : {}),
      ...(confidence ? { confidence } : {}),
    };
  }
  if (provider === "gemini") {
    const gem = payload as {
      candidates?: Array<{ content?: { parts?: Array<{ text?: unknown }> } }>;
    };
    const parts = gem.candidates?.[0]?.content?.parts;
    if (!Array.isArray(parts)) return { text: "" };
    return {
      text: parts
        .map((p) => (typeof p?.text === "string" ? p.text : ""))
        .join("")
        .trim(),
    };
  }

  const openaiLike = payload as {
    text?: unknown;
    language?: unknown;
    segments?: Array<{
      no_speech_prob?: unknown;
      avg_logprob?: unknown;
      compression_ratio?: unknown;
    }>;
  };
  const text = typeof openaiLike.text === "string" ? openaiLike.text.trim() : "";
  const detectedLanguage =
    typeof openaiLike.language === "string" && openaiLike.language.trim()
      ? openaiLike.language.trim()
      : undefined;

  let noSpeechProb: number | undefined;
  let avgLogprob: number | undefined;
  let compressionRatio: number | undefined;
  if (Array.isArray(openaiLike.segments) && openaiLike.segments.length > 0) {
    let nspMax = -1;
    let lpSum = 0;
    let lpCount = 0;
    let crMax = -1;
    for (const seg of openaiLike.segments) {
      if (typeof seg?.no_speech_prob === "number" && Number.isFinite(seg.no_speech_prob)) {
        if (seg.no_speech_prob > nspMax) nspMax = seg.no_speech_prob;
      }
      if (typeof seg?.avg_logprob === "number" && Number.isFinite(seg.avg_logprob)) {
        lpSum += seg.avg_logprob;
        lpCount += 1;
      }
      if (typeof seg?.compression_ratio === "number" && Number.isFinite(seg.compression_ratio)) {
        if (seg.compression_ratio > crMax) crMax = seg.compression_ratio;
      }
    }
    if (nspMax >= 0) noSpeechProb = Number(nspMax.toFixed(3));
    if (lpCount > 0) avgLogprob = Number((lpSum / lpCount).toFixed(3));
    if (crMax >= 0) compressionRatio = Number(crMax.toFixed(3));
  }

  let confidence: AttributionConfidence | undefined;
  if (noSpeechProb !== undefined || avgLogprob !== undefined || compressionRatio !== undefined) {
    if (
      (noSpeechProb !== undefined && noSpeechProb >= 0.72) ||
      (avgLogprob !== undefined && avgLogprob <= -1.0) ||
      (compressionRatio !== undefined && compressionRatio >= 2.5)
    ) {
      confidence = "low";
    } else if (
      (noSpeechProb !== undefined && noSpeechProb >= 0.4) ||
      (avgLogprob !== undefined && avgLogprob <= -0.6)
    ) {
      confidence = "medium";
    } else {
      confidence = "high";
    }
  }

  return {
    text,
    ...(detectedLanguage ? { detectedLanguage } : {}),
    ...(noSpeechProb !== undefined ? { noSpeechProb } : {}),
    ...(avgLogprob !== undefined ? { avgLogprob } : {}),
    ...(compressionRatio !== undefined ? { compressionRatio } : {}),
    ...(confidence ? { confidence } : {}),
  };
}

function buildCloudFetchInit(
  provider: CloudSttProviderId,
  model: string,
  req: SttTranscribeRequest,
  key: string,
  signal: AbortSignal,
): { url: string; init: RequestInit } {
  const cfg = CLOUD_STT_ENDPOINTS[provider];
  const lang = req.language.trim();

  if (provider === "deepgram") {
    const url = new URL(cfg.url);
    url.searchParams.set("model", model);
    url.searchParams.set("smart_format", "true");
    url.searchParams.set("punctuate", "true");
    if (lang && lang !== "auto") {
      url.searchParams.set("language", lang);
    } else {
      url.searchParams.set("detect_language", "true");
    }
    return {
      url: url.toString(),
      init: {
        method: "POST",
        headers: {
          Authorization: `Token ${key}`,
          "Content-Type": "audio/wav",
        },
        body: new Uint8Array(req.wav),
        signal,
      },
    };
  }

  if (provider === "gemini") {
    const prompt =
      lang && lang !== "auto"
        ? `Transcribe the spoken audio verbatim (language hint: ${lang}). Return only the spoken words with standard punctuation and no commentary. If there is no speech, return an empty string.`
        : "Transcribe the spoken audio verbatim. Return only the spoken words with standard punctuation and no commentary. If there is no speech, return an empty string.";
    return {
      url: `${cfg.url}/${encodeURIComponent(model)}:generateContent`,
      init: {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": key,
        },
        body: JSON.stringify({
          contents: [
            {
              parts: [
                { text: prompt },
                {
                  inline_data: {
                    mime_type: "audio/wav",
                    data: Buffer.from(req.wav).toString("base64"),
                  },
                },
              ],
            },
          ],
          generationConfig: { temperature: 0 },
        }),
        signal,
      },
    };
  }

  if (provider === "nvidia") {
    const form = new FormData();
    form.append("file", new Blob([req.wav], { type: "audio/wav" }), "audio.wav");
    form.append("language", normalizeNvidiaLanguage(lang));
    form.append("response_format", "json");
    return {
      url: resolveNvidiaSttUrl(model),
      init: {
        method: "POST",
        headers: { Authorization: `Bearer ${key}` },
        body: form,
        signal,
      },
    };
  }

  const form = new FormData();
  form.append("file", new Blob([req.wav], { type: "audio/wav" }), "audio.wav");
  form.append("model", model);
  // Groq supports verbose_json at zero extra latency to expose no_speech_prob, avg_logprob,
  // compression_ratio, and detected language for real-world noise filtering.
  form.append("response_format", provider === "groq" ? "verbose_json" : "json");
  if (lang && lang !== "auto") {
    const iso = lang.split(/[-_]/)[0]?.toLowerCase();
    if (iso && iso.length >= 2 && iso.length <= 3) form.append("language", iso);
  }

  return {
    url: provider === "fireworks" ? resolveFireworksSttUrl(model) : cfg.url,
    init: {
      method: "POST",
      headers: { Authorization: `Bearer ${key}` },
      body: form,
      signal,
    },
  };
}

const MIN_VALID_WAV_BYTES = 44 + 320; // WAV header + >=10ms @ 16kHz s16le

function parseRetryAfterMs(headers: Headers | undefined): number | undefined {
  if (!headers) return undefined;
  const raw = headers.get("retry-after")?.trim();
  if (!raw) return undefined;
  const sec = Number(raw);
  if (Number.isFinite(sec) && sec > 0) {
    return Math.min(30_000, Math.round(sec * 1000));
  }
  const dateMs = Date.parse(raw);
  if (Number.isFinite(dateMs)) {
    const delta = dateMs - Date.now();
    if (delta > 0) return Math.min(30_000, delta);
  }
  return undefined;
}

function isRetryableSttCategory(category: SttErrorCategory): boolean {
  return category === "rate-limit" || category === "server" || category === "timeout" || category === "network";
}

function isValidWavPayload(wav: ArrayBuffer): boolean {
  if (!wav || wav.byteLength < MIN_VALID_WAV_BYTES) return false;
  const bytes = new Uint8Array(wav, 0, 12);
  // Check RIFF....WAVE signature cleanly
  return (
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x41 &&
    bytes[10] === 0x56 &&
    bytes[11] === 0x45
  );
}

/**
 * Pure main-process cloud STT executor supporting Groq, Deepgram, Fireworks AI,
 * Google Gemini, and OpenAI with uniform abort, timeout, Retry-After parsing,
 * structured error classification, and secret redaction.
 */
export async function executeCloudSttRequest(
  req: SttTranscribeRequest,
  deps: CloudSttExecutionDeps,
  callerSignal?: AbortSignal,
  fetchFn: typeof fetch = fetch,
): Promise<SttTranscribeResult> {
  if (!isCloudSttProvider(req.provider)) {
    return {
      text: "",
      errorCategory: "unsupported-provider",
      retryable: false,
      error:
        "Selected speech recognition provider isn't supported. Choose Local Whisper, Groq, NVIDIA Build, Deepgram, Fireworks AI, Google Gemini, or OpenAI in Settings.",
    };
  }

  if (callerSignal?.aborted) {
    return { text: "", cancelled: true, error: "Cancelled" };
  }

  if (!isValidWavPayload(req.wav)) {
    return {
      text: "",
      errorCategory: "invalid-audio",
      retryable: false,
      error: formatSttError(req.provider, "Invalid or empty WAV segment", {
        category: "invalid-audio",
      }).message,
    };
  }

  const cfg = CLOUD_STT_ENDPOINTS[req.provider];
  const key = deps.getApiKey(cfg.keyName).trim();
  const initialSecrets = deps.getAllSecrets();
  if (!key) {
    return {
      text: "",
      errorCategory: "missing-key",
      retryable: false,
      error: formatSttError(req.provider, null, { missingKey: true }).message,
    };
  }

  const collectSecrets = (): string[] =>
    Array.from(new Set([key, ...initialSecrets, ...deps.getAllSecrets()].filter(Boolean)));

  const model = resolveCloudSttModel(req.provider, req.model, cfg.defaultModel);
  const controller = new AbortController();
  let timedOut = false;
  const startedAt = Date.now();
  const onCallerAbort = (): void => controller.abort();
  callerSignal?.addEventListener("abort", onCallerAbort, { once: true });
  const timeoutMs = deps.timeoutMs ?? DEFAULT_STT_TIMEOUT_MS;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  try {
    const { url, init } = buildCloudFetchInit(req.provider, model, req, key, controller.signal);
    const res = await fetchFn(url, init);
    const latencyMs = Date.now() - startedAt;
    if (callerSignal?.aborted) {
      return { text: "", cancelled: true, error: "Cancelled", latencyMs, providerModel: model };
    }
    if (!res.ok) {
      const secrets = collectSecrets();
      const body = redactSecrets((await res.text()).slice(0, 240), secrets);
      const retryAfterMs = parseRetryAfterMs(res.headers);
      const category = classifySttError(req.provider, body, { status: res.status });
      console.warn(`[stt:${req.provider}] HTTP ${res.status} (${category}):`, body);
      return {
        text: "",
        errorCategory: category,
        httpStatus: res.status,
        retryable: isRetryableSttCategory(category),
        ...(retryAfterMs !== undefined ? { retryAfterMs } : {}),
        latencyMs,
        providerModel: model,
        error: formatSttError(req.provider, body, {
          status: res.status,
          secrets,
          category,
          retryAfterMs,
        }).message,
      };
    }
    const contentType = res.headers?.get?.("content-type")?.toLowerCase() ?? "";
    const rawBody = await res.text();
    if (callerSignal?.aborted) {
      return { text: "", cancelled: true, error: "Cancelled", latencyMs, providerModel: model };
    }
    let extracted: ExtractedCloudTranscriptMeta = { text: "" };
    try {
      const data: unknown = JSON.parse(rawBody);
      extracted = extractCloudTranscriptMeta(req.provider, data);
    } catch {
      if (contentType.includes("text/plain") || req.provider === "nvidia") {
        extracted = { text: rawBody.trim() };
      }
    }
    if (callerSignal?.aborted) {
      return { text: "", cancelled: true, error: "Cancelled", latencyMs, providerModel: model };
    }
    return {
      text: extracted.text,
      latencyMs,
      providerModel: model,
      ...(extracted.detectedLanguage ? { detectedLanguage: extracted.detectedLanguage } : {}),
      ...(extracted.noSpeechProb !== undefined ? { noSpeechProb: extracted.noSpeechProb } : {}),
      ...(extracted.avgLogprob !== undefined ? { avgLogprob: extracted.avgLogprob } : {}),
      ...(extracted.compressionRatio !== undefined
        ? { compressionRatio: extracted.compressionRatio }
        : {}),
      ...(extracted.confidence ? { confidence: extracted.confidence } : {}),
    };
  } catch (err) {
    const latencyMs = Date.now() - startedAt;
    if (callerSignal?.aborted && !timedOut) {
      return { text: "", cancelled: true, error: "Cancelled", latencyMs, providerModel: model };
    }
    const secrets = collectSecrets();
    const detail = redactSecrets(err instanceof Error ? err.message : String(err), secrets);
    const category: SttErrorCategory = timedOut
      ? "timeout"
      : classifySttError(req.provider, err);
    console.warn(`[stt:${req.provider}] transcription failed (${category}):`, detail);
    return {
      text: "",
      errorCategory: category,
      retryable: isRetryableSttCategory(category),
      latencyMs,
      providerModel: model,
      error: formatSttError(req.provider, err, { secrets, category }).message,
    };
  } finally {
    clearTimeout(timer);
    callerSignal?.removeEventListener("abort", onCallerAbort);
  }
}
