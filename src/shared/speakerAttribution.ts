import type {
  AttributionConfidence,
  SourceChannel,
  Speaker,
  SpeakerRole,
} from "./types";

export interface AudioSegmentMetadata {
  segmentId: string;
  sourceId: string;
  sourceChannel: SourceChannel;
  deviceLabel: string;
  startedAt: number;
  endedAt: number;
  durationMs: number;
  sampleRate: number;
  channels: number;
  peakRms: number;
  avgRms: number;
  voicedRatio: number;
  noiseFloor?: number;
  snrRatio?: number;
}

export interface SttConfidenceMeta {
  detectedLanguage?: string;
  noSpeechProb?: number;
  avgLogprob?: number;
  compressionRatio?: number;
  confidence?: AttributionConfidence;
}

export interface RecentTranscriptTurn {
  segmentId?: string;
  speaker: Speaker;
  speakerRole?: SpeakerRole;
  text: string;
  ts: number;
}

export interface TtsFeedbackContext {
  active: boolean;
  lastSpokenText: string;
  lastEndedAt: number;
  recentSuggestedAnswers?: ReadonlyArray<{ text: string; ts: number }>;
}

export type AttributionSuppressionReason =
  | "cross-channel-bleed"
  | "tts-feedback"
  | "whisper-hallucination"
  | "low-confidence"
  | "language-mismatch";

export interface SpeakerAttributionResult {
  role: SpeakerRole;
  /** Backward-compatible coarse stream speaker field (mapped carefully so UI/LLM don't treat unknown/interviewer as user). */
  legacySpeaker: Speaker;
  confidence: AttributionConfidence;
  sourceChannel: SourceChannel;
  label: string;
  reason: string;
  suppressedAsEcho?: boolean;
  suppressedReason?: AttributionSuppressionReason;
}

const WHISPER_HALLUCINATION_RE =
  /^(?:thank you(?:\s+very\s+much|\s+so\s+much)?|thanks(?:\s+for\s+(?:watching|listening))?|you|gracias|obrigad[oa]|vielen\s+dank|merci(?:\s+beaucoup)?|danke(?:\s+sch[oö]n)?|bye(?:\s+bye)?|goodbye|see you(?: next time)?|please\s+subscribe|like\s+and\s+subscribe|subtitles?\s+by\b.*|mbc|amara\.org|amara|i['’]m\s+going\s+to\s+go\s+to\s+the\s+next\s+one|i['’]m\s+coming\s+out\s+of\s+the\s+flight\b.*|tumepata\s+geti\b.*|y\s+eso[,\s]+vamos\s+con\s+la\s+imagen\b.*|e\s+uma\s+coisa\s+que\s+eu\s+acho\b.*|\.{2,}|[♪♫\s.,!?-]+)[.!?\s]*$/i;

const FOREIGN_HALLUCINATION_PHRASE_RE =
  /\b(?:gracias|obrigad[oa]|vielen\s+dank|merci\s+beaucoup|danke\s+sch[oö]n|vamos\s+con\s+la\s+imagen|uma\s+coisa\s+que\s+eu\s+acho|tumepata\s+geti|suscr[ií]bete|abonnieren)\b/i;

const SHORT_LEGITIMATE_REPLY_RE =
  /^(?:yes|no|yeah|yep|nope|sure|absolutely|definitely|certainly|correct|right|exactly|agreed|got\s+it|makes\s+sense|sounds\s+good|okay|ok|i\s+do|i\s+did|i\s+have|i\s+can|i\s+will|not\s+yet|true|false|of\s+course|for\s+sure)[.!?\s]*$/i;

const INTERVIEWER_SELF_INTRO_RE =
  /\b(?:my\s+name\s+is\s+[a-z]{2,20}(?:\s+[a-z]{2,20})?.*\b(?:ai\s+recruiter|ai\s+interviewer|your\s+(?:ai\s+)?interviewer|recruiter\s+at)|i['’]m\s+(?:zara|zahra|[a-z]{2,20})[,\s]+(?:your\s+(?:ai\s+)?interviewer|an?\s+ai\s+(?:recruiter|interviewer))|welcome\s+to\s+(?:this|your)\s+(?:ai\s+)?interview\s+with|experience\s+provides\s+useful\s+context)\b/i;

const INTERVIEWER_PROMPT_RE =
  /^(?:can you introduce yourself|could you tell me (?:a bit )?about yourself|tell me (?:a bit )?about yourself|walk me through your (?:background|experience|resume)|tell me about a time|when reviewing a small code change|let['’]s move on to|why are you interested in|what brings you to|experience provides useful context)\b/i;

const ENGLISH_LANG_CODES = new Set(["en", "english", "en-us", "en-gb", "en-au", "en-ca", "en-in"]);

function tokenizeNormalized(raw: string): string[] {
  return raw
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

/**
 * Computes directional overlap ratio in [0, 1] between two normalized texts.
 * Checks word-boundary-padded substring containment (for long chunks) and multiset token overlap.
 */
export function computeLexicalOverlap(a: string, b: string): number {
  const toksA = tokenizeNormalized(a);
  const toksB = tokenizeNormalized(b);
  if (toksA.length === 0 || toksB.length === 0) return 0;

  const normA = toksA.join(" ");
  const normB = toksB.join(" ");
  const paddedA = ` ${normA} `;
  const paddedB = ` ${normB} `;
  if (
    normA.length >= 10 &&
    normB.length >= 10 &&
    (paddedA.includes(paddedB) || paddedB.includes(paddedA))
  ) {
    return 1.0;
  }

  const minLen = Math.min(toksA.length, toksB.length);
  if (minLen < 2) return normA === normB ? 1.0 : 0;

  const counts = new Map<string, number>();
  for (const t of toksA) counts.set(t, (counts.get(t) ?? 0) + 1);
  let matched = 0;
  for (const t of toksB) {
    const rem = counts.get(t) ?? 0;
    if (rem > 0) {
      counts.set(t, rem - 1);
      matched += 1;
    }
  }
  return matched / minLen;
}

/**
 * Recognizes brief legitimate interview replies ("Yes", "No", "Sure", "Absolutely")
 * so quality/noise filters never silently drop valid short answers.
 */
export function isShortLegitimateReply(text: string): boolean {
  return SHORT_LEGITIMATE_REPLY_RE.test(text.trim());
}

/**
 * Checks whether an English-configured session received a foreign-language Whisper
 * hallucination on noisy audio (without blocking intentional non-English interviews).
 */
export function isUnexpectedForeignNoise(
  text: string,
  configuredLanguage?: string,
  sttMeta?: SttConfidenceMeta,
  meta?: Partial<AudioSegmentMetadata>,
): boolean {
  const clean = text.trim();
  if (!clean) return false;
  const cfg = (configuredLanguage ?? "auto").trim().toLowerCase();
  const isExplicitEnglish = cfg.startsWith("en");
  if (!isExplicitEnglish) return false;

  const detected = (sttMeta?.detectedLanguage ?? "").trim().toLowerCase();
  const foreignDetected = Boolean(detected && !ENGLISH_LANG_CODES.has(detected));
  const foreignPhrase = FOREIGN_HALLUCINATION_PHRASE_RE.test(clean);

  if (!foreignDetected && !foreignPhrase) return false;

  if (WHISPER_HALLUCINATION_RE.test(clean) || foreignPhrase) {
    return true;
  }
  if (
    foreignDetected &&
    ((sttMeta?.noSpeechProb ?? 0) >= 0.35 ||
      (sttMeta?.avgLogprob ?? 0) <= -0.8 ||
      (meta?.snrRatio !== undefined && meta.snrRatio < 2.6))
  ) {
    return true;
  }
  return false;
}

/**
 * Filters classic Whisper silence/noise hallucinations (e.g. "Thank you.", "You.",
 * "Gracias.", "Obrigado.", "Vielen Dank.", "Tumepata geti...") when audio is noisy,
 * sparse, or low-confidence. Preserves genuine spoken replies.
 */
export function isLikelyWhisperHallucination(
  text: string,
  meta?: Partial<AudioSegmentMetadata>,
  sttMeta?: SttConfidenceMeta,
): boolean {
  const clean = text.trim();
  if (!clean) return true;
  // Pure punctuation / symbols
  if (!/[\p{L}\p{N}]/u.test(clean)) return true;
  if (!WHISPER_HALLUCINATION_RE.test(clean)) return false;

  // High-probability non-English/broadcast hallucination phrases are always noise
  if (
    /^(?:subtitles?\s+by|amara|mbc|please\s+subscribe|like\s+and\s+subscribe|thanks\s+for\s+watching|i['’]m\s+going\s+to\s+go\s+to\s+the\s+next\s+one|i['’]m\s+coming\s+out\s+of\s+the\s+flight|tumepata\s+geti|y\s+eso[,\s]+vamos\s+con\s+la\s+imagen|e\s+uma\s+coisa\s+que\s+eu\s+acho)/i.test(
      clean,
    )
  ) {
    return true;
  }

  if (sttMeta?.noSpeechProb !== undefined && sttMeta.noSpeechProb >= 0.45) {
    return true;
  }

  if (!meta) return false;
  const durationMs = meta.durationMs ?? 0;
  const avgRms = meta.avgRms ?? 0;
  const peakRms = meta.peakRms ?? 0;
  const voicedRatio = meta.voicedRatio ?? 1;
  const snrRatio = meta.snrRatio;

  if (snrRatio !== undefined && snrRatio < 2.4) return true;
  if (durationMs > 0 && durationMs < 2200 && avgRms < 0.028 && peakRms < 0.06) {
    return true;
  }
  if (voicedRatio < 0.18 && avgRms < 0.032) {
    return true;
  }
  return false;
}

/**
 * Evaluates Groq/Whisper confidence signals (repetition loops, high no_speech_prob,
 * poor logprob with low SNR) while protecting short legitimate answers.
 */
export function isLowConfidenceNoise(
  text: string,
  meta?: Partial<AudioSegmentMetadata>,
  sttMeta?: SttConfidenceMeta,
): boolean {
  const clean = text.trim();
  if (!clean) return true;
  const words = tokenizeNormalized(clean);
  if (words.length === 0) return true;

  if (sttMeta?.compressionRatio !== undefined && sttMeta.compressionRatio >= 2.6) {
    return true;
  }
  if (
    sttMeta?.noSpeechProb !== undefined &&
    sttMeta.noSpeechProb >= 0.78 &&
    !isShortLegitimateReply(clean) &&
    !((meta?.peakRms ?? 0) >= 0.045 && words.length >= 5)
  ) {
    return true;
  }
  if (
    sttMeta?.avgLogprob !== undefined &&
    sttMeta.avgLogprob <= -1.2 &&
    (meta?.snrRatio ?? 99) < 2.5
  ) {
    return true;
  }
  return false;
}

/**
 * Detects whether an utterance (on either `mic` OR `system` PipeWire loopback)
 * is actually Eave's own read-aloud TTS playback or a recently generated suggested answer.
 */
export function isLikelyTtsFeedbackEcho(
  text: string,
  tts: TtsFeedbackContext | undefined,
  now = Date.now(),
): boolean {
  if (!tts) return false;
  const withinEchoWindow = tts.active || (tts.lastEndedAt > 0 && now - tts.lastEndedAt <= 6000);
  if (!withinEchoWindow) return false;

  if (tts.lastSpokenText.trim()) {
    if (computeLexicalOverlap(text, tts.lastSpokenText) >= 0.42) {
      return true;
    }
  }
  if (tts.recentSuggestedAnswers && tts.recentSuggestedAnswers.length > 0) {
    for (const ans of tts.recentSuggestedAnswers) {
      if (now - ans.ts <= 12_000 && ans.text.trim()) {
        if (computeLexicalOverlap(text, ans.text) >= 0.45) {
          return true;
        }
      }
    }
  }
  return false;
}

/**
 * Detects cross-channel speaker bleed where system playback leaks into the mic within 7.5s.
 */
export function isLikelyAcousticBleed(
  sourceChannel: SourceChannel,
  text: string,
  recentTurns: readonly RecentTranscriptTurn[],
  now = Date.now(),
  recentSystemPeakRms = 0,
  micPeakRms = 0,
): boolean {
  if (sourceChannel !== "mic") return false;
  const normTokens = tokenizeNormalized(text);
  if (normTokens.length === 0) return false;

  for (let i = recentTurns.length - 1; i >= 0; i--) {
    const prev = recentTurns[i];
    if (now - prev.ts > 7500) break;
    if (prev.speaker !== "them" && prev.speakerRole !== "interviewer") continue;

    const overlap = computeLexicalOverlap(text, prev.text);
    if (overlap >= 0.85) return true;
    if (
      recentSystemPeakRms >= 0.012 &&
      overlap >= 0.48 &&
      normTokens.length >= 3 &&
      (micPeakRms <= 0 || micPeakRms <= recentSystemPeakRms * 1.25)
    ) {
      return true;
    }
  }
  return false;
}

/**
 * Authoritative speaker attribution model.
 * Never attributes uncertain microphone speaker bleed, interviewer introductions,
 * background noise hallucinations, or Eave's own TTS playback as "You".
 */
export function attributeUtterance(input: {
  sourceChannel: SourceChannel;
  text: string;
  systemAudioActive: boolean;
  configuredInterviewerName?: string;
  isLiveInterview?: boolean;
  configuredLanguage?: string;
  meta?: Partial<AudioSegmentMetadata>;
  sttMeta?: SttConfidenceMeta;
  recentTurns?: readonly RecentTranscriptTurn[];
  recentSystemPeakRms?: number;
  tts?: TtsFeedbackContext;
  now?: number;
}): SpeakerAttributionResult {
  const now = input.now ?? Date.now();
  const cleanText = input.text.trim();
  const interviewerName = input.configuredInterviewerName?.trim();

  if (input.sourceChannel === "manual") {
    return {
      role: "you",
      legacySpeaker: "you",
      confidence: "high",
      sourceChannel: "manual",
      label: input.isLiveInterview ? "You · Typed" : "You · Asked",
      reason: "Explicitly typed by you.",
    };
  }

  // Suppress Eave's own read-aloud TTS playback on BOTH mic AND system PipeWire loopback
  if (isLikelyTtsFeedbackEcho(cleanText, input.tts, now)) {
    return {
      role: "unknown",
      legacySpeaker: input.sourceChannel === "system" ? "them" : "you",
      confidence: "low",
      sourceChannel: input.sourceChannel,
      label: "Eave playback echo",
      reason: "Matched Eave's own read-aloud audio / suggested answer.",
      suppressedAsEcho: true,
      suppressedReason: "tts-feedback",
    };
  }

  // Check unexpected foreign-language noise when an explicit interview language (e.g. English) is configured
  if (isUnexpectedForeignNoise(cleanText, input.configuredLanguage, input.sttMeta, input.meta)) {
    return {
      role: "unknown",
      legacySpeaker: input.sourceChannel === "system" ? "them" : "you",
      confidence: "low",
      sourceChannel: input.sourceChannel,
      label: "Filtered foreign noise",
      reason: `Filtered unexpected non-${input.configuredLanguage} noise/hallucination artifact.`,
      suppressedAsEcho: true,
      suppressedReason: "language-mismatch",
    };
  }

  // Check low-confidence Whisper artifacts & repetition loops
  if (isLowConfidenceNoise(cleanText, input.meta, input.sttMeta)) {
    return {
      role: "unknown",
      legacySpeaker: input.sourceChannel === "system" ? "them" : "you",
      confidence: "low",
      sourceChannel: input.sourceChannel,
      label: "Filtered low-confidence noise",
      reason: "Filtered low-confidence or repetitive speech-recognition artifact.",
      suppressedAsEcho: true,
      suppressedReason: "low-confidence",
    };
  }

  if (isLikelyWhisperHallucination(cleanText, input.meta, input.sttMeta)) {
    return {
      role: "unknown",
      legacySpeaker: input.sourceChannel === "system" ? "them" : "you",
      confidence: "low",
      sourceChannel: input.sourceChannel,
      label: "Ignored low-energy noise",
      reason: "Low-energy hallucination artifact filtered.",
      suppressedAsEcho: true,
      suppressedReason: "whisper-hallucination",
    };
  }

  if (input.sourceChannel === "system") {
    const label = input.isLiveInterview
      ? interviewerName || "Interviewer"
      : "Participant";
    return {
      role: input.isLiveInterview ? "interviewer" : "other",
      legacySpeaker: "them",
      confidence: "high",
      sourceChannel: "system",
      label,
      reason: interviewerName
        ? `Captured from system/call audio (configured interviewer: ${interviewerName}).`
        : "Captured from independent system/call audio channel.",
    };
  }

  // Microphone channel (`sourceChannel === "mic"`)
  if (
    isLikelyAcousticBleed(
      "mic",
      cleanText,
      input.recentTurns ?? [],
      now,
      input.recentSystemPeakRms ?? 0,
      input.meta?.peakRms ?? 0,
    )
  ) {
    return {
      role: "unknown",
      legacySpeaker: "them",
      confidence: "low",
      sourceChannel: "mic",
      label: "Suppressed speaker echo",
      reason: "Microphone picked up call audio already captured on system audio.",
      suppressedAsEcho: true,
      suppressedReason: "cross-channel-bleed",
    };
  }

  const recentSysPeak = input.recentSystemPeakRms ?? 0;
  const looksLikeInterviewerSpeech =
    INTERVIEWER_SELF_INTRO_RE.test(cleanText) ||
    ((!input.systemAudioActive || recentSysPeak >= 0.014) && INTERVIEWER_PROMPT_RE.test(cleanText));

  if (looksLikeInterviewerSpeech) {
    return {
      role: "unknown",
      legacySpeaker: "them",
      confidence: "low",
      sourceChannel: "mic",
      label: "Speaker uncertain",
      reason: input.systemAudioActive
        ? "Picked up on microphone but phrased like interviewer introduction/prompt (possible speaker bleed)."
        : "System/call audio is inactive; this microphone utterance reads like interviewer speech.",
    };
  }

  if (!input.systemAudioActive && input.isLiveInterview) {
    return {
      role: "you",
      legacySpeaker: "you",
      confidence: "medium",
      sourceChannel: "mic",
      label: "You · Mic only",
      reason: "Captured via microphone while system/call audio is inactive; speaker bleed from speakers cannot be separated.",
    };
  }

  return {
    role: "you",
    legacySpeaker: "you",
    confidence: "high",
    sourceChannel: "mic",
    label: "You",
    reason: "Captured cleanly from your microphone channel.",
  };
}
