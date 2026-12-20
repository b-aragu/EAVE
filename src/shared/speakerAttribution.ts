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
}

export interface RecentTranscriptTurn {
  speaker: Speaker;
  speakerRole?: SpeakerRole;
  text: string;
  ts: number;
}

export interface TtsFeedbackContext {
  active: boolean;
  lastSpokenText: string;
  lastEndedAt: number;
}

export interface SpeakerAttributionResult {
  role: SpeakerRole;
  /** Backward-compatible coarse stream speaker field (mapped carefully so UI/LLM don't treat unknown/interviewer as user). */
  legacySpeaker: Speaker;
  confidence: AttributionConfidence;
  sourceChannel: SourceChannel;
  label: string;
  reason: string;
  suppressedAsEcho?: boolean;
  suppressedReason?:
    | "cross-channel-bleed"
    | "tts-feedback"
    | "whisper-hallucination";
}

const WHISPER_HALLUCINATION_RE =
  /^(?:thank you(?:\s+very\s+much|\s+so\s+much)?|thanks(?:\s+for\s+watching)?|you|gracias|merci|bye(?:\s+bye)?|subtitles?\s+by\b.*|mbc|amara\.org|amara)[.!?\s]*$/i;

const INTERVIEWER_SELF_INTRO_RE =
  /\b(?:my\s+name\s+is\s+[a-z]{2,20}(?:\s+[a-z]{2,20})?.*\b(?:ai\s+recruiter|ai\s+interviewer|your\s+(?:ai\s+)?interviewer|recruiter\s+at)|i['’]m\s+[a-z]{2,20}(?:\s+[a-z]{2,20})?[,\s]+(?:your\s+(?:ai\s+)?interviewer|an?\s+ai\s+(?:recruiter|interviewer))|welcome\s+to\s+(?:this|your)\s+(?:ai\s+)?interview\s+with)\b/i;

const INTERVIEWER_PROMPT_RE =
  /^(?:can you introduce yourself|tell me about yourself|walk me through your (?:background|experience|resume)|why are you interested in|what brings you to)\b/i;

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
 * Checks substring containment (for long chunks) and multiset token overlap.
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
 * Filters classic Whisper silence/noise hallucinations (e.g. "Thank you.", "You.", "Gracias.")
 * when the audio segment is short/low-energy or lacks sustained speech. Never suppresses
 * genuine louder user responses when system/mic capture has real speech energy.
 */
export function isLikelyWhisperHallucination(
  text: string,
  meta?: Partial<AudioSegmentMetadata>,
): boolean {
  const clean = text.trim();
  if (!clean) return true;
  if (!WHISPER_HALLUCINATION_RE.test(clean)) return false;

  if (!meta) return false;
  const durationMs = meta.durationMs ?? 0;
  const avgRms = meta.avgRms ?? 0;
  const peakRms = meta.peakRms ?? 0;
  const voicedRatio = meta.voicedRatio ?? 1;

  // Low-energy / sparse-voiced short segment matching known Whisper hallucination strings
  if (durationMs > 0 && durationMs < 1900 && avgRms < 0.025 && peakRms < 0.055) {
    return true;
  }
  if (voicedRatio < 0.16 && avgRms < 0.03) {
    return true;
  }
  return false;
}

/**
 * Detects whether a microphone utterance was actually Eave's own read-aloud TTS playback
 * re-entering the laptop microphone while speaking or within a 1.5s trailing tail.
 */
export function isLikelyTtsFeedbackEcho(
  text: string,
  tts: TtsFeedbackContext | undefined,
  now = Date.now(),
): boolean {
  if (!tts || !tts.lastSpokenText.trim()) return false;
  const withinEchoWindow = tts.active || (tts.lastEndedAt > 0 && now - tts.lastEndedAt <= 1800);
  if (!withinEchoWindow) return false;

  const overlap = computeLexicalOverlap(text, tts.lastSpokenText);
  return overlap >= 0.45;
}

/**
 * Detects cross-channel speaker bleed where system playback leaks into the mic within 4.5s.
 */
export function isLikelyAcousticBleed(
  sourceChannel: SourceChannel,
  text: string,
  recentTurns: readonly RecentTranscriptTurn[],
  now = Date.now(),
  recentSystemPeakRms = 0,
): boolean {
  if (sourceChannel !== "mic") return false;
  const normTokens = tokenizeNormalized(text);
  if (normTokens.length === 0) return false;

  for (let i = recentTurns.length - 1; i >= 0; i--) {
    const prev = recentTurns[i];
    if (now - prev.ts > 4500) break;
    if (prev.speaker !== "them" && prev.speakerRole !== "interviewer") continue;

    const overlap = computeLexicalOverlap(text, prev.text);
    if (overlap >= 0.8) return true;
    // Slightly looser threshold when system channel was audibly loud during the window
    if (recentSystemPeakRms >= 0.015 && overlap >= 0.52 && normTokens.length >= 3) {
      return true;
    }
  }
  return false;
}

/**
 * Authoritative speaker attribution model.
 * Never attributes uncertain microphone speaker bleed or interviewer self-introductions as "You",
 * and never invents unconfigured participant identities.
 */
export function attributeUtterance(input: {
  sourceChannel: SourceChannel;
  text: string;
  systemAudioActive: boolean;
  configuredInterviewerName?: string;
  isLiveInterview?: boolean;
  meta?: Partial<AudioSegmentMetadata>;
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

  if (input.sourceChannel === "system") {
    if (isLikelyWhisperHallucination(cleanText, input.meta)) {
      return {
        role: "unknown",
        legacySpeaker: "them",
        confidence: "low",
        sourceChannel: "system",
        label: "Ignored low-energy noise",
        reason: "Low-energy system-audio hallucination artifact filtered.",
        suppressedAsEcho: true,
        suppressedReason: "whisper-hallucination",
      };
    }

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
  if (isLikelyTtsFeedbackEcho(cleanText, input.tts, now)) {
    return {
      role: "unknown",
      legacySpeaker: "you",
      confidence: "low",
      sourceChannel: "mic",
      label: "Eave playback echo",
      reason: "Matched Eave's own read-aloud audio re-entering microphone.",
      suppressedAsEcho: true,
      suppressedReason: "tts-feedback",
    };
  }

  if (
    isLikelyAcousticBleed(
      "mic",
      cleanText,
      input.recentTurns ?? [],
      now,
      input.recentSystemPeakRms ?? 0,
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

  if (isLikelyWhisperHallucination(cleanText, input.meta)) {
    return {
      role: "unknown",
      legacySpeaker: "you",
      confidence: "low",
      sourceChannel: "mic",
      label: "Ignored low-energy noise",
      reason: "Short low-energy microphone hallucination filtered.",
      suppressedAsEcho: true,
      suppressedReason: "whisper-hallucination",
    };
  }

  // Detect unmistakable interviewer self-introductions or interviewer prompts leaking into the mic
  // (e.g. when the user is on laptop speakers without headphones or system audio isn't active).
  const looksLikeInterviewerSpeech =
    INTERVIEWER_SELF_INTRO_RE.test(cleanText) ||
    (!input.systemAudioActive && INTERVIEWER_PROMPT_RE.test(cleanText));

  if (looksLikeInterviewerSpeech) {
    return {
      role: "unknown",
      legacySpeaker: "them",
      confidence: "low",
      sourceChannel: "mic",
      label: "Unknown speaker (mic)",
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
