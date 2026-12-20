import type {
  AttributionConfidence,
  InterviewConversationState,
  SpeakerRole,
  UtteranceIntent,
} from "./types";

export interface ActiveQuestionSnapshot {
  id: string;
  text: string;
  speakerLabel: string;
  isFollowUp: boolean;
  detectedAt: number;
  status: "active" | "generating" | "answered" | "user-answering" | "superseded";
}

export interface UtteranceIntentAnalysis {
  intent: UtteranceIntent;
  isQuestion: boolean;
  isFiller: boolean;
  isIncomplete: boolean;
  shouldAutoAnswer: boolean;
  confidence: AttributionConfidence;
  normalizedFingerprint: string;
  reason: string;
}

const AUDIO_CHECK_RE =
  /^(?:can you hear me|hello[,!\s]+(?:can you hear|are you there|repeat again|anyone there)|are you there|testing(?:\s+one\s+two)?|can you qualify again|repeat again|say that again|could you repeat that)[?.!\s]*$/i;

const INTERVIEWER_INTRO_RE =
  /\b(?:my\s+name\s+is\s+[a-z]{2,20}(?:\s+[a-z]{2,20})?.*\b(?:ai\s+(?:recruiter|interviewer)|recruiter|interviewer)|i['’]m\s+(?:zara|zahra|[a-z]{2,20})[,\s]+(?:your\s+(?:ai\s+)?interviewer|an?\s+ai\s+(?:recruiter|interviewer)))\b/i;

const GREETING_RE =
  /^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|welcome\s+to|nice\s+to\s+meet\s+you|thank\s+you\s+for\s+joining)\b/i;

const CLOSING_RE =
  /^(?:thank you for (?:your time|speaking with me|joining today|interviewing)|that concludes our interview|we['’]ll be in touch|have a great (?:rest of your )?day|take care|bye(?:\s+bye)?|goodbye)\b/i;

const ACKNOWLEDGEMENT_RE =
  /^(?:yeah|yes|yep|no|nope|ok|okay|right|sure|absolutely|definitely|thanks|thank you|thank you very much|gracias|merci|got it|makes sense|uh huh|mm hmm|cool|alright|i see|sounds good|great|perfect|awesome|no problem|understood|experience provides useful context(?:\s+\w+)?)[.!,?\s]*$/i;

const QUESTION_STARTERS = [
  "what",
  "why",
  "how",
  "when",
  "where",
  "who",
  "which",
  "whose",
  "can you",
  "could you",
  "would you",
  "will you",
  "do you",
  "did you",
  "are you",
  "have you",
  "tell me",
  "describe",
  "explain",
  "walk me",
  "talk me through",
  "share an example",
  "share a time",
  "give me",
  "write",
  "implement",
  "design",
  "define",
  "compare",
  "what's",
  "how's",
  "i'd like to know",
  "i would like to know",
  "let me know",
  "please explain",
  "what do you think",
  "what are your thoughts",
  "any thoughts",
];

const FOLLOWUP_PREFIX_RE =
  /^(?:what about|how about|and\s+(?:how|what|why|when)|follow[- ]?up|building on that|one more thing|can you elaborate|could you go deeper|why did you choose|digging deeper|to follow up)\b/i;

const CLARIFICATION_RE =
  /^(?:could you clarify|can you clarify|just to clarify|just to confirm|did you mean|when you say)\b/i;

const INCOMPLETE_TRAILING_RE =
  /\b(?:and|or|but|because|so|with|for|to|of|in|on|about|like|whether|regarding|especially|such as|when you|if you)[,\s]*$/i;

export function normalizeQuestionFingerprint(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Classifies an utterance beyond naive `?` / word-start matching:
 * separates real questions, embedded prompt questions, clarifications & follow-ups
 * from introductions, greetings, closings, acknowledgements, audio checks, and incomplete fragments.
 */
export function analyzeUtteranceIntent(
  text: string,
  opts: {
    speakerRole?: SpeakerRole;
    attributionConfidence?: AttributionConfidence;
    allowUserManualQuestion?: boolean;
  } = {},
): UtteranceIntentAnalysis {
  const raw = text.trim();
  const normalizedFingerprint = normalizeQuestionFingerprint(raw);
  const lower = raw.toLowerCase();

  if (!raw || normalizedFingerprint.length === 0) {
    return {
      intent: "noise",
      isQuestion: false,
      isFiller: true,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "Empty utterance.",
    };
  }

  // Uncertain speaker attribution never triggers auto-answer
  const attributionUncertain =
    opts.speakerRole === "unknown" || opts.attributionConfidence === "low";

  // Own user mic speech must never be classified as an interviewer question to auto-answer
  if (opts.speakerRole === "you" && !opts.allowUserManualQuestion) {
    const isAck = ACKNOWLEDGEMENT_RE.test(raw);
    return {
      intent: isAck ? "acknowledgement" : "statement",
      isQuestion: false,
      isFiller: isAck,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "User response.",
    };
  }

  if (ACKNOWLEDGEMENT_RE.test(raw)) {
    return {
      intent: "acknowledgement",
      isQuestion: false,
      isFiller: true,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "Short acknowledgement or filler.",
    };
  }

  if (AUDIO_CHECK_RE.test(raw)) {
    return {
      intent: "audio-check",
      isQuestion: false,
      isFiller: true,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "Audio check or repeat request, not a substantive interview question.",
    };
  }

  const wordCount = normalizedFingerprint.split(" ").filter(Boolean).length;
  const hasQuestionMark = raw.includes("?");

  if (CLOSING_RE.test(raw) && !hasQuestionMark && wordCount <= 22) {
    return {
      intent: "closing",
      isQuestion: false,
      isFiller: true,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "Closing statement.",
    };
  }

  // Interviewer self-introduction without an appended substantive question
  if (INTERVIEWER_INTRO_RE.test(raw) && !hasQuestionMark && wordCount <= 28) {
    return {
      intent: "introduction",
      isQuestion: false,
      isFiller: true,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "Interviewer introduction.",
    };
  }

  // Greetings without an actual substantive question following them
  if (GREETING_RE.test(raw) && !hasQuestionMark && wordCount <= 18) {
    return {
      intent: "greeting",
      isQuestion: false,
      isFiller: true,
      isIncomplete: false,
      shouldAutoAnswer: false,
      confidence: "high",
      normalizedFingerprint,
      reason: "Greeting or pleasantry.",
    };
  }

  // Incomplete trailing fragment before interviewer finishes speaking
  if (!hasQuestionMark && INCOMPLETE_TRAILING_RE.test(raw) && wordCount <= 10) {
    return {
      intent: "incomplete",
      isQuestion: false,
      isFiller: false,
      isIncomplete: true,
      shouldAutoAnswer: false,
      confidence: "low",
      normalizedFingerprint,
      reason: "Utterance appears cut off mid-clause.",
    };
  }

  const startsWithQuestionCue = QUESTION_STARTERS.some(
    (cue) => lower.startsWith(cue + " ") || lower === cue,
  );
  // Detects framing statement followed by an actual interview prompt
  // e.g. "Experience provides useful context user. When reviewing a small code change, how do you check..."
  const containsEmbeddedPrompt =
    /\b(?:could you|can you|would you|tell me about|walk me through|how would you|how do you|what is your experience|have you worked with|explain how|describe a time|share an example)\b/i.test(
      raw,
    );
  const isFollowUp = FOLLOWUP_PREFIX_RE.test(raw);
  const isClarification = CLARIFICATION_RE.test(raw);

  if (
    hasQuestionMark ||
    startsWithQuestionCue ||
    containsEmbeddedPrompt ||
    isFollowUp ||
    isClarification
  ) {
    if (wordCount <= 2 && !startsWithQuestionCue && !isFollowUp && !isClarification) {
      return {
        intent: "acknowledgement",
        isQuestion: false,
        isFiller: true,
        isIncomplete: false,
        shouldAutoAnswer: false,
        confidence: "medium",
        normalizedFingerprint,
        reason: "Brief clarification particle, not a full interview question.",
      };
    }

    const intent: UtteranceIntent = isClarification
      ? "clarification"
      : isFollowUp
        ? "follow-up"
        : "question";
    const confidence: AttributionConfidence = attributionUncertain
      ? "low"
      : hasQuestionMark || wordCount >= 5
        ? "high"
        : "medium";

    return {
      intent,
      isQuestion: true,
      isFiller: false,
      isIncomplete: false,
      shouldAutoAnswer: !attributionUncertain && confidence !== "low",
      confidence,
      normalizedFingerprint,
      reason: isClarification
        ? "Detected clarification question."
        : isFollowUp
          ? "Detected follow-up interview question."
          : "Detected interview question or technical prompt.",
    };
  }

  return {
    intent: "statement",
    isQuestion: false,
    isFiller: false,
    isIncomplete: false,
    shouldAutoAnswer: false,
    confidence: "medium",
    normalizedFingerprint,
    reason: "Conversational statement.",
  };
}

/**
 * Derives the unified Live Interview conversation state from real audio activity,
 * transcription state, channel connectivity, active question, and answer freshness.
 * Shared across Main Window and Floating Overlay so both stay synchronized.
 */
export function deriveInterviewConversationState(input: {
  sessionActive: boolean;
  listening: boolean;
  micActive: boolean;
  systemActive: boolean;
  micEnabled: boolean;
  systemEnabled: boolean;
  micLevel: number;
  systemLevel: number;
  answering: boolean;
  hasAnswer: boolean;
  hasActiveQuestion: boolean;
  activeTranscriptions: number;
  failedSegmentCount: number;
  retryingSegmentCount: number;
  lastTranscriptRole?: SpeakerRole;
  hasAudioError?: boolean;
  answerStale?: boolean;
}): InterviewConversationState {
  if (!input.sessionActive && !input.listening) {
    return "idle";
  }

  if (
    input.listening &&
    ((input.micEnabled && !input.micActive) || (input.systemEnabled && !input.systemActive)) &&
    input.hasAudioError &&
    !input.micActive &&
    !input.systemActive
  ) {
    return "capture-disconnected";
  }

  if (input.answering) {
    return "processing-response";
  }

  if (input.listening && input.systemActive && input.systemLevel > 0.015) {
    return "interviewer-speaking";
  }

  if (input.listening && input.micActive && input.micLevel > 0.015) {
    return "user-speaking";
  }

  if (input.activeTranscriptions > 0 || input.retryingSegmentCount > 0) {
    return "processing-response";
  }

  if (input.failedSegmentCount > 0 && !input.hasAnswer) {
    return "transcription-error";
  }

  if (input.hasAnswer && !input.answerStale) {
    if (input.lastTranscriptRole === "you") {
      return "user-speaking";
    }
    return "answer-ready";
  }

  if (input.hasActiveQuestion) {
    return input.lastTranscriptRole === "interviewer" || input.answerStale
      ? "question-detected"
      : "waiting-for-response";
  }

  return "listening";
}

export function formatConversationStateLabel(state: InterviewConversationState): string {
  switch (state) {
    case "listening":
      return "Listening";
    case "interviewer-speaking":
      return "Interviewer speaking";
    case "question-detected":
      return "Question detected";
    case "waiting-for-response":
      return "Waiting for your response";
    case "user-speaking":
      return "You speaking";
    case "processing-response":
      return "Processing…";
    case "answer-ready":
      return "Answer ready";
    case "transcription-error":
      return "Transcription issue";
    case "capture-disconnected":
      return "Audio disconnected";
    default:
      return "Ready";
  }
}
