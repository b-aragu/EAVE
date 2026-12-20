export const LIVE_ANSWER_MORE_DELIMITER = "---MORE---";

export interface ParsedTwoLayerAnswer {
  /** Direct, speakable live answer shown first in both main window and overlay. */
  liveAnswer: string;
  /** Optional supporting details / deeper technical notes shown only when expanded. */
  additionalContext: string;
  hasAdditionalContext: boolean;
}

const OPENER_WRAPPER_PATTERNS: RegExp[] = [
  /^(?:i['’]ll\s+give\s+(?:you\s+)?a\s+(?:concise|brief|short|practical|direct|quick)(?:,\s*practical)?\s+(?:answer|response)[^.\n]*[.:]\s*)+/i,
  /^(?:here(?:'s|\s+is)\s+(?:a\s+)?(?:concise|brief|short|natural|direct|practical|suggested|live)\s+(?:answer|response)(?:\s+you\s+can\s+(?:give|say)|(?:\s+i['’]d\s+give))?[.:]\s*)+/i,
  /^(?:live\s+answer(?:\s+i['’]d\s+give)?\s*[:-]\s*)+/i,
  /^(?:sure[,!]?\s+here['’]s\s+how\s+i['’]d\s+answer\s+(?:that|this)[^.\n]*[.:]\s*)+/i,
  /^(?:suggested\s+(?:live\s+)?answer\s*[:-]\s*)+/i,
];

const MORE_DELIMITER_RE =
  /(?:^|\n)[ \t]*(?:---+\s*MORE\s*---+|<!--\s*MORE_CONTEXT\s*-->|\*{0,2}Additional\s+context\s*:?\*{0,2}|\*{0,2}Supporting\s+details\s*:?\*{0,2})[ \t]*(?:\n|$)/i;

const TRAILING_INTERVIEWER_QUESTION_RE =
  /\n\n+(?:does\s+that\s+(?:align|make\s+sense|sound\s+good|answer\s+your\s+question)|would\s+you\s+like\s+me\s+to\s+(?:go\s+deeper|elaborate|expand)|is\s+there\s+a\s+specific\s+area\s+you['’]d\s+like)[^?]*\?\s*$/i;

/**
 * Strips robotic assistant framing wrappers (e.g. "I'll give a concise, practical answer...",
 * "Live answer I'd give:") while preserving natural first-person spoken responses untouched.
 */
export function stripAnswerWrappers(raw: string): string {
  let text = raw.trim();
  if (!text) return "";
  for (const re of OPENER_WRAPPER_PATTERNS) {
    text = text.replace(re, "").trimStart();
  }
  text = text.replace(TRAILING_INTERVIEWER_QUESTION_RE, "").trimEnd();
  return text;
}

/**
 * Splits a two-layer live interview response into:
 * 1) `liveAnswer`: concise, speakable response shown prominently by default.
 * 2) `additionalContext`: optional deeper notes behind a collapsible toggle.
 */
export function parseTwoLayerAnswer(raw: string): ParsedTwoLayerAnswer {
  const cleaned = (raw ?? "").trim();
  if (!cleaned) {
    return { liveAnswer: "", additionalContext: "", hasAdditionalContext: false };
  }

  const match = MORE_DELIMITER_RE.exec(cleaned);
  if (!match || match.index === undefined) {
    const live = stripAnswerWrappers(cleaned);
    return {
      liveAnswer: live,
      additionalContext: "",
      hasAdditionalContext: false,
    };
  }

  const head = stripAnswerWrappers(cleaned.slice(0, match.index));
  const tail = cleaned.slice(match.index + match[0].length).trim();

  if (!head) {
    return {
      liveAnswer: stripAnswerWrappers(tail),
      additionalContext: "",
      hasAdditionalContext: false,
    };
  }

  return {
    liveAnswer: head,
    additionalContext: tail,
    hasAdditionalContext: tail.length > 0,
  };
}
