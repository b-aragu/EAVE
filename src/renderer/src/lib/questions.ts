import { analyzeUtteranceIntent } from "../../../shared/interviewConversation";

/**
 * Classifies whether a live utterance is a question or technical prompt worth answering.
 * Delegates to the shared conversation intent analyzer so greetings, audio checks,
 * short fillers, and incomplete fragments don't spam answer generation.
 */
export function looksLikeQuestion(text: string): boolean {
  const analysis = analyzeUtteranceIntent(text);
  return analysis.isQuestion;
}
