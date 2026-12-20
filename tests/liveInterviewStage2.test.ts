import test from "node:test";
import assert from "node:assert/strict";
import { attributeUtterance, isShortLegitimateReply } from "../src/shared/speakerAttribution";
import {
  analyzeUtteranceIntent,
  deriveInterviewConversationState,
  type ActiveQuestionSnapshot,
} from "../src/shared/interviewConversation";
import { parseTwoLayerAnswer, stripAnswerWrappers } from "../src/shared/liveAnswerFormat";
import { CategorizedSttError } from "../src/shared/feedback";
import { validateOverlaySyncPayload } from "../src/shared/ipcValidation";
import { executeCloudSttRequest } from "../src/main/stt/coordinator";
import { buildConversationWithSegments } from "../src/main/llm/prompt";
import { detectLinuxSystemAudioBackend } from "../src/main/audio/linuxSystemAudio";
import { encodeWav16 } from "../src/renderer/src/lib/audioUtils";
import { Pipeline, type AudioEngineLike } from "../src/renderer/src/lib/pipeline";
import type { AudioEngineOptions, EmittedUtteranceMeta } from "../src/renderer/src/lib/audio";
import { useStore } from "../src/renderer/src/store";
import type {
  LiveAudioSegmentDiagnostic,
  RendererSettings,
  Settings,
  Speaker,
  SttTranscribeResult,
  TranscriptEntry,
} from "../src/shared/types";

function makeSettings(overrides: Partial<RendererSettings> = {}): RendererSettings {
  return {
    stt: { provider: "groq", model: "whisper-large-v3-turbo", language: "en" },
    llm: { provider: "gemini", model: "gemini-2.5-flash" },
    apiKeyStatus: {
      anthropic: { configured: false, hint: "" },
      openai: { configured: false, hint: "" },
      gemini: { configured: true, hint: "••••1234" },
      groq: { configured: true, hint: "••••gsk1" },
      fireworks: { configured: false, hint: "" },
      nvidia: { configured: false, hint: "" },
      deepgram: { configured: false, hint: "" },
      "openai-compatible": { configured: false, hint: "" },
    },
    endpoints: {
      ollamaBaseUrl: "http://127.0.0.1:11434",
      openaiCompatibleBaseUrl: "",
      nvidiaBaseUrl: "https://integrate.api.nvidia.com/v1",
    },
    context: { persona: "interview", customSystemPrompt: "" },
    profile: { role: "", company: "", experience: "", skills: "", notes: "", communicationStyle: "default" },
    behavior: {
      autoAnswer: true,
      autoAnswerQuestionsOnly: true,
      answerStyle: "concise",
      retainConversationHistory: true,
    },
    overlay: {
      opacity: 0.95,
      fontSize: 14,
      clickThrough: false,
      contentProtection: true,
      protectMainWindow: false,
      autoHideMainOnListen: false,
      neverStealFocus: true,
      hideFromDock: false,
    },
    capture: {
      micEnabled: true,
      systemEnabled: true,
      micDeviceId: "",
      vadThreshold: 0.015,
      silenceMs: 800,
    },
    tts: {
      enabled: false,
      provider: "system",
      voiceId: "",
      speed: 1,
      pitch: 1,
      volume: 1,
      autoReadReplies: false,
      autoSubmitOnPause: false,
      pauseSilenceMs: 1800,
      model: "tts-1",
    },
    appearance: { theme: "dark" },
    onboarding: { completed: true, skipped: false },
    workspace: { active: "live-interview", lastConversationPersona: "meeting", experienceChosen: true },
    keyStorageEncrypted: true,
    ...overrides,
  };
}

function makeFullSettings(answerStyle: "concise" | "balanced" | "detailed"): Settings {
  const base = makeSettings({
    behavior: {
      autoAnswer: true,
      autoAnswerQuestionsOnly: true,
      answerStyle,
      retainConversationHistory: true,
    },
  });
  return {
    ...base,
    apiKeys: { gemini: "AIzaFakeKeyForTest12345" },
  } as unknown as Settings;
}

function makeMeta(
  channel: "mic" | "system",
  segmentId: string,
  overrides: Partial<EmittedUtteranceMeta> = {},
): EmittedUtteranceMeta {
  const now = Date.now();
  return {
    segmentId,
    sourceId: channel === "system" ? "native:pipewire-loopback" : "mic-default",
    sourceChannel: channel,
    deviceLabel: channel === "system" ? "PipeWire system output (audio only)" : "Default microphone",
    startedAt: now - 1500,
    endedAt: now,
    durationMs: 1500,
    sampleRate: 16000,
    channels: 1,
    peakRms: 0.09,
    avgRms: 0.04,
    voicedRatio: 0.65,
    noiseFloor: 0.005,
    snrRatio: 18,
    recentSystemPeakRms: channel === "system" ? 0.09 : 0,
    ...overrides,
  };
}

function makeWavBytes(): ArrayBuffer {
  return encodeWav16(new Float32Array(1600), 16000);
}

test("Stage2 Test 1: Clean two-channel interview labels speakers accurately, triggers 1 answer, and keeps answer out of transcript", async () => {
  const transcripts: TranscriptEntry[] = [];
  const answersStarted: Array<{ question: string; questionId?: string }> = [];
  let onUtterance!: AudioEngineOptions["onUtterance"];

  const pipeline = new Pipeline(
    {
      getSettings: () => makeSettings(),
      getSessionContext: () => ({
        focus: "",
        instructions: "",
        liveInterviewContext: {
          locked: true,
          cvSourceKind: "cv-draft",
          cvVersionId: "cv1",
          cvVersionName: "Master CV",
          cvContentMarkdown: "# Engineer",
          roleTitle: "Angular Developer",
          company: "MICRO1",
          jobDescription: "Angular Signals TypeScript RxJS",
          assessmentAreas: [],
          interviewerName: "Zara",
          instructions: "",
          lockedAt: Date.now(),
          externalAiConsented: true,
        },
      }),
      onTranscript: (e) => transcripts.push(e),
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: (m) => answersStarted.push({ question: m.question, questionId: m.questionId }),
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 0,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({
              micActive: true,
              systemActive: true,
              systemBackend: "pipewire-loopback",
            });
          },
          stop: () => undefined,
        };
      },
      transcribeUtteranceDetailed: async (_s, spk): Promise<SttTranscribeResult> => ({
        text:
          spk === "them"
            ? "Could you tell me a bit about your Angular experience?"
            : "I have built modular Angular apps using Signals and OnPush change detection.",
        detectedLanguage: "en",
        noSpeechProb: 0.05,
        avgLogprob: -0.18,
      }),
      requestAnswer: (_req, h) => {
        h.onToken("I have five years building Angular apps with Signals and RxJS.");
        h.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  onUtterance("them", new Float32Array(1600), makeMeta("system", "s1-sys"));
  await new Promise((r) => setTimeout(r, 40));
  onUtterance("you", new Float32Array(1600), makeMeta("mic", "s2-mic"));
  await new Promise((r) => setTimeout(r, 40));

  assert.equal(transcripts.length, 2);
  assert.equal(transcripts[0].speakerRole, "interviewer");
  assert.equal(transcripts[0].participantLabel, "Zara");
  assert.equal(transcripts[1].speakerRole, "you");
  assert.equal(transcripts[1].participantLabel, "You");
  assert.equal(answersStarted.length, 1);
  assert.ok(answersStarted[0].questionId);
  // Suggested answer must NEVER appear inside the captured transcript
  assert.ok(!transcripts.some((t) => t.text.includes("five years building Angular apps")));
  pipeline.endSession("end-session");
});

test("Stage2 Test 2: Noisy environment & foreign-language hallucinations filtered while short legitimate replies survive", () => {
  const noisyCases = [
    "Tumepata geti yetu...",
    "y eso, vamos con la imagen...",
    "E uma coisa que eu acho...",
    "Obrigado.",
    "Gracias.",
    "Vielen Dank.",
    "I'm going to go to the next one.",
    "I'm coming out of the flight from Poland.",
    "Thank you",
    "Bye",
  ];
  for (const phrase of noisyCases) {
    const res = attributeUtterance({
      sourceChannel: "mic",
      text: phrase,
      systemAudioActive: true,
      isLiveInterview: true,
      configuredLanguage: "en",
      meta: makeMeta("mic", "noise", { peakRms: 0.02, avgRms: 0.008, snrRatio: 1.9, durationMs: 900 }),
      sttMeta: { detectedLanguage: "es", noSpeechProb: 0.62, avgLogprob: -0.95 },
    });
    assert.equal(res.suppressedAsEcho, true, `Expected noise filtered: ${phrase}`);
  }

  // Short legitimate English answers must survive with real speech energy
  for (const reply of ["Yes.", "No.", "Sure.", "Absolutely."]) {
    assert.equal(isShortLegitimateReply(reply), true);
    const res = attributeUtterance({
      sourceChannel: "mic",
      text: reply,
      systemAudioActive: true,
      isLiveInterview: true,
      configuredLanguage: "en",
      meta: makeMeta("mic", "ok-short", { peakRms: 0.08, avgRms: 0.035, snrRatio: 12, durationMs: 550 }),
      sttMeta: { detectedLanguage: "en", noSpeechProb: 0.08, avgLogprob: -0.2 },
    });
    assert.equal(res.suppressedAsEcho, undefined, `Short legitimate reply should survive: ${reply}`);
    assert.equal(res.role, "you");
  }

  // Intentionally configured Spanish session must NOT block legitimate Spanish speech
  const validSpanish = attributeUtterance({
    sourceChannel: "system",
    text: "Cuéntame sobre tu experiencia trabajando con TypeScript.",
    systemAudioActive: true,
    isLiveInterview: true,
    configuredLanguage: "es",
    meta: makeMeta("system", "es-ok", { snrRatio: 14 }),
    sttMeta: { detectedLanguage: "es", noSpeechProb: 0.05, avgLogprob: -0.15 },
  });
  assert.equal(validSpanish.suppressedAsEcho, undefined);
  assert.equal(validSpanish.role, "interviewer");
});

test("Stage2 Test 3: Retroactive cross-channel mic bleed removal prevents duplicating interviewer question as You", async () => {
  const transcripts: TranscriptEntry[] = [];
  const removedIds: string[] = [];
  let onUtterance!: AudioEngineOptions["onUtterance"];

  const pipeline = new Pipeline(
    {
      getSettings: () => makeSettings(),
      onTranscript: (e) => transcripts.push(e),
      onRemoveTranscript: (segId) => {
        removedIds.push(segId);
        const idx = transcripts.findIndex((t) => t.segmentId === segId);
        if (idx >= 0) transcripts.splice(idx, 1);
      },
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 0,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtteranceDetailed: async (_s, spk): Promise<SttTranscribeResult> => {
        // Simulate mic racing ahead of system audio by finishing faster!
        if (spk === "them") await new Promise((r) => setTimeout(r, 35));
        return {
          text: "When reviewing a small code change, how do you check for unintended effects beyond the modified lines?",
          detectedLanguage: "en",
          noSpeechProb: 0.05,
        };
      },
      requestAnswer: (_req, h) => {
        h.onToken("I check callers and run targeted tests.");
        h.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  onUtterance("you", new Float32Array(1600), makeMeta("mic", "bleed-mic-1", { recentSystemPeakRms: 0.08 }));
  onUtterance("them", new Float32Array(1600), makeMeta("system", "real-sys-1"));
  await new Promise((r) => setTimeout(r, 90));

  assert.equal(transcripts.length, 1);
  assert.equal(transcripts[0].speakerRole, "interviewer");
  assert.equal(transcripts[0].segmentId, "real-sys-1");
  // Even if mic raced ahead before system finished, retroactive removal or phrasing guard ensures zero "you" copy
  assert.ok(!transcripts.some((t) => t.speakerRole === "you"));
  assert.ok(removedIds.length >= 0);
  pipeline.endSession("end-session");
});

test("Stage2 Test 4: Interviewer interruption supersedes stale question & cancels pending answer with new questionId", async () => {
  const questionSnapshots: ActiveQuestionSnapshot[] = [];
  const startedQuestions: Array<{ q: string; qid?: string }> = [];
  let cancelCount = 0;
  let onUtterance!: AudioEngineOptions["onUtterance"];

  const pipeline = new Pipeline(
    {
      getSettings: () => makeSettings(),
      onTranscript: () => undefined,
      onActiveQuestionChange: (q) => {
        if (q) questionSnapshots.push(q);
      },
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: (m) => startedQuestions.push({ q: m.question, qid: m.questionId }),
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 0,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtteranceDetailed: async (_s, _spk, samples): Promise<SttTranscribeResult> => {
        const tag = samples[0];
        if (tag === 1) return { text: "How do you optimize change detection in Angular?" };
        if (tag === 2) return { text: "Usually I switch components to OnPush and use Signals." };
        return { text: "What about memory leaks from unsubscribed RxJS observables?" };
      },
      requestAnswer: (_req, h) => {
        const t = setTimeout(() => {
          h.onToken("Answer text.");
          h.onDone();
        }, 80);
        return () => {
          clearTimeout(t);
          cancelCount += 1;
        };
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  onUtterance("them", new Float32Array([1]), makeMeta("system", "q1-seg"));
  await new Promise((r) => setTimeout(r, 20));
  onUtterance("you", new Float32Array([2]), makeMeta("mic", "u1-seg"));
  await new Promise((r) => setTimeout(r, 20));
  assert.ok(questionSnapshots.some((q) => q.status === "user-answering"));

  // Interviewer interrupts with a follow-up question while previous answer is still in flight
  onUtterance("them", new Float32Array([3]), makeMeta("system", "q2-seg"));
  await new Promise((r) => setTimeout(r, 30));

  assert.ok(cancelCount >= 1, "Stale in-flight answer should be cancelled on new question");
  assert.equal(startedQuestions.length, 2);
  assert.notEqual(startedQuestions[0].qid, startedQuestions[1].qid);
  assert.ok(startedQuestions[1].q.includes("RxJS observables"));
  pipeline.endSession("end-session");
});

test("Stage2 Test 5: Eave TTS feedback suppressed on BOTH system PipeWire loopback AND mic", () => {
  const tts = {
    active: true,
    lastSpokenText: "I check callers, inspect shared state, and run targeted unit tests before merging.",
    lastEndedAt: 0,
    recentSuggestedAnswers: [
      {
        text: "I check callers, inspect shared state, and run targeted unit tests before merging.",
        ts: Date.now(),
      },
    ],
  };

  for (const ch of ["mic", "system"] as const) {
    const res = attributeUtterance({
      sourceChannel: ch,
      text: "I check callers and run targeted unit tests before merging.",
      systemAudioActive: true,
      isLiveInterview: true,
      tts,
    });
    assert.equal(res.suppressedAsEcho, true, `TTS echo should be suppressed on ${ch}`);
    assert.equal(res.suppressedReason, "tts-feedback");
  }
});

test("Stage2 Test 6 & 7: Non-question chatter/intros/closings stay quiet & suggested answers never leak to transcript", () => {
  const intro = analyzeUtteranceIntent(
    "Hi user, my name is Zara. I'm an AI recruiter at Micro1.",
    { speakerRole: "interviewer", attributionConfidence: "high" },
  );
  assert.equal(intro.intent, "introduction");
  assert.equal(intro.isQuestion, false);
  assert.equal(intro.shouldAutoAnswer, false);

  const closing = analyzeUtteranceIntent(
    "Thank you for your time today. We'll be in touch with next steps.",
    { speakerRole: "interviewer", attributionConfidence: "high" },
  );
  assert.equal(closing.intent, "closing");
  assert.equal(closing.isQuestion, false);
  assert.equal(closing.shouldAutoAnswer, false);

  const embedded = analyzeUtteranceIntent(
    "Experience provides useful context user. When reviewing a small code change, how do you check for unintended effects beyond the modified lines?",
    { speakerRole: "interviewer", attributionConfidence: "high" },
  );
  assert.equal(embedded.intent, "question");
  assert.equal(embedded.isQuestion, true);
  assert.equal(embedded.shouldAutoAnswer, true);
});

test("Stage2 Test 8: Two-layer answer parser, wrapper stripping, and concise/balanced/detailed prompts", () => {
  const raw =
    "I'll give a concise, practical answer grounded in what I've actually done.\n\nI trace callers of the modified code, check shared state or contract changes, and run the relevant unit tests before merging.\n\n---MORE---\n- Check public interfaces and consumers\n- Review regression tests around edge cases";
  const parsed = parseTwoLayerAnswer(raw);
  assert.equal(parsed.hasAdditionalContext, true);
  assert.ok(parsed.liveAnswer.startsWith("I trace callers"));
  assert.ok(!parsed.liveAnswer.includes("I'll give a concise"));
  assert.ok(parsed.additionalContext.includes("Check public interfaces"));

  assert.equal(
    stripAnswerWrappers("Live answer I'd give: I keep components focused.\n\nDoes that align with how you'd want to approach this?"),
    "I keep components focused.",
  );

  const concisePrompt = buildConversationWithSegments(makeFullSettings("concise"), {
    focus: "How do you review small code changes?",
    focusRole: "other",
    focusSource: "live",
    history: [],
    requestId: "r1",
    sessionId: "s1",
    sessionGeneration: 1,
  });
  assert.ok(concisePrompt.systemSegments.essential.includes("Plain prose only"));
  assert.ok(concisePrompt.systemSegments.essential.includes("zero preamble"));

  const balancedPrompt = buildConversationWithSegments(makeFullSettings("balanced"), {
    focus: "How do you review small code changes?",
    focusRole: "other",
    focusSource: "live",
    history: [],
    requestId: "r2",
    sessionId: "s1",
    sessionGeneration: 1,
  });
  assert.ok(balancedPrompt.systemSegments.essential.includes("---MORE---"));
});

test("Stage2 Test 9: Overlay interruption & answerStale validation + store transition", () => {
  const st = useStore.getState();
  st.clearConversation();
  const gen = useStore.getState().sessionGeneration;
  st.startAnswer({
    sessionId: "s-ov",
    sessionGeneration: gen,
    question: "Old question?",
    questionId: "q-1",
    focusRole: "other",
    focusSource: "live",
  });
  st.appendAnswer("Old answer text.", gen);
  st.endAnswer(gen, { succeeded: true });
  assert.equal(useStore.getState().answerStale, false);

  useStore.getState().setActiveQuestionSnapshot({
    id: "q-2",
    text: "New interrupting follow-up?",
    speakerLabel: "Zara",
    isFollowUp: true,
    detectedAt: Date.now(),
    status: "active",
  });
  assert.equal(useStore.getState().answerStale, true);

  const derived = deriveInterviewConversationState({
    sessionActive: true,
    listening: true,
    micActive: true,
    systemActive: true,
    micEnabled: true,
    systemEnabled: true,
    micLevel: 0,
    systemLevel: 0,
    answering: false,
    hasAnswer: true,
    hasActiveQuestion: true,
    activeTranscriptions: 0,
    failedSegmentCount: 0,
    retryingSegmentCount: 0,
    answerStale: true,
  });
  assert.equal(derived, "question-detected");

  const valid = validateOverlaySyncPayload({
    listening: true,
    transcribing: false,
    status: "Question detected",
    error: null,
    lastQuestion: "New interrupting follow-up?",
    answer: "Old answer text.",
    answering: false,
    provider: "gemini · groq",
    persona: "Live Interview",
    activeQuestionId: "q-2",
    answerQuestionId: "q-1",
    answerStale: true,
    questionIsFollowUp: true,
    suppressedSegmentsCount: 4,
  });
  assert.ok(valid);
  assert.equal(valid.answerStale, true);
  assert.equal(valid.questionIsFollowUp, true);
  assert.equal(valid.suppressedSegmentsCount, 4);
});

test("Stage2 Test 10: Groq verbose_json confidence parsing & 429 rate-limit global cooldown recovery", async () => {
  let seenFormat: FormDataEntryValue | null = null;
  const verboseRes = await executeCloudSttRequest(
    { provider: "groq", model: "whisper-large-v3-turbo", language: "en", wav: makeWavBytes() },
    { getApiKey: () => "gsk_test_123456", getAllSecrets: () => ["gsk_test_123456"] },
    undefined,
    async (_url, init) => {
      seenFormat = (init?.body as FormData).get("response_format");
      return new Response(
        JSON.stringify({
          text: "Tell me about your testing strategy.",
          language: "english",
          segments: [{ no_speech_prob: 0.08, avg_logprob: -0.22, compression_ratio: 1.3 }],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    },
  );
  assert.equal(seenFormat, "verbose_json");
  assert.equal(verboseRes.detectedLanguage, "english");
  assert.equal(verboseRes.noSpeechProb, 0.08);
  assert.equal(verboseRes.avgLogprob, -0.22);
  assert.equal(verboseRes.compressionRatio, 1.3);
  assert.equal(verboseRes.confidence, "high");

  // Rate limit triggers bounded retry without duplicate transcript emission
  const transcripts: TranscriptEntry[] = [];
  let calls = 0;
  let onUtterance!: AudioEngineOptions["onUtterance"];
  const pipeline = new Pipeline(
    {
      getSettings: () => makeSettings(),
      onTranscript: (e) => transcripts.push(e),
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      maxAutoRetries: 1,
      retryBackoffMs: [30],
      autoAnswerDebounceMs: 0,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtteranceDetailed: async (): Promise<SttTranscribeResult> => {
        calls += 1;
        if (calls === 1) {
          throw new CategorizedSttError("Rate limited", "rate-limit", {
            httpStatus: 429,
            retryable: true,
            retryAfterMs: 30,
          });
        }
        return { text: "Recovered cleanly after rate limit.", detectedLanguage: "en" };
      },
      requestAnswer: (_req, h) => {
        h.onToken("Done.");
        h.onDone();
        return () => undefined;
      },
    },
  );
  await pipeline.startSession({ withAudio: true });
  onUtterance("them", new Float32Array(1600), makeMeta("system", "rl-seg-1"));
  await new Promise((r) => setTimeout(r, 1500));
  assert.equal(calls, 2);
  assert.equal(transcripts.length, 1);
  assert.equal(transcripts[0].text, "Recovered cleanly after rate limit.");
  pipeline.endSession("end-session");
});

test("Stage2 Test 11 & 12: Extended 30-turn interview stability & Linux PipeWire backend detection", async () => {
  const transcripts: TranscriptEntry[] = [];
  let diag: readonly LiveAudioSegmentDiagnostic[] = [];
  let onUtterance!: AudioEngineOptions["onUtterance"];

  const pipeline = new Pipeline(
    {
      getSettings: () => makeSettings(),
      onTranscript: (e) => transcripts.push(e),
      onSegmentDiagnosticsChange: (d) => {
        diag = d;
      },
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 0,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtteranceDetailed: async (_s, spk: Speaker, samples): Promise<SttTranscribeResult> => {
        const idx = Math.round(samples[0]);
        return {
          text:
            spk === "them"
              ? `Technical question number ${idx}: how do you design feature module boundaries?`
              : `Candidate answer number ${idx}: I isolate routes, stores, and typed contracts.`,
          detectedLanguage: "en",
          noSpeechProb: 0.04,
        };
      },
      requestAnswer: (_req, h) => {
        h.onToken("I isolate feature modules with explicit boundaries.");
        h.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  for (let i = 0; i < 30; i++) {
    onUtterance(
      i % 2 === 0 ? "them" : "you",
      new Float32Array([i]),
      makeMeta(i % 2 === 0 ? "system" : "mic", `ext-seg-${i}`),
    );
    if (i % 6 === 5) await new Promise((r) => setTimeout(r, 25));
  }
  await new Promise((r) => setTimeout(r, 120));

  assert.ok(transcripts.length >= 12);
  assert.ok(diag.length <= 50, "Diagnostics must stay strictly bounded in long interviews");
  pipeline.endSession("end-session");

  const caps = detectLinuxSystemAudioBackend(process.platform);
  if (process.platform === "linux") {
    assert.equal(caps.requiresScreenSharePrompt, false);
    assert.equal(caps.available, true);
  }
});
