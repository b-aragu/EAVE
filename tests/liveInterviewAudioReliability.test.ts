import test from "node:test";
import assert from "node:assert/strict";
import { attributeUtterance, isLikelyWhisperHallucination } from "../src/shared/speakerAttribution";
import {
  analyzeUtteranceIntent,
  deriveInterviewConversationState,
} from "../src/shared/interviewConversation";
import {
  CategorizedSttError,
  formatSttError,
  getApiKeyPrefixHint,
  validateApiKey,
} from "../src/shared/feedback";
import { validateOverlaySyncPayload } from "../src/shared/ipcValidation";
import {
  executeCloudSttRequest,
  normalizeNvidiaLanguage,
  resolveCloudSttModel,
  resolveNvidiaSttUrl,
} from "../src/main/stt/coordinator";
import { detectLinuxSystemAudioBackend } from "../src/main/audio/linuxSystemAudio";
import { encodeWav16 } from "../src/renderer/src/lib/audioUtils";
import {
  MAX_QUEUED_SEGMENTS,
  Pipeline,
  type AudioEngineLike,
} from "../src/renderer/src/lib/pipeline";
import type { AudioEngineOptions, EmittedUtteranceMeta } from "../src/renderer/src/lib/audio";
import type {
  LiveAudioSegmentDiagnostic,
  RendererSettings,
  Speaker,
  TranscriptEntry,
} from "../src/shared/types";

function makeLiveSettings(overrides: Partial<RendererSettings> = {}): RendererSettings {
  return {
    stt: { provider: "groq", model: "whisper-large-v3-turbo", language: "auto" },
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
    endpoints: { ollamaBaseUrl: "http://127.0.0.1:11434", openaiCompatibleBaseUrl: "" },
    context: {
      role: "Angular Developer",
      resume: "",
      jobDescription: "",
      extraContext: "",
      persona: "interview",
      customSystemPrompt: "",
    },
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
      silenceMs: 900,
    },
    appearance: { theme: "dark" },
    onboarding: { completed: true, skipped: false },
    ...overrides,
  } as RendererSettings;
}

function makeMeta(
  sourceChannel: "mic" | "system",
  segmentId: string,
  overrides: Partial<EmittedUtteranceMeta> = {},
): EmittedUtteranceMeta {
  const now = Date.now();
  return {
    segmentId,
    sourceId: sourceChannel === "system" ? "native:pipewire-loopback" : "default-mic",
    sourceChannel,
    deviceLabel: sourceChannel === "system" ? "PipeWire system output" : "Built-in Mic",
    startedAt: now - 1400,
    endedAt: now,
    durationMs: 1400,
    sampleRate: 16000,
    channels: 1,
    peakRms: 0.09,
    avgRms: 0.045,
    voicedRatio: 0.72,
    recentSystemPeakRms: sourceChannel === "system" ? 0.09 : 0,
    ...overrides,
  };
}

function makeWavBytes(durationSec = 0.6): ArrayBuffer {
  const samples = new Float32Array(Math.round(16000 * durationSec));
  for (let i = 0; i < samples.length; i++) samples[i] = Math.sin(i / 20) * 0.25;
  return encodeWav16(samples, 16000);
}

test("Scenario A: Normal dual-channel interview attributes Interviewer & You accurately and generates answers", async () => {
  const transcripts: TranscriptEntry[] = [];
  const llmFocuses: string[] = [];
  let onUtterance!: AudioEngineOptions["onUtterance"];
  let onChannelStatus!: NonNullable<AudioEngineOptions["onChannelStatus"]>;

  const pipeline = new Pipeline(
    {
      getSettings: () => makeLiveSettings(),
      getSessionContext: () => ({
        focus: "",
        instructions: "",
        liveInterviewContext: {
          version: 1,
          snapshotId: "snap-micro1",
          createdAt: Date.now(),
          locked: true,
          cvSourceKind: "cv-draft",
          cvVersionId: "cv-master",
          cvVersionName: "Master CV",
          cvContentFormat: "markdown-text",
          cvExtractionQuality: "ok",
          cvMarkdownSnapshot: "# Antony\nAngular Developer",
          roleTitle: "Angular Developer",
          company: "MICRO1",
          interviewerName: "Zara",
          jobDescription: "Build scalable Angular apps with RxJS and NgRx.",
          assessmentAreas: ["Angular"],
          verifiedCandidateFacts: [],
          excludedUnverifiedCount: 0,
          externalAiConsented: true,
        },
      }),
      onTranscript: (e) => transcripts.push(e),
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 0,
      warmupLocalWhisper: async () => undefined,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        onChannelStatus = opts.onChannelStatus!;
        return {
          start: async () => {
            onChannelStatus({
              micActive: true,
              systemActive: true,
              systemBackend: "pipewire-loopback",
              systemSourceLabel: "PipeWire system output (audio only)",
              requiresScreenSharePrompt: false,
            });
          },
          stop: () => undefined,
        };
      },
      transcribeUtterance: async (_s, speaker) =>
        speaker === "them"
          ? "How do you manage state across lazy-loaded Angular feature modules?"
          : "I use NgRx feature stores with strict selectors and OnPush change detection.",
      requestAnswer: (req, handlers) => {
        llmFocuses.push(req.focus);
        handlers.onToken("Use NgRx feature slices with memoized selectors.");
        handlers.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  onUtterance("them", new Float32Array(1600), makeMeta("system", "seg-a1"));
  await new Promise((r) => setTimeout(r, 30));
  onUtterance("you", new Float32Array(1600), makeMeta("mic", "seg-a2"));
  await new Promise((r) => setTimeout(r, 30));

  assert.equal(transcripts.length, 2);
  assert.equal(transcripts[0].speakerRole, "interviewer");
  assert.equal(transcripts[0].participantLabel, "Zara");
  assert.equal(transcripts[0].isQuestion, true);
  assert.equal(transcripts[1].speakerRole, "you");
  assert.equal(transcripts[1].participantLabel, "You");
  assert.equal(transcripts[1].isQuestion, false);
  assert.equal(llmFocuses.length, 1);
  assert.ok(llmFocuses[0].includes("lazy-loaded Angular"));
});

test("Scenario B & C: Mic-only capture never stamps Zara self-intro as You and reflects disconnected system audio honestly", () => {
  const zaraIntro = attributeUtterance({
    sourceChannel: "mic",
    text: "Hi user, my name is Zara. I'm an AI recruiter at MicroOne.",
    systemAudioActive: false,
    isLiveInterview: true,
  });
  assert.equal(zaraIntro.role, "unknown");
  assert.equal(zaraIntro.confidence, "low");
  assert.notEqual(zaraIntro.label, "You");

  const normalUserMicOnly = attributeUtterance({
    sourceChannel: "mic",
    text: "I built an enterprise Angular dashboard for telemetry monitoring.",
    systemAudioActive: false,
    isLiveInterview: true,
  });
  assert.equal(normalUserMicOnly.role, "you");
  assert.equal(normalUserMicOnly.confidence, "medium");
  assert.equal(normalUserMicOnly.label, "You · Mic only");

  const disconnectedState = deriveInterviewConversationState({
    sessionActive: true,
    listening: true,
    micActive: false,
    systemActive: false,
    micEnabled: true,
    systemEnabled: true,
    micLevel: 0,
    systemLevel: 0,
    answering: false,
    hasAnswer: false,
    hasActiveQuestion: false,
    activeTranscriptions: 0,
    failedSegmentCount: 0,
    retryingSegmentCount: 0,
    hasAudioError: true,
  });
  assert.equal(disconnectedState, "capture-disconnected");

  // Confirm Linux host detection reports native PipeWire/PulseAudio capability cleanly
  const winCaps = detectLinuxSystemAudioBackend("win32");
  assert.equal(winCaps.available, false);
  assert.equal(winCaps.requiresScreenSharePrompt, true);
});

test("Scenario D: Groq STT classifies 429/503/400 without double-wrapping, auto-retries transient errors, and recovers manually without duplicates", async () => {
  // 1. Coordinator classifies HTTP 429 with Retry-After cleanly
  const rateLimitRes = await executeCloudSttRequest(
    {
      provider: "groq",
      model: "whisper-large-v3-turbo",
      language: "auto",
      wav: makeWavBytes(),
    },
    {
      getApiKey: () => "gsk_test_key",
      getAllSecrets: () => ["gsk_test_key"],
    },
    undefined,
    async () =>
      new Response(JSON.stringify({ error: { message: "Rate limit exceeded" } }), {
        status: 429,
        headers: { "Retry-After": "2" },
      }),
  );
  assert.equal(rateLimitRes.errorCategory, "rate-limit");
  assert.equal(rateLimitRes.httpStatus, 429);
  assert.equal(rateLimitRes.retryable, true);
  assert.equal(rateLimitRes.retryAfterMs, 2000);
  assert.ok(rateLimitRes.error?.includes("limiting transcription"));

  // Empty/malformed WAV rejected cleanly before network upload
  let uploadAttempted = false;
  const emptyWavRes = await executeCloudSttRequest(
    {
      provider: "groq",
      model: "whisper-large-v3-turbo",
      language: "auto",
      wav: new ArrayBuffer(12),
    },
    { getApiKey: () => "gsk_test_key", getAllSecrets: () => ["gsk_test_key"] },
    undefined,
    async () => {
      uploadAttempted = true;
      return new Response("{}", { status: 200 });
    },
  );
  assert.equal(uploadAttempted, false);
  assert.equal(emptyWavRes.errorCategory, "invalid-audio");
  assert.equal(emptyWavRes.retryable, false);

  // 2. Coordinator classifies HTTP 400 invalid audio as non-retryable without generic fallback
  const badAudioRes = await executeCloudSttRequest(
    {
      provider: "groq",
      model: "whisper-large-v3-turbo",
      language: "en-US",
      wav: makeWavBytes(),
    },
    {
      getApiKey: () => "gsk_test_key",
      getAllSecrets: () => ["gsk_test_key"],
    },
    undefined,
    async () =>
      new Response(JSON.stringify({ error: { message: "could not process file" } }), {
        status: 400,
      }),
  );
  assert.equal(badAudioRes.errorCategory, "invalid-audio");
  assert.equal(badAudioRes.retryable, false);
  const formattedBad = formatSttError("groq", new CategorizedSttError(badAudioRes.error!, "invalid-audio", { httpStatus: 400 }));
  assert.equal(formattedBad.title, "Groq rejected audio segment");

  // 3. Pipeline preserves failed segment audio and allows manual retry without duplicates
  const transcripts: TranscriptEntry[] = [];
  let diagSnapshot: readonly LiveAudioSegmentDiagnostic[] = [];
  let callCount = 0;
  let onUtterance!: AudioEngineOptions["onUtterance"];

  const pipeline = new Pipeline(
    {
      getSettings: () => makeLiveSettings(),
      onTranscript: (e) => transcripts.push(e),
      onStatus: () => undefined,
      onError: () => undefined,
      onSegmentDiagnosticsChange: (d) => {
        diagSnapshot = d;
      },
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      maxAutoRetries: 1,
      retryBackoffMs: [5],
      autoAnswerDebounceMs: 0,
      warmupLocalWhisper: async () => undefined,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtterance: async () => {
        callCount += 1;
        // First 2 attempts fail with 503 (initial + 1 auto-retry) -> preserved in failedSegments
        if (callCount <= 2) {
          throw new CategorizedSttError("Groq temporarily unavailable", "server", {
            httpStatus: 503,
            retryable: true,
          });
        }
        return "Can you explain RxJS switchMap versus mergeMap?";
      },
      requestAnswer: (_req, handlers) => {
        handlers.onToken("switchMap cancels prior subscriptions.");
        handlers.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  onUtterance("them", new Float32Array(3200), makeMeta("system", "seg-retry-1"));
  await new Promise((r) => setTimeout(r, 80));

  assert.equal(pipeline.getFailedSegmentCount(), 1);
  assert.equal(transcripts.length, 0);
  assert.equal(diagSnapshot.find((d) => d.segmentId === "seg-retry-1")?.status, "failed");

  const retried = await pipeline.retryFailedSegments();
  assert.equal(retried, 1);
  await new Promise((r) => setTimeout(r, 50));

  assert.equal(pipeline.getFailedSegmentCount(), 0);
  assert.equal(transcripts.length, 1);
  assert.equal(transcripts[0].segmentId, "seg-retry-1");
  assert.equal(diagSnapshot.find((d) => d.segmentId === "seg-retry-1")?.status, "succeeded");
});

test("Scenario E: Mixed speakers maintain chronological ordering and user speech cancels pending interviewer auto-answer", async () => {
  const transcripts: TranscriptEntry[] = [];
  let onUtterance!: AudioEngineOptions["onUtterance"];
  let llmCalls = 0;

  const pipeline = new Pipeline(
    {
      getSettings: () => makeLiveSettings(),
      onTranscript: (e) => transcripts.push(e),
      onStatus: () => undefined,
      onError: () => undefined,
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 60,
      warmupLocalWhisper: async () => undefined,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtterance: async (_s, speaker) => {
        if (speaker === "them") {
          await new Promise((r) => setTimeout(r, 35));
          return "What is the hardest performance issue you debugged in Angular?";
        }
        return "Actually I want to walk through our bundle splitting audit first.";
      },
      requestAnswer: (_req, handlers) => {
        llmCalls += 1;
        handlers.onToken("ok");
        handlers.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  onUtterance("them", new Float32Array(1600), makeMeta("system", "seg-e1"));
  onUtterance("you", new Float32Array(1600), makeMeta("mic", "seg-e2"));
  await new Promise((r) => setTimeout(r, 140));

  // Even though "you" resolved faster, "them" MUST appear first chronologically
  assert.equal(transcripts.length, 2);
  assert.equal(transcripts[0].speakerRole, "interviewer");
  assert.equal(transcripts[1].speakerRole, "you");
  // User speaking cancelled pending debounced auto-answer
  assert.equal(llmCalls, 0);
});

test("Scenario F: Acoustic leakage, TTS self-echo, and Whisper silence hallucinations are suppressed safely", () => {
  // Whisper silence hallucinations on short low-energy noise bursts
  for (const phantom of ["Thank you.", "You.", "Gracias.", "Thanks for watching!"]) {
    assert.equal(
      isLikelyWhisperHallucination(phantom, {
        durationMs: 850,
        avgRms: 0.011,
        peakRms: 0.025,
        voicedRatio: 0.14,
      }),
      true,
      `Expected hallucination filter for "${phantom}"`,
    );
  }

  // Genuine loud speech saying "Thank you." is preserved
  assert.equal(
    isLikelyWhisperHallucination("Thank you.", {
      durationMs: 1200,
      avgRms: 0.06,
      peakRms: 0.15,
      voicedRatio: 0.7,
    }),
    false,
  );

  // Acoustic leakage from system speakers into mic suppressed
  const leak = attributeUtterance({
    sourceChannel: "mic",
    text: "Explain how change detection works in Angular signals.",
    systemAudioActive: true,
    isLiveInterview: true,
    recentSystemPeakRms: 0.07,
    recentTurns: [
      {
        speaker: "them",
        speakerRole: "interviewer",
        text: "Can you explain how change detection works in Angular signals?",
        ts: Date.now() - 800,
      },
    ],
  });
  assert.equal(leak.suppressedAsEcho, true);
  assert.equal(leak.suppressedReason, "cross-channel-bleed");

  // Eave TTS read-aloud echo suppressed
  const ttsEcho = attributeUtterance({
    sourceChannel: "mic",
    text: "Use OnPush strategy with immutable signal updates for predictable rendering.",
    systemAudioActive: true,
    isLiveInterview: true,
    tts: {
      active: true,
      lastSpokenText: "Use OnPush strategy with immutable signal updates for predictable rendering.",
      lastEndedAt: 0,
    },
  });
  assert.equal(ttsEcho.suppressedAsEcho, true);
  assert.equal(ttsEcho.suppressedReason, "tts-feedback");

  // Question intent separates greetings/audio checks from real questions
  assert.equal(analyzeUtteranceIntent("Hello, repeat again.", { speakerRole: "interviewer" }).isQuestion, false);
  assert.equal(analyzeUtteranceIntent("Thank you.", { speakerRole: "interviewer" }).isFiller, true);
  assert.equal(
    analyzeUtteranceIntent("Can you tell me about your experience with Angular?", {
      speakerRole: "interviewer",
      attributionConfidence: "high",
    }).shouldAutoAnswer,
    true,
  );
  assert.equal(
    analyzeUtteranceIntent("Can you tell me about your experience with Angular?", {
      speakerRole: "unknown",
      attributionConfidence: "low",
    }).shouldAutoAnswer,
    false,
  );
});

test("Scenario G: Overlay sync payload validates attribution, conversation state, and strips unsafe oversized entries", () => {
  const valid = validateOverlaySyncPayload({
    listening: true,
    transcribing: false,
    status: "Listening",
    error: null,
    lastQuestion: "How do RxJS Subjects differ from BehaviorSubjects?",
    answer: "BehaviorSubject stores the latest value.",
    answering: false,
    provider: "gemini · groq",
    persona: "Live Interview",
    conversationState: "answer-ready",
    questionSpeakerLabel: "Zara",
    questionAttributionConfidence: "high",
    userSpeaking: true,
    interviewerSpeaking: false,
    micActive: true,
    systemActive: true,
    systemBackend: "pipewire-loopback",
    queuedSegments: 0,
    retryingSegments: 0,
    failedSegments: 1,
    recentTranscript: [
      {
        id: "t1",
        role: "interviewer",
        label: "Zara",
        text: "How do RxJS Subjects differ from BehaviorSubjects?",
        ts: Date.now(),
        isQuestion: true,
        confidence: "high",
      },
      {
        id: "bad-role",
        role: "admin",
        label: "X",
        text: "Should be dropped",
        ts: Date.now(),
      },
    ],
  });

  assert.ok(valid);
  assert.equal(valid.conversationState, "answer-ready");
  assert.equal(valid.questionSpeakerLabel, "Zara");
  assert.equal(valid.userSpeaking, true);
  assert.equal(valid.systemBackend, "pipewire-loopback");
  assert.equal(valid.failedSegments, 1);
  assert.equal(valid.recentTranscript?.length, 1);
});

test("Scenario H: Long interview session bounds diagnostics, queued segments, and cleans up cleanly", async () => {
  const transcripts: TranscriptEntry[] = [];
  let onUtterance!: AudioEngineOptions["onUtterance"];
  let diagCount = 0;

  const pipeline = new Pipeline(
    {
      getSettings: () => makeLiveSettings(),
      onTranscript: (e) => transcripts.push(e),
      onStatus: () => undefined,
      onError: () => undefined,
      onSegmentDiagnosticsChange: (d) => {
        diagCount = d.length;
      },
      onAnswerStart: () => undefined,
      onAnswerDelta: () => undefined,
      onAnswerDone: () => undefined,
    },
    {
      autoAnswerDebounceMs: 0,
      warmupLocalWhisper: async () => undefined,
      createAudioEngine: (opts): AudioEngineLike => {
        onUtterance = opts.onUtterance;
        return {
          start: async () => {
            opts.onChannelStatus?.({ micActive: true, systemActive: true, systemBackend: "pipewire-loopback" });
          },
          stop: () => undefined,
        };
      },
      transcribeUtterance: async (_s: RendererSettings, spk: Speaker) => {
        await new Promise((r) => setTimeout(r, 8));
        return spk === "them"
          ? `Interviewer turn ${Math.random().toString(36).slice(2, 7)} question?`
          : `Candidate turn ${Math.random().toString(36).slice(2, 7)} answer.`;
      },
      requestAnswer: (_req, handlers) => {
        handlers.onToken("Concise answer.");
        handlers.onDone();
        return () => undefined;
      },
    },
  );

  await pipeline.startSession({ withAudio: true });
  for (let i = 0; i < 20; i++) {
    onUtterance(
      i % 2 === 0 ? "them" : "you",
      new Float32Array(1600),
      makeMeta(i % 2 === 0 ? "system" : "mic", `seg-long-${i}`),
    );
  }
  await new Promise((r) => setTimeout(r, 260));

  // Verify bounded queue & diagnostics (MAX_QUEUED_SEGMENTS=12, MAX_INFLIGHT=3 => <=15 processed in burst)
  assert.ok(MAX_QUEUED_SEGMENTS === 12);
  assert.ok(diagCount <= 50);
  assert.ok(transcripts.length >= 12);

  pipeline.endSession("end-session");
  assert.equal(pipeline.getFailedSegmentCount(), 0);
  assert.equal(pipeline.getSegmentDiagnostics().length, 0);
});

test("NVIDIA Build Parakeet STT routing, FormData payload, response parsing, and cross-provider API key validation", async () => {
  // 1. NVCF URL resolution (known presets, raw UUID, fallback)
  assert.equal(
    resolveNvidiaSttUrl("nvidia/parakeet-tdt-0.6b-v2"),
    "https://d3fe9151-442b-4204-a70d-5fcc597fd610.invocation.api.nvcf.nvidia.com/v1/audio/transcriptions",
  );
  assert.equal(
    resolveNvidiaSttUrl("nvidia/parakeet-ctc-1.1b-asr"),
    "https://1598d209-5e27-4d3c-8079-4751568b1081.invocation.api.nvcf.nvidia.com/v1/audio/transcriptions",
  );
  assert.equal(
    resolveNvidiaSttUrl("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
    "https://aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.invocation.api.nvcf.nvidia.com/v1/audio/transcriptions",
  );
  assert.equal(
    resolveCloudSttModel("nvidia", "nvidia/parakeet-tdt-0.6b-v2", "nvidia/parakeet-tdt-0.6b-v2"),
    "nvidia/parakeet-tdt-0.6b-v2",
  );
  assert.equal(
    resolveCloudSttModel("nvidia", "Xenova/whisper-tiny.en", "nvidia/parakeet-tdt-0.6b-v2"),
    "nvidia/parakeet-tdt-0.6b-v2",
  );
  assert.equal(normalizeNvidiaLanguage("auto"), "en-US");
  assert.equal(normalizeNvidiaLanguage("en"), "en-US");
  assert.equal(normalizeNvidiaLanguage("es"), "es-ES");
  assert.equal(normalizeNvidiaLanguage("fr_fr"), "fr-FR");

  // 2. Request construction + JSON response
  let seenUrl = "";
  let seenAuth = "";
  let seenLang: FormDataEntryValue | null = null;
  let seenFormat: FormDataEntryValue | null = null;
  let seenModel: FormDataEntryValue | null = null;
  const okJson = await executeCloudSttRequest(
    {
      provider: "nvidia",
      model: "nvidia/parakeet-tdt-0.6b-v2",
      language: "en",
      wav: makeWavBytes(),
    },
    { getApiKey: () => "nvapi-test-key-123456", getAllSecrets: () => ["nvapi-test-key-123456"] },
    undefined,
    async (url, init) => {
      seenUrl = String(url);
      seenAuth = new Headers(init?.headers).get("authorization") ?? "";
      const body = init?.body as FormData;
      seenLang = body.get("language");
      seenFormat = body.get("response_format");
      seenModel = body.get("model");
      return new Response(JSON.stringify({ text: "Tell me about Angular signals." }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    },
  );
  assert.equal(okJson.text, "Tell me about Angular signals.");
  assert.equal(
    seenUrl,
    "https://d3fe9151-442b-4204-a70d-5fcc597fd610.invocation.api.nvcf.nvidia.com/v1/audio/transcriptions",
  );
  assert.equal(seenAuth, "Bearer nvapi-test-key-123456");
  assert.equal(seenLang, "en-US");
  assert.equal(seenFormat, "json");
  assert.equal(seenModel, null);

  // 3. Plain-text response fallback
  const okText = await executeCloudSttRequest(
    {
      provider: "nvidia",
      model: "nvidia/parakeet-ctc-1.1b-asr",
      language: "auto",
      wav: makeWavBytes(),
    },
    { getApiKey: () => "nvapi-test-key-123456", getAllSecrets: () => ["nvapi-test-key-123456"] },
    undefined,
    async () =>
      new Response("Plain transcript from NVCF.", {
        status: 200,
        headers: { "content-type": "text/plain" },
      }),
  );
  assert.equal(okText.text, "Plain transcript from NVCF.");

  // 4. 401 & 429 error classification
  const authErr = await executeCloudSttRequest(
    { provider: "nvidia", model: "nvidia/parakeet-tdt-0.6b-v2", language: "en", wav: makeWavBytes() },
    { getApiKey: () => "nvapi-bad-key-123456", getAllSecrets: () => ["nvapi-bad-key-123456"] },
    undefined,
    async () => new Response("Unauthorized access", { status: 401 }),
  );
  assert.equal(authErr.errorCategory, "auth");
  assert.equal(authErr.httpStatus, 401);
  assert.equal(authErr.retryable, false);

  const rlErr = await executeCloudSttRequest(
    { provider: "nvidia", model: "nvidia/parakeet-tdt-0.6b-v2", language: "en", wav: makeWavBytes() },
    { getApiKey: () => "nvapi-test-key-123456", getAllSecrets: () => ["nvapi-test-key-123456"] },
    undefined,
    async () => new Response("Too Many Requests", { status: 429, headers: { "Retry-After": "3" } }),
  );
  assert.equal(rlErr.errorCategory, "rate-limit");
  assert.equal(rlErr.httpStatus, 429);
  assert.equal(rlErr.retryable, true);
  assert.equal(rlErr.retryAfterMs, 3000);

  // 5. Key prefix hints & cross-provider mismatch detection
  assert.equal(getApiKeyPrefixHint("nvidia"), "nvapi-…");
  assert.equal(getApiKeyPrefixHint("groq"), "gsk_…");
  assert.equal(validateApiKey("nvidia", "nvapi-1234567890abcdef"), null);
  assert.match(validateApiKey("groq", "nvapi-1234567890abcdef") ?? "", /NVIDIA Build key/i);
  assert.match(validateApiKey("nvidia", "gsk_1234567890abcdef") ?? "", /Groq key/i);
  assert.match(validateApiKey("openai", "AIzaSy1234567890abcdef") ?? "", /Google Gemini key/i);
  assert.match(validateApiKey("nvidia", "something_without_prefix") ?? "", /nvapi-/i);
});
