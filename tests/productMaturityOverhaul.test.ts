import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  composeMasterResumeMarkdown,
  createDefaultMasterProfile,
  createMasterProvenance,
  createResumeVersion,
} from "../src/shared/career";
import { inspectCareerContextSelection } from "../src/shared/careerContext";
import { applyCvDeletion } from "../src/shared/careerLifecycle";
import { buildCompactVerifiedProfileSummary } from "../src/shared/careerWorkflows";
import { buildSafeDiagnosticsExportBundle, createEmptyHealthRecord } from "../src/shared/diagnostics";
import { classifyProviderError, redactSecrets } from "../src/shared/feedback";
import { hardenExportHtmlWithCsp, sanitizeSettingsPatch } from "../src/shared/ipcValidation";
import { collectVerifiedCareerEvidence, createLiveInterviewSnapshot } from "../src/shared/liveInterviewContext";
import { clampOverlayBounds } from "../src/shared/overlayBounds";
import { computePrivacyRuntimeStatus, computeWindowPrivacyStatus } from "../src/shared/privacyStatus";
import { createEmptyProfile } from "../src/shared/profile";
import { resolveProviderOutputLimitParam } from "../src/shared/providers";
import type { Settings } from "../src/shared/types";
import { detectLinuxSystemAudioBackend } from "../src/main/audio/linuxSystemAudio";
import { writeJsonAtomicDurable } from "../src/main/atomicWrite";
import { budgetConversation } from "../src/main/llm/budget";
import { buildConversationWithSegments } from "../src/main/llm/prompt";
import { detectPlatformCapabilities } from "../src/main/platform";
import {
  getCareerProfile,
  resetCareerProfile,
  saveCareerProfile,
  setCareerStorePathForTests,
} from "../src/main/careerStore";

function makeBaseSettings(overrides: Partial<Settings> = {}): Settings {
  return {
    llm: {
      provider: "openai",
      model: "gpt-4o-mini",
      providerModels: { openai: "gpt-4o-mini" },
      ...(overrides.llm ?? {}),
    },
    apiKeys: { ...(overrides.apiKeys ?? {}) },
    endpoints: {
      ollamaBaseUrl: "http://localhost:11434",
      openaiCompatibleBaseUrl: "",
      nvidiaBaseUrl: "https://integrate.api.nvidia.com/v1",
      ...(overrides.endpoints ?? {}),
    },
    stt: {
      provider: "groq",
      model: "whisper-large-v3-turbo",
      language: "en",
      autoDetectLanguage: false,
      ...(overrides.stt ?? {}),
    },
    tts: {
      provider: "system",
      voice: "",
      rate: 1.0,
      pitch: 1.0,
      volume: 1.0,
      autoReadReplies: false,
      ...(overrides.tts ?? {}),
    },
    capture: {
      micEnabled: true,
      systemEnabled: true,
      micDeviceId: "",
      silenceMs: 700,
      minChunkMs: 600,
      maxChunkMs: 12000,
      ...(overrides.capture ?? {}),
    },
    context: {
      persona: "meeting",
      role: "",
      resume: "",
      jobDescription: "",
      extraContext: "",
      customSystemPrompt: "",
      ...(overrides.context ?? {}),
    },
    profile: createEmptyProfile(),
    behavior: {
      autoAnswer: false,
      answerStyle: "concise",
      retainConversationHistory: true,
      ...(overrides.behavior ?? {}),
    },
    overlay: {
      visible: false,
      opacity: 0.95,
      fontSize: 14,
      clickThrough: false,
      contentProtection: true,
      hideFromDock: false,
      visibleOnAllWorkspaces: true,
      ...(overrides.overlay ?? {}),
    },
    appearance: { theme: "dark" },
    workspace: {
      active: "conversation",
      lastConversationPersona: "meeting",
      experienceChosen: true,
    },
    onboarding: { completed: true, skipped: false },
  } as unknown as Settings;
}

test("Overhaul P0: hardenExportHtmlWithCsp strips spoofed CSP tags and preserves head attributes", () => {
  const withCommentSpoof =
    '<html><head lang="en"><title>CV</title></head><body><!-- http-equiv="Content-Security-Policy" --><p>ok</p></body></html>';
  const hardened1 = hardenExportHtmlWithCsp(withCommentSpoof);
  assert.match(hardened1, /<head lang="en"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;">/);
  assert.doesNotMatch(hardened1, /<head lang="en"[^>]*<meta/);

  const withRelaxedCsp =
    '<html><head><meta http-equiv="Content-Security-Policy" content="default-src * \'unsafe-inline\'"></head><body>x</body></html>';
  const hardened2 = hardenExportHtmlWithCsp(withRelaxedCsp);
  assert.doesNotMatch(hardened2, /default-src \*/);
  assert.match(hardened2, /default-src 'none'; style-src 'unsafe-inline'; img-src data:;/);
});

test("Overhaul P0: budgetConversation preserves priority='essential' on SystemContextBlock", () => {
  const result = budgetConversation({
    provider: "openai",
    model: "gpt-4o-mini",
    fallbackContextWindow: 1200,
    conversation: {
      system: "System base.",
      messages: [{ role: "user", content: "Explain my background for this role." }],
    },
    systemEssential: "System base.",
    systemContextBlocks: [
      {
        key: "live:jd",
        category: "session",
        priority: "essential",
        content: "MUST KEEP: Staff Systems Engineer JD requirements.",
      },
      {
        key: "extra:fluff",
        category: "context",
        priority: "normal",
        content: "OPTIONAL ".repeat(1200),
      },
    ],
    desiredOutputTokens: 200,
  });

  assert.match(result.conversation.system, /MUST KEEP: Staff Systems Engineer JD requirements/);
});

test("Overhaul P0: archived Career Memory excluded and canonical v2 professionalSummary included", () => {
  const now = Date.now();
  const profile = createDefaultMasterProfile(now);
  profile.identity.fullName = "Ada Lovelace";
  profile.identity.headline = "Principal Distributed Systems Engineer";
  profile.professionalSummary = {
    text: "Canonical v2 summary: built fault-tolerant consensus systems.",
    state: "user-confirmed",
    sourceLabel: "Manual edit",
    updatedAt: now,
  };
  profile.experience = [
    {
      id: "exp-active",
      role: "Staff Engineer",
      company: "Acme Corp",
      location: "",
      startDate: "2022",
      endDate: "",
      current: true,
      summary: "Led storage engine reliability.",
      responsibilities: [],
      bullets: [
        {
          id: "b1",
          text: "Cut p99 tail latency by 45%.",
          provenance: createMasterProvenance({ sourceType: "cv-upload", sourceLabel: "CV", verification: "user-confirmed" }),
        },
        {
          id: "b-archived",
          text: "ARCHIVED_BULLET_SECRET",
          provenance: createMasterProvenance({
            sourceType: "cv-upload",
            sourceLabel: "CV",
            verification: "user-confirmed",
            archived: true,
          }),
        },
      ],
      provenance: createMasterProvenance({ sourceType: "cv-upload", sourceLabel: "CV", verification: "user-confirmed" }),
    },
    {
      id: "exp-archived",
      role: "ARCHIVED_ROLE_DO_NOT_LEAK",
      company: "OldCorp",
      location: "",
      startDate: "2018",
      endDate: "2019",
      current: false,
      summary: "Old archived role.",
      responsibilities: [],
      bullets: [],
      provenance: createMasterProvenance({
        sourceType: "cv-upload",
        sourceLabel: "CV",
        verification: "user-confirmed",
        archived: true,
      }),
    },
  ];
  profile.skills = [
    {
      id: "sk-1",
      name: "Rust",
      category: "technical",
      evidence: "",
      provenance: createMasterProvenance({ sourceType: "cv-upload", sourceLabel: "CV", verification: "user-confirmed" }),
    },
    {
      id: "sk-archived",
      name: "ARCHIVED_SKILL_LEAK",
      category: "technical",
      evidence: "",
      provenance: createMasterProvenance({
        sourceType: "cv-upload",
        sourceLabel: "CV",
        verification: "user-confirmed",
        archived: true,
      }),
    },
  ];

  const liveEvidence = collectVerifiedCareerEvidence(profile);
  const liveText = liveEvidence.facts.map((f) => `${f.title}: ${f.summary}`).join("\n");
  assert.match(liveText, /Canonical v2 summary/);
  assert.doesNotMatch(liveText, /ARCHIVED_ROLE_DO_NOT_LEAK|ARCHIVED_BULLET_SECRET|ARCHIVED_SKILL_LEAK/);

  const compact = buildCompactVerifiedProfileSummary(profile);
  assert.match(compact, /Canonical v2 summary/);
  assert.doesNotMatch(compact, /ARCHIVED_ROLE_DO_NOT_LEAK|ARCHIVED_BULLET_SECRET|ARCHIVED_SKILL_LEAK/);

  const composed = composeMasterResumeMarkdown(profile);
  assert.match(composed, /Canonical v2 summary/);
  assert.doesNotMatch(composed, /ARCHIVED_ROLE_DO_NOT_LEAK|ARCHIVED_BULLET_SECRET|ARCHIVED_SKILL_LEAK/);
});

test("Overhaul P0: applyCvDeletion purges sourceCvSnapshot on linked materials", () => {
  const now = Date.now();
  const profile = createDefaultMasterProfile(now);
  const draft = createResumeVersion({
    name: "Tailored Staff CV",
    kind: "tailored",
    targetRole: "Staff Engineer",
    contentMarkdown: "# Staff CV\nDistributed systems engineer.",
  });
  profile.cvDrafts = [draft];
  profile.materials = [
    {
      id: "mat-1",
      kind: "interview-prep",
      title: "Prep Pack",
      targetRole: "Staff Engineer",
      company: "SavannaPay",
      countryOrMarket: "Global",
      contentMarkdown: "## Notes\nPrep content.",
      workflowId: "wf-1",
      sourceCvVersionId: draft.id,
      sourceCvName: draft.name,
      sourceCvSnapshot: "SENSITIVE_CV_TEXT_TO_PURGE",
      createdAt: now,
      updatedAt: now,
    },
  ];

  const deleted = applyCvDeletion(profile, draft.id, {
    purgeHistoricalCvSnapshots: true,
    now: now + 100,
  });
  assert.equal(deleted.cvDrafts.length, 0);
  assert.equal(deleted.materials[0].sourceCvVersionId, undefined);
  assert.equal(deleted.materials[0].sourceCvSnapshot, undefined);
});

test("Overhaul P1: provider output limit params, error classification, and Deepgram Token redaction", () => {
  assert.equal(resolveProviderOutputLimitParam("openai", "o4-mini"), "max_completion_tokens");
  assert.equal(resolveProviderOutputLimitParam("openai", "gpt-5-mini"), "max_completion_tokens");
  assert.equal(resolveProviderOutputLimitParam("openai", "gpt-4o-mini"), "max_tokens");

  assert.equal(classifyProviderError(Object.assign(new Error("boom"), { status: 429 })), "rate-limit");
  assert.equal(classifyProviderError(Object.assign(new Error("nope"), { status: 404 })), "invalid-model");
  assert.equal(classifyProviderError(Object.assign(new Error("denied"), { status: 401 })), "auth");
  assert.equal(classifyProviderError(new Error("processed 4041 records cleanly")), "unknown");
  assert.equal(classifyProviderError(new Error("Request aborted by user")), "cancelled");
  assert.equal(classifyProviderError(new Error("Request timed out"), { timedOut: true }), "timeout");

  const scrubbed = redactSecrets("Authorization: Token dg_supersecret_token_1234567890");
  assert.doesNotMatch(scrubbed, /dg_supersecret_token_1234567890/);
  assert.match(scrubbed, /Token \[redacted\]/);
});

test("Overhaul P1: careerContext stopwords, lecture mode, and prompt.ts session focus + truthful CV ledger", () => {
  const now = Date.now();
  const profile = createDefaultMasterProfile(now);
  const master = createResumeVersion({
    name: "Master CV",
    kind: "master",
    targetRole: "Backend Engineer",
    contentMarkdown: "# Ada\nBackend engineer working on distributed storage and Kubernetes platforms.",
  });
  profile.cvDrafts = [master];
  profile.skills = [
    {
      id: "sk-k8s",
      name: "Kubernetes",
      category: "technical",
      evidence: "Production cluster ops",
      provenance: createMasterProvenance({ sourceType: "cv-upload", sourceLabel: "Master CV", verification: "user-confirmed" }),
    },
  ];
  profile.contextSettings.enabled = true;
  profile.contextSettings.allowedModes.lecture = true;
  profile.contextSettings.allowedModes.meeting = true;
  profile.contextSettings.allowedModes.interview = true;

  // Lecture mode with unrelated query should NOT unconditionally attach the raw CV excerpt
  const lectureInspection = inspectCareerContextSelection({
    careerProfile: profile,
    mode: "lecture",
    focusText: "what is the intuition behind eigenvalues and eigenvectors",
  });
  assert.equal(
    lectureInspection.blocks[0]?.cvExcerptIncluded ?? false,
    false,
  );

  // prompt.ts keeps sessionCtx.focus and sessionCtx.instructions even when liveSnapshot is active
  const liveSnapshot = createLiveInterviewSnapshot(
    {
      cvSourceKind: "cv-draft",
      cvVersionId: master.id,
      roleTitle: "Backend Engineer",
      company: "Acme",
      jobDescription: "Build reliable distributed storage services.",
      interviewerName: "",
      assessmentAreas: ["Distributed systems"],
      instructions: "",
      prepPackId: "",
    },
    profile,
    { externalAiConsented: true },
  );
  assert.ok(liveSnapshot);

  const built = buildConversationWithSegments(
    makeBaseSettings({
      context: {
        persona: "interview",
        role: "",
        resume: "",
        jobDescription: "",
        extraContext: "",
        customSystemPrompt: "",
      },
    }),
    {
      requestId: "req-overhaul-1",
      focus: "Tell me about handling a production incident.",
      focusRole: "other",
      focusSource: "live",
      history: [],
      sessionContext: {
        focus: "Emphasize SLOs and blameless postmortems",
        instructions: "Keep answers crisp and quantified",
        liveInterviewContext: liveSnapshot,
      },
    },
    {
      careerProfile: profile,
      careerAccess: { allowed: true },
    },
  );
  assert.match(built.conversation.system, /Emphasize SLOs and blameless postmortems/);
  assert.match(built.conversation.system, /Keep answers crisp and quantified/);
});

test("Overhaul P1/P2: resetCareerProfile removes .pre-dedup-backup and atomicWrite writes .bak safely", () => {
  const dir = mkdtempSync(join(tmpdir(), "eave-overhaul-"));
  const file = join(dir, "career-profile.json");
  const prevPath = setCareerStorePathForTests(file);
  try {
    const profile = createDefaultMasterProfile();
    saveCareerProfile(profile);
    writeFileSync(`${file}.pre-dedup-backup`, JSON.stringify({ stale: true }), "utf-8");
    assert.equal(existsSync(`${file}.pre-dedup-backup`), true);

    resetCareerProfile();
    assert.equal(existsSync(`${file}.pre-dedup-backup`), false);
    assert.equal(getCareerProfile().experience.length, 0);

    // Atomic backup refresh test
    const atomicFile = join(dir, "sample.json");
    writeJsonAtomicDurable(atomicFile, { v: 1 });
    writeJsonAtomicDurable(atomicFile, { v: 2 });
    assert.equal(JSON.parse(readFileSync(`${atomicFile}.bak`, "utf-8")).v, 1);
    assert.equal(JSON.parse(readFileSync(atomicFile, "utf-8")).v, 2);
  } finally {
    setCareerStorePathForTests(prevPath);
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Overhaul P2: buildSafeDiagnosticsExportBundle redacts secrets and excludes CV/transcript data", () => {
  const bundle = buildSafeDiagnosticsExportBundle({
    appVersion: "0.1.0",
    platform: {
      platform: "linux",
      sessionType: "wayland",
      desktopEnv: "gnome",
      captureProtection: "unsupported",
      captureSummary: "Unsupported on Wayland",
      captureDetail: "",
      nativeContentProtection: false,
    },
    systemAudio: {
      available: true,
      backend: "pipewire-loopback",
      sourceLabel: "PipeWire system output (audio only)",
      detail: "ok",
      requiresScreenSharePrompt: false,
    },
    snapshot: {
      health: {
        groq: {
          ...createEmptyHealthRecord("groq", true),
          lastErrorMessage: "Auth failed with gsk_1234567890abcdefghijklmnop",
        },
        fireworks: createEmptyHealthRecord("fireworks", false),
        nvidia: createEmptyHealthRecord("nvidia", false),
        gemini: createEmptyHealthRecord("gemini", false),
        anthropic: createEmptyHealthRecord("anthropic", false),
        openai: createEmptyHealthRecord("openai", false),
        ollama: createEmptyHealthRecord("ollama", false),
        "openai-compatible": createEmptyHealthRecord("openai-compatible", false),
      },
      activeRequests: {
        groq: 0,
        fireworks: 0,
        nvidia: 0,
        gemini: 0,
        anthropic: 0,
        openai: 0,
        ollama: 0,
        "openai-compatible": 0,
      },
      recentRequests: [
        {
          id: "req-1",
          kind: "live-answer",
          provider: "openai",
          model: "gpt-4o-mini",
          dispatchedAt: Date.now(),
          status: "error",
          connectionSetupMs: null,
          timeToFirstByteMs: null,
          timeToFirstTokenMs: null,
          generationDurationMs: null,
          totalDurationMs: 420,
          inputTokens: null,
          outputTokens: null,
          tokensPerSecond: null,
          errorCategory: "auth",
          errorMessage: "Rejected Bearer supersecret_bearer_token_999",
          chunkCount: 0,
        },
      ],
      benchmarks: [],
    },
    activeProviders: {
      llmProvider: "openai",
      llmModel: "gpt-4o-mini",
      sttProvider: "groq",
      sttLanguage: "en",
      ttsProvider: "system",
    },
    knownSecrets: ["supersecret_bearer_token_999"],
    nowIso: "2026-12-20T16:00:00.000Z",
  });

  const raw = JSON.stringify(bundle);
  assert.doesNotMatch(raw, /gsk_1234567890abcdefghijklmnop/);
  assert.doesNotMatch(raw, /supersecret_bearer_token_999/);
  assert.equal(bundle.systemAudio.backend, "pipewire-loopback");
  assert.equal(bundle.systemAudio.requiresScreenSharePrompt, false);
  assert.equal("cvDrafts" in bundle, false);
  assert.equal("transcript" in bundle, false);
});

test("Release Hardening: clampOverlayBounds handles single, multi-monitor, scaled, disconnected, and NaN bounds", () => {
  const single = [{ x: 0, y: 0, width: 1920, height: 1080 }];
  // Single monitor clamps off-screen edges cleanly
  const clampedSingle = clampOverlayBounds({ x: -500, y: -120, width: 420, height: 500 }, single);
  assert.ok(clampedSingle.x >= -300 && clampedSingle.y === 0);
  assert.equal(clampedSingle.width, 420);
  assert.equal(clampedSingle.height, 500);

  // Multi-monitor preserves valid position on secondary scaled monitor
  const dual = [
    { x: 0, y: 0, width: 1440, height: 900 },
    { x: 1440, y: 0, width: 1280, height: 720 },
  ];
  const onSecond = clampOverlayBounds({ x: 1600, y: 40, width: 400, height: 480 }, dual);
  assert.equal(onSecond.x, 1600);
  assert.equal(onSecond.y, 40);

  // Monitor disconnect recovers window back into remaining primary display
  const afterDisconnect = clampOverlayBounds(onSecond, [dual[0]]);
  assert.ok(afterDisconnect.x <= 1440 - 120);
  assert.ok(afterDisconnect.y >= 0);

  // Corrupted NaN bounds recover cleanly to finite centered defaults
  const recovered = clampOverlayBounds(
    { x: Number.NaN, y: Number.POSITIVE_INFINITY, width: Number.NaN, height: Number.NaN },
    single,
  );
  assert.ok(Number.isFinite(recovered.x));
  assert.ok(Number.isFinite(recovered.y));
  assert.equal(recovered.width, 420);
  assert.equal(recovered.height, 500);
});

test("Release Hardening: cross-platform privacy, audio backend matrix, and alwaysOnTop patch validation", () => {
  const win11 = detectPlatformCapabilities({ platform: "win32", release: "10.0.22631", env: {} });
  assert.equal(win11.captureProtection, "supported");
  assert.equal(win11.nativeContentProtection, true);
  const win11Runtime = computePrivacyRuntimeStatus({
    platform: win11,
    panicHidden: false,
    overlay: computeWindowPrivacyStatus({
      role: "overlay",
      protectionRequested: true,
      visible: true,
      panicHidden: false,
      lastError: null,
      platform: win11,
    }),
    control: computeWindowPrivacyStatus({
      role: "control",
      protectionRequested: true,
      visible: true,
      panicHidden: false,
      lastError: null,
      platform: win11,
    }),
    shortcuts: [],
  });
  assert.equal(win11Runtime.overall, "native-requested-unverified");

  const winOld = detectPlatformCapabilities({ platform: "win32", release: "10.0.18363", env: {} });
  assert.equal(winOld.captureProtection, "partial");
  assert.equal(winOld.nativeContentProtection, false);

  const mac = detectPlatformCapabilities({ platform: "darwin", release: "24.1.0", env: {} });
  assert.equal(mac.captureProtection, "partial");
  assert.equal(mac.nativeContentProtection, false);

  const wayland = detectPlatformCapabilities({
    platform: "linux",
    release: "6.8.0",
    env: { XDG_SESSION_TYPE: "wayland", XDG_CURRENT_DESKTOP: "GNOME" },
  });
  assert.equal(wayland.captureProtection, "unsupported");
  assert.equal(wayland.sessionType, "wayland");

  const x11 = detectPlatformCapabilities({
    platform: "linux",
    release: "6.8.0",
    env: { XDG_SESSION_TYPE: "x11", XDG_CURRENT_DESKTOP: "XFCE" },
  });
  assert.equal(x11.captureProtection, "unsupported");
  assert.equal(x11.sessionType, "x11");

  const kde = detectPlatformCapabilities({
    platform: "linux",
    release: "6.8.0",
    env: { XDG_SESSION_TYPE: "wayland", XDG_CURRENT_DESKTOP: "KDE" },
  });
  assert.equal(kde.captureProtection, "unsupported");
  assert.match(kde.captureSummary, /KDE/);

  // Cross-platform system audio capability reporting never misleads
  const winAudio = detectLinuxSystemAudioBackend("win32", true);
  assert.equal(winAudio.backend, "display-media");
  assert.equal(winAudio.requiresScreenSharePrompt, true);

  const macAudio = detectLinuxSystemAudioBackend("darwin", true);
  assert.equal(macAudio.backend, "display-media");
  assert.equal(macAudio.requiresScreenSharePrompt, true);

  // alwaysOnTop validation accepts boolean and drops non-boolean
  assert.equal(sanitizeSettingsPatch({ overlay: { alwaysOnTop: false } }).overlay?.alwaysOnTop, false);
  assert.equal(sanitizeSettingsPatch({ overlay: { alwaysOnTop: true } }).overlay?.alwaysOnTop, true);
  assert.equal(sanitizeSettingsPatch({ overlay: { alwaysOnTop: "yes" } }).overlay?.alwaysOnTop, undefined);
});
