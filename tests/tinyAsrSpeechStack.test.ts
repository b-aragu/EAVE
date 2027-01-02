import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import {
  TINYASR_FALLBACK_MANIFEST,
  TINYASR_LIBRARY_VERSION,
  applyTinyAsrEvents,
  buildTinyAsrLanguageCatalog,
  createInitialTinyAsrTranscriptState,
  evaluateTinyLidDecision,
  formatTinyAsrWords,
  getTinyAsrDisplayText,
  resolveTinyAsrManifest,
  type TinyAsrManifestEntry,
} from "../src/shared/tinyAsrModels";
import { LocalTinyAsrManager } from "../src/main/stt/localTinyAsrManager";
import { LocalNeuTtsManager } from "../src/main/tts/localNeuTtsManager";
import {
  DEFAULT_TTS_SETTINGS,
  NEUTTS_MODEL_ID,
} from "../src/shared/tts";
import { TtsController } from "../src/renderer/src/lib/ttsController";
import {
  sanitizeSettingsPatch,
  validateTinyAsrSessionId,
  validateTinyAsrSessionPush,
  validateTinyAsrSessionStartRequest,
  validateTinyAsrTranscribeRequest,
} from "../src/shared/ipcValidation";
import { evaluateCloudSttExternalConsent } from "../src/shared/liveInterviewContext";
import { createDefaultMasterProfile } from "../src/shared/career";
import { STT_DEFAULT_MODELS } from "../src/shared/types";

test("TinyASR manifest resolver: version rules, per-code regrouping, case/_/- normalization, no Swahili", () => {
  const entries: TinyAsrManifestEntry[] = [
    { languages: ["silero-vad"], model: "https://example.com/vad-v10.onnx.gz", version: 10 },
    { languages: ["tinylid"], model: "https://example.com/lid-v10.bin.gz", version: 10 },
    { languages: ["en", "ru", "uk"], model: "https://example.com/en-ru-uk-v10.tzf.gz", version: 10 },
    { languages: ["uk"], model: "https://example.com/uk-v11.tzf.gz", version: 11 },
    { languages: ["sr_latn"], model: "https://example.com/sr-v10.tzf.gz", version: 10 },
    { languages: ["sr-Latn"], model: "https://example.com/sr-second-v10.tzf.gz", version: 10 },
  ];

  // At libVersion 10: v11 ignored, first entry wins on tie, case/_/- normalized
  const r10 = resolveTinyAsrManifest(entries, 10);
  assert.equal(r10.get("uk")?.entry.model, "https://example.com/en-ru-uk-v10.tzf.gz");
  assert.equal(r10.get("en")?.entry.model, "https://example.com/en-ru-uk-v10.tzf.gz");
  assert.equal(r10.get("sr-latn")?.entry.model, "https://example.com/sr-v10.tzf.gz");

  // At libVersion 11: uk upgrades while en/ru stay on v10
  const r11 = resolveTinyAsrManifest(entries, 11);
  assert.equal(r11.get("uk")?.entry.model, "https://example.com/uk-v11.tzf.gz");
  assert.equal(r11.get("en")?.entry.model, "https://example.com/en-ru-uk-v10.tzf.gz");

  // Official bundled fallback manifest must NOT advertise Swahili (`sw`)
  const official = resolveTinyAsrManifest(TINYASR_FALLBACK_MANIFEST, TINYASR_LIBRARY_VERSION);
  assert.ok(official.has("en"));
  assert.ok(official.has("silero-vad"));
  assert.ok(official.has("tinylid"));
  assert.equal(official.has("sw"), false, "Swahili is not in the official TinyASR v10 manifest");

  // Language catalog groups shared packs & marks ru/uk installed when en-ru-uk.tzf is present
  const catalog = buildTinyAsrLanguageCatalog(
    official,
    {
      "en-ru-uk.tzf": {
        fileName: "en-ru-uk.tzf",
        url: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz",
        version: 10,
        bytes: 34_000_000,
        installedAt: 1,
      },
    },
    { uz: "uz-Cyrl" },
  );
  const en = catalog.find((r) => r.baseCode === "en");
  const ru = catalog.find((r) => r.baseCode === "ru");
  const uk = catalog.find((r) => r.baseCode === "uk");
  const uz = catalog.find((r) => r.baseCode === "uz");
  assert.equal(en?.installed, true);
  assert.equal(ru?.installed, true);
  assert.equal(uk?.installed, true);
  assert.equal(uz?.selectedCode, "uz-Cyrl");
  assert.equal(catalog.some((r) => r.baseCode === "silero" || r.baseCode === "tinylid" || r.baseCode === "tinypar"), false);
});

test("TinyLID confidence curve follows INTEGRATION.md thresholds", () => {
  assert.equal(evaluateTinyLidDecision(1.0, 0.80, false).accept, false);
  assert.equal(evaluateTinyLidDecision(1.0, 0.86, false).persistAsFallback, true);
  assert.equal(evaluateTinyLidDecision(2.0, 0.72, false).accept, false);
  assert.equal(evaluateTinyLidDecision(2.0, 0.76, false).accept, true);
  assert.equal(evaluateTinyLidDecision(5.0, 0.61, false).persistAsFallback, true);
  assert.equal(evaluateTinyLidDecision(3.0, 0.45, true).accept, true);
  assert.equal(evaluateTinyLidDecision(3.0, 0.45, true).persistAsFallback, false);
  assert.equal(evaluateTinyLidDecision(3.0, 0.35, true).accept, false);
});

test("TinyASR event reducer handles commit, partial replacement, replace, eou, and join spacing", () => {
  let state = createInitialTinyAsrTranscriptState();
  state = applyTinyAsrEvents(state, [
    { type: "partial", open: [{ text: "Hel", start: 0, end: 0.2 }], tail: [{ text: "lo", start: 0.2, end: 0.4, join: true }] },
  ]);
  assert.equal(getTinyAsrDisplayText(state).fullText, "Hello");

  // Second partial replaces previous partial (no duplication!)
  state = applyTinyAsrEvents(state, [
    { type: "partial", open: [{ text: "Hello", start: 0, end: 0.4 }], tail: [{ text: "world", start: 0.4, end: 0.8 }] },
  ]);
  assert.equal(getTinyAsrDisplayText(state).fullText, "Hello world");

  // Commit finalizes words & clears partial
  state = applyTinyAsrEvents(state, [
    { type: "commit", words: [{ text: "Hello", start: 0, end: 0.4 }, { text: "world.", start: 0.4, end: 0.9 }] },
    { type: "eou", at: 1.2, p: 0.92 },
  ]);
  assert.equal(getTinyAsrDisplayText(state).committedText, "Hello world.");
  assert.equal(getTinyAsrDisplayText(state).partialText, "");
  assert.equal(state.lastEouProb, 0.92);

  // Replace rewrites full transcript cleanly (e.g. TinyPar paragraph formatting)
  state = applyTinyAsrEvents(state, [
    { type: "replace", words: [{ text: "Hello,", start: 0, end: 0.4 }, { text: "world!", start: 0.4, end: 0.9 }] },
  ]);
  assert.equal(getTinyAsrDisplayText(state).fullText, "Hello, world!");
  assert.equal(formatTinyAsrWords([{ text: "中", start: 0, end: 0.2 }, { text: "文", start: 0.2, end: 0.4, join: true }]), "中文");
});

test("TinyASR defaults, IPC validation, and local consent bypass", () => {
  assert.equal(DEFAULT_TTS_SETTINGS.provider, "neutts");
  assert.equal(DEFAULT_TTS_SETTINGS.voice, "nora");
  assert.equal(DEFAULT_TTS_SETTINGS.model, NEUTTS_MODEL_ID);
  assert.equal(STT_DEFAULT_MODELS.tinyasr, "tinyasr-v10");

  const patched = sanitizeSettingsPatch({
    stt: {
      provider: "tinyasr",
      tinyasrThreads: 12,
      allowCloudFallback: false,
      tinyasrLastLanguage: "en",
      tinyasrVariants: { uz: "uz-Cyrl" },
    },
    tts: { autoReadLiveInterview: true },
    speechStackSchemaVersion: 1,
  });
  assert.equal(patched.stt?.provider, "tinyasr");
  assert.equal(patched.stt?.tinyasrThreads, 4);
  assert.equal(patched.stt?.allowCloudFallback, false);
  assert.equal(patched.tts?.autoReadLiveInterview, true);
  assert.equal(patched.speechStackSchemaVersion, 1);

  assert.ok(validateTinyAsrTranscribeRequest({ audio: new Uint8Array(16), language: "auto" }));
  assert.equal(validateTinyAsrTranscribeRequest({ audio: new Uint8Array(3), language: "en" }), null);
  assert.ok(validateTinyAsrSessionStartRequest({ sessionId: "tiny-live-1", language: "en", lowCpu: true }));
  assert.equal(validateTinyAsrSessionStartRequest({ sessionId: "../bad", language: "en" }), null);
  assert.ok(validateTinyAsrSessionPush("tiny-live-1", new Uint8Array(16)));
  assert.equal(validateTinyAsrSessionId("bad/id"), null);

  // TinyASR is 100% local and must never be blocked by disabled external AI consent
  const restricted = createDefaultMasterProfile();
  restricted.contextSettings.allowExternalAiProcessing = false;
  assert.equal(
    evaluateCloudSttExternalConsent({ stt: { provider: "tinyasr", model: "tinyasr-v10", language: "auto" } }, restricted).action,
    "allow",
  );
});

test("LocalTinyAsrManager states, version guard, and NeuTTS lazy voice encoder flag", () => {
  const root = mkdtempSync(join(tmpdir(), "eave-tinyasr-mgr-"));
  try {
    const modelsDir = join(root, "tinyasr");
    const neuttsDir = join(root, "neutts");
    const voicesDir = join(neuttsDir, "voices");
    mkdirSync(modelsDir, { recursive: true });
    mkdirSync(voicesDir, { recursive: true });

    const fakeBin = join(root, "eave-tinyasr");
    const mgr = new LocalTinyAsrManager({
      getModelsDir: () => modelsDir,
      getBinaryPath: () => fakeBin,
    });
    assert.equal(mgr.getStatus().state, "runtime-missing");

    writeFileSync(fakeBin, "");
    assert.equal(mgr.getStatus().state, "not-installed");

    // Version newer than runtime (v99 > v10) must be ignored
    writeFileSync(join(modelsDir, "en-ru-uk.tzf"), Buffer.alloc(2048));
    writeFileSync(join(modelsDir, "silero_vad.onnx"), Buffer.alloc(2048));
    writeFileSync(
      join(modelsDir, "installed.json"),
      JSON.stringify({
        "en-ru-uk.tzf": {
          fileName: "en-ru-uk.tzf",
          url: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz",
          version: 99,
          bytes: 2048,
          installedAt: 1,
        },
        "silero_vad.onnx": {
          fileName: "silero_vad.onnx",
          url: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz",
          version: 10,
          bytes: 2048,
          installedAt: 1,
        },
      }),
    );
    assert.notEqual(mgr.getStatus().state, "ready", "Incompatible v99 pack must not be treated as ready");

    // NeuTTS core ready WITHOUT voice encoder -> voiceEncoderInstalled: false
    writeFileSync(join(neuttsDir, "neutts-backbone-q8_0.gguf"), Buffer.alloc(2048));
    writeFileSync(join(neuttsDir, "neutts-decoder-q8_0.gguf"), Buffer.alloc(2048));
    const pyStub = join(root, "python");
    const engDir = join(root, "eng");
    mkdirSync(engDir, { recursive: true });
    writeFileSync(join(engDir, "service.py"), "# stub\n");
    writeFileSync(pyStub, "");
    const nMgr = new LocalNeuTtsManager({
      getEngineDir: () => engDir,
      getModelsDir: () => neuttsDir,
      getVoicesDir: () => voicesDir,
      getPythonPath: () => pyStub,
    });
    const stNoEnc = nMgr.getStatus();
    assert.equal(stNoEnc.state, "ready");
    assert.equal(stNoEnc.voiceEncoderInstalled, false);

    // Add voice encoder -> voiceEncoderInstalled: true
    writeFileSync(join(neuttsDir, "neutts-voice-encoder-q8_0.gguf"), Buffer.alloc(2048));
    assert.equal(nMgr.getStatus().voiceEncoderInstalled, true);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("TtsController incremental Live Interview streaming queue flushes sentences and stops immediately on cancel", async () => {
  const spokenTexts: string[] = [];
  const ctrl = new TtsController({
    bridge: {
      speakChunk: async (req) => {
        spokenTexts.push(req.text);
        await new Promise((r) => setTimeout(r, 8));
        return { ok: true };
      },
      stopSystem: () => undefined,
      synthesizeCloud: async () => ({ ok: false }),
      cancelCloud: () => undefined,
      getStatus: async () => ({ systemBackendAvailable: true }),
    },
  });

  ctrl.startStreamingAnswer("live:stream:1:q1", {
    tts: { ...DEFAULT_TTS_SETTINGS, provider: "system", enabled: true },
  } as never);
  ctrl.pushStreamingDelta("live:stream:1:q1", "Start with the architecture overview. ");
  ctrl.pushStreamingDelta("live:stream:1:q1", "Then explain the trade-offs clearly.");
  ctrl.finishStreamingAnswer("live:stream:1:q1");
  await new Promise((r) => setTimeout(r, 60));

  assert.equal(spokenTexts.length, 2);
  assert.match(spokenTexts[0], /architecture overview/i);
  assert.match(spokenTexts[1], /trade-offs clearly/i);
  assert.equal(ctrl.getSnapshot().status, "idle");

  // Immediate interruption clears queued sentences
  ctrl.startStreamingAnswer("live:stream:2:q2", {
    tts: { ...DEFAULT_TTS_SETTINGS, provider: "system", enabled: true },
  } as never);
  ctrl.pushStreamingDelta("live:stream:2:q2", "First sentence that gets interrupted quickly. ");
  ctrl.pushStreamingDelta("live:stream:2:q2", "Second sentence that must never play.");
  ctrl.stop();
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(ctrl.getSnapshot().status, "idle");
  assert.ok(spokenTexts.length <= 3, "Interrupted streaming answer must drop queued sentences");
});

test("Real native TinyASR sidecar inference (runs when built binary + en model are installed locally)", async (t) => {
  const binPath = join(process.cwd(), "engine", "tinyasr", "bin", "eave-tinyasr");
  const modelsDir = join(homedir(), ".config", "eave", "models", "tinyasr");
  if (!existsSync(binPath) || !existsSync(join(modelsDir, "en-ru-uk.tzf"))) {
    t.skip("TinyASR binary or en-ru-uk.tzf model pack not installed locally");
    return;
  }
  const mgr = new LocalTinyAsrManager({
    getBinaryPath: () => binPath,
    getModelsDir: () => modelsDir,
  });
  try {
    const ver = await mgr.verify();
    assert.equal(ver.ok, true);
    assert.equal(mgr.getStatus().state, "ready");
    assert.ok(mgr.getStatus().helpersInstalled.vad);
  } finally {
    await mgr.shutdown();
  }
});
