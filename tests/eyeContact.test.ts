import test from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import type { ChildProcessByStdio } from "node:child_process";
import type { Readable, Writable } from "node:stream";
import {
  DEFAULT_EYE_CONTACT_SETTINGS,
  deriveEyeContactState,
  normalizeEyeContactSettings,
  type EyeContactSettings,
  type EyeContactStatus,
} from "../src/shared/eyeContact";
import { sanitizeSettingsPatch } from "../src/shared/ipcValidation";
import { buildSafeDiagnosticsExportBundle } from "../src/shared/diagnostics";
import { hasExecutableInPath } from "../src/main/audio/linuxSystemAudio";
import { EyeContactManager } from "../src/main/video/eyeContactManager";
import { mkdtempSync, writeFileSync, chmodSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function baseStatus(overrides: Partial<EyeContactStatus> = {}): EyeContactStatus {
  return {
    version: "2.0.0",
    enabled: true,
    preset: "balanced",
    mode: "geometric",
    neural_available: true,
    neural_loaded: false,
    segmenter_available: true,
    segmenter_loaded: false,
    model_loading: false,
    virtcam_active: true,
    virtcam_available: true,
    virtcam_device: "/dev/video10",
    virtcam_label: "OpenBroadcast",
    calibrating: false,
    calibrated: false,
    strength: 0.85,
    amplification: 1.0,
    attention_offset: 0.0,
    adaptive_neural: true,
    neural_interval: 2,
    camera_state: "idle",
    camera_index: 0,
    capturing: false,
    service_mode: "standby",
    standby_enabled: true,
    auto_sync_session: true,
    wake_reason: null,
    consumer_app: null,
    direct_webcam_app: null,
    metrics: {
      fps: { camera: 0, processed: 0, display: 0, virtcam: 0 },
      stages: {},
      dropped_frames: 0,
      neural_fallbacks: 0,
      cpu_percent: 1.2,
      memory_mb: 150,
    },
    ...overrides,
  };
}

class FakeEngineProc extends EventEmitter {
  stdin = new PassThrough();
  stdout = new PassThrough();
  stderr = new PassThrough();
  exitCode: number | null = null;
  signalCode: NodeJS.Signals | null = null;
  commands: Array<Record<string, unknown>> = [];
  private buf = "";

  constructor(private onCmd?: (msg: Record<string, unknown>, proc: FakeEngineProc) => void) {
    super();
    this.stdin.on("data", (chunk: Buffer) => {
      this.buf += chunk.toString("utf-8");
      const lines = this.buf.split("\n");
      this.buf = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const msg = JSON.parse(line) as Record<string, unknown>;
        this.commands.push(msg);
        if (this.onCmd) {
          this.onCmd(msg, this);
        }
      }
    });
  }

  emitJson(obj: Record<string, unknown>): void {
    this.stdout.write(`${JSON.stringify(obj)}\n`);
  }

  kill(sig?: NodeJS.Signals): boolean {
    this.signalCode = sig ?? "SIGTERM";
    this.exitCode = sig === "SIGKILL" ? 137 : 0;
    queueMicrotask(() => this.emit("exit", this.exitCode, this.signalCode));
    return true;
  }

  crash(code = 1): void {
    this.exitCode = code;
    this.emit("exit", code, null);
  }
}

test("EyeContact: deriveEyeContactState covers all 8 authoritative states", () => {
  assert.equal(
    deriveEyeContactState({
      connectionState: "disconnected",
      recovering: false,
      modelLoading: false,
      lastErrorCode: null,
      status: null,
    }),
    "disconnected",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "starting",
      recovering: false,
      modelLoading: false,
      lastErrorCode: null,
      status: null,
    }),
    "initializing",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "connected",
      recovering: false,
      modelLoading: false,
      lastErrorCode: null,
      status: baseStatus({ service_mode: "standby", capturing: false }),
    }),
    "standby",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "connected",
      recovering: false,
      modelLoading: false,
      lastErrorCode: null,
      status: baseStatus({ service_mode: "active", capturing: true, camera_state: "connected" }),
    }),
    "active",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "connected",
      recovering: false,
      modelLoading: true,
      lastErrorCode: null,
      status: baseStatus({ model_loading: true }),
    }),
    "model_loading",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "connected",
      recovering: false,
      modelLoading: false,
      lastErrorCode: "CAMERA_IN_USE",
      status: baseStatus(),
    }),
    "camera_unavailable",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "connected",
      recovering: false,
      modelLoading: false,
      lastErrorCode: "VIRTCAM_UNAVAILABLE",
      status: baseStatus({ virtcam_available: false }),
    }),
    "virtcam_unavailable",
  );
  assert.equal(
    deriveEyeContactState({
      connectionState: "error",
      recovering: true,
      modelLoading: false,
      lastErrorCode: "ENGINE_CRASHED",
      status: null,
    }),
    "recovering",
  );
});

test("EyeContact: sanitizeSettingsPatch validates bounds and strips unsafe fields", () => {
  const sanitized = sanitizeSettingsPatch({
    eyeContact: {
      enabled: true,
      standbyEnabled: false,
      autoSyncLiveInterview: true,
      cameraIndex: 2,
      virtcamDevice: "/dev/video10",
      preset: "ultra_low",
      mode: "neural",
      strength: 2.5,
      amplification: 0.2,
      attentionOffset: -1.5,
      neuralInterval: 12,
      calibrationOffset: { yaw: 0.12, pitch: -0.9 },
      unknownKey: "drop-me",
    },
  });
  const ec = sanitized.eyeContact!;
  assert.equal(ec.enabled, true);
  assert.equal(ec.standbyEnabled, false);
  assert.equal(ec.cameraIndex, 2);
  assert.equal(ec.preset, "ultra_low");
  assert.equal(ec.mode, "neural");
  assert.equal(ec.strength, 1);
  assert.equal(ec.amplification, 1);
  assert.equal(ec.attentionOffset, -0.5);
  assert.equal(ec.neuralInterval, 8);
  assert.equal(ec.calibrationOffset?.yaw, 0.12);
  assert.equal(ec.calibrationOffset?.pitch, -0.5);
  assert.equal("unknownKey" in (ec as Record<string, unknown>), false);

  const normalized = normalizeEyeContactSettings({ virtcamDevice: "bad\npath" });
  assert.equal(normalized.virtcamDevice, DEFAULT_EYE_CONTACT_SETTINGS.virtcamDevice);
});

test("EyeContact: diagnostics bundle includes safe telemetry and redacts secrets", () => {
  const bundle = buildSafeDiagnosticsExportBundle({
    appVersion: "0.1.0",
    platform: {
      platform: "linux",
      sessionType: "wayland",
      desktopEnv: "gnome",
      captureProtection: "unsupported",
      captureSummary: "unsupported",
      captureDetail: "unsupported",
      nativeContentProtection: false,
    },
    systemAudio: {
      available: true,
      backend: "pipewire-loopback",
      sourceLabel: "PipeWire",
      detail: "",
      requiresScreenSharePrompt: false,
    },
    eyeContact: {
      state: "active",
      available: true,
      preset: "balanced",
      mode: "geometric",
      virtcamActive: true,
      virtcamAvailable: true,
      cameraFps: 27.2,
      processedFps: 27.0,
      cpuPercent: 32.5,
      memoryMb: 162,
      lastErrorCode: "CAMERA_IN_USE",
      lastError: "Token sk-secret-1234567890abcdef failed",
    },
    snapshot: {
      health: {} as never,
      activeRequests: {} as never,
      recentRequests: [],
      benchmarks: [],
    },
    activeProviders: {
      llmProvider: "ollama",
      llmModel: "qwen2.5:14b",
      sttProvider: "local-whisper",
      sttLanguage: "en",
      ttsProvider: "system",
    },
    knownSecrets: ["sk-secret-1234567890abcdef"],
  });
  assert.equal(bundle.eyeContact?.state, "active");
  assert.equal(bundle.eyeContact?.processedFps, 27.0);
  assert.ok(!bundle.eyeContact?.lastError?.includes("sk-secret-1234567890abcdef"));
});

test("EyeContactManager: configure sync, async model_loading, camera errors, crash recovery, and clean shutdown", async () => {
  let savedSettings: EyeContactSettings = { ...DEFAULT_EYE_CONTACT_SETTINGS };
  const spawned: FakeEngineProc[] = [];
  let statusObj = baseStatus();

  const manager = new EyeContactManager({
    platform: "linux",
    recoveryBackoffMs: [20, 40],
    maxRecoveryAttempts: 2,
    requestTimeoutMs: 500,
    readyTimeoutMs: 500,
    getSettings: () => savedSettings,
    saveSettings: (patch) => {
      savedSettings = { ...savedSettings, ...patch };
    },
    resolvePaths: () => ({
      engineDir: "/fake/eye-contact",
      scriptPath: "/fake/eye-contact/service.py",
      modelsDir: "/fake/eye-contact/models",
      pythonPath: "/fake/python",
      dataDir: "/tmp/eave-ec-test",
      lockPath: "/tmp/eave-ec-test/engine.lock",
      engineSource: "workspace",
      pythonReady: true,
      available: true,
    }),
    spawnFn: (() => {
      const p = new FakeEngineProc((msg, proc) => {
        if (msg.cmd === "configure") {
          statusObj = { ...statusObj, preset: (msg.preset as EyeContactStatus["preset"]) ?? "balanced" };
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "set_mode" && msg.mode === "neural") {
          statusObj = { ...statusObj, model_loading: true };
          proc.emitJson({ event: "model_loading", loading: true, model: "deepwarp" });
          proc.emitJson({ id: msg.id, ok: true, model_loading: true, status: statusObj });
        } else if (msg.cmd === "start") {
          statusObj = { ...statusObj, capturing: true, service_mode: "active", wake_reason: "manual" };
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "stop") {
          statusObj = { ...statusObj, capturing: false, service_mode: "standby", wake_reason: null };
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "shutdown") {
          proc.emitJson({ id: msg.id, ok: true });
          proc.kill("SIGTERM");
        }
      });
      spawned.push(p);
      queueMicrotask(() => p.emitJson({ event: "ready", version: "2.0.0", status: statusObj }));
      return p as unknown as ChildProcessByStdio<Writable, Readable, Readable>;
    }) as typeof import("node:child_process").spawn,
  });

  await manager.initAutoStandby();
  assert.equal(manager.getSnapshot().state, "standby");
  assert.equal(spawned[0].commands[0]?.cmd, "configure");

  const modeRes = await manager.setMode("neural");
  assert.equal(modeRes.ok, true);
  assert.equal(modeRes.modelLoading, true);
  assert.equal(manager.getSnapshot().state, "model_loading");
  assert.equal(savedSettings.mode, "neural");

  // Simulate model finish
  statusObj = { ...statusObj, model_loading: false, mode: "neural", neural_loaded: true };
  spawned[0].emitJson({ event: "model_loading", loading: false, loaded: true, model: "deepwarp" });
  spawned[0].emitJson({ event: "metrics", data: statusObj });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(manager.getSnapshot().state, "standby");

  // Start -> active
  await manager.start();
  assert.equal(manager.getSnapshot().state, "active");

  // Simulate crash -> recovering -> automatic respawn & restore active
  const observedStates: string[] = [];
  const off = manager.subscribe((s) => observedStates.push(s.state));
  spawned[0].crash(137);
  assert.equal(manager.getSnapshot().state, "recovering");
  await new Promise((r) => setTimeout(r, 90));
  off();
  assert.ok(spawned.length >= 2, "Expected automatic respawn after crash");
  assert.ok(observedStates.includes("recovering"));

  // Clean shutdown
  await manager.shutdown();
  assert.equal(manager.getSnapshot().state, "disconnected");
});

test("EyeContactManager: preview_frame fast path does not spam status listeners", async () => {
  let savedSettings: EyeContactSettings = { ...DEFAULT_EYE_CONTACT_SETTINGS };
  const spawned: FakeEngineProc[] = [];
  let statusObj = baseStatus();

  const manager = new EyeContactManager({
    platform: "linux",
    requestTimeoutMs: 500,
    readyTimeoutMs: 500,
    getSettings: () => savedSettings,
    saveSettings: (patch) => {
      savedSettings = { ...savedSettings, ...patch };
    },
    resolvePaths: () => ({
      engineDir: "/fake/eye-contact",
      scriptPath: "/fake/eye-contact/service.py",
      modelsDir: "/fake/eye-contact/models",
      pythonPath: "/fake/python",
      dataDir: "/tmp/eave-ec-preview-test",
      lockPath: "/tmp/eave-ec-preview-test/engine.lock",
      engineSource: "workspace",
      pythonReady: true,
      available: true,
    }),
    spawnFn: (() => {
      const p = new FakeEngineProc((msg, proc) => {
        if (msg.cmd === "configure") {
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "set_preview") {
          statusObj = { ...statusObj, preview_active: Boolean(msg.enabled) };
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "shutdown") {
          proc.emitJson({ id: msg.id, ok: true });
          proc.kill("SIGTERM");
        }
      });
      spawned.push(p);
      queueMicrotask(() => p.emitJson({ event: "ready", version: "2.0.0", status: statusObj }));
      return p as unknown as ChildProcessByStdio<Writable, Readable, Readable>;
    }) as typeof import("node:child_process").spawn,
  });

  await manager.initAutoStandby();

  let statusEvents = 0;
  const previewFrames: Array<{ jpeg: string; compare: boolean; mirror: boolean; width: number; height: number; yaw: number }> = [];
  const offStatus = manager.subscribe(() => {
    statusEvents += 1;
  });
  const offPreview = manager.subscribePreview((frame) => {
    previewFrames.push({
      jpeg: frame.jpeg,
      compare: frame.compare,
      mirror: frame.mirror,
      width: frame.width,
      height: frame.height,
      yaw: frame.gaze.yaw,
    });
  });

  const startRes = await manager.setPreview(true, { compare: true, mirror: true, fps: 10 });
  assert.equal(startRes.ok, true);
  assert.equal(manager.getSnapshot().previewActive, true);
  assert.equal(spawned[0].commands.at(-1)?.cmd, "set_preview");
  assert.equal(spawned[0].commands.at(-1)?.compare, true);
  assert.equal(spawned[0].commands.at(-1)?.fps, 10);

  const baselineStatusEvents = statusEvents;
  for (let i = 0; i < 5; i += 1) {
    spawned[0].emitJson({
      event: "preview_frame",
      jpeg: `ZmFrZS0ke2l9`,
      compare: true,
      mirror: true,
      width: 640,
      height: 240,
      gaze: { face_detected: true, blinking: false, looking_at_camera: true, yaw: 0.05, pitch: -0.02 },
    });
  }
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(previewFrames.length, 5);
  assert.equal(previewFrames[0].width, 640);
  assert.equal(previewFrames[0].height, 240);
  assert.equal(previewFrames[0].yaw, 0.05);
  assert.equal(statusEvents, baselineStatusEvents, "preview_frame must not trigger status listeners");

  const stopRes = await manager.setPreview(false, { stopCapture: true });
  assert.equal(stopRes.ok, true);
  assert.equal(manager.getSnapshot().previewActive, false);
  assert.equal(spawned[0].commands.at(-1)?.stop_capture, true);

  offStatus();
  offPreview();
  await manager.shutdown();
});

test("EyeContactManager: training lifecycle emits progress, persists neural mode on completion, and supports cancel/reset", async () => {
  let savedSettings: EyeContactSettings = { ...DEFAULT_EYE_CONTACT_SETTINGS, mode: "geometric" };
  const spawned: FakeEngineProc[] = [];
  let statusObj = baseStatus({
    mode: "geometric",
    neural_model_info: {
      source: "bundled",
      path: "/fake/eye-contact/models/gaze_correction.pth",
    },
  });

  const manager = new EyeContactManager({
    platform: "linux",
    requestTimeoutMs: 500,
    readyTimeoutMs: 500,
    getSettings: () => savedSettings,
    saveSettings: (patch) => {
      savedSettings = { ...savedSettings, ...patch };
    },
    resolvePaths: () => ({
      engineDir: "/fake/eye-contact",
      scriptPath: "/fake/eye-contact/service.py",
      modelsDir: "/fake/eye-contact/models",
      pythonPath: "/fake/python",
      dataDir: "/tmp/eave-ec-train-test",
      lockPath: "/tmp/eave-ec-train-test/engine.lock",
      engineSource: "workspace",
      pythonReady: true,
      available: true,
    }),
    spawnFn: (() => {
      const p = new FakeEngineProc((msg, proc) => {
        if (msg.cmd === "configure") {
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "train_start") {
          statusObj = { ...statusObj, training_active: true, preview_active: true };
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "train_cancel") {
          statusObj = { ...statusObj, training_active: false };
          proc.emitJson({ event: "training_progress", phase: "cancelled", progress: 0, message: "Cancelled" });
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "train_reset_model") {
          statusObj = {
            ...statusObj,
            neural_model_info: {
              source: "bundled",
              path: "/fake/eye-contact/models/gaze_correction.pth",
            },
          };
          proc.emitJson({ id: msg.id, ok: true, status: statusObj });
        } else if (msg.cmd === "shutdown") {
          proc.emitJson({ id: msg.id, ok: true });
          proc.kill("SIGTERM");
        }
      });
      spawned.push(p);
      queueMicrotask(() => p.emitJson({ event: "ready", version: "2.0.0", status: statusObj }));
      return p as unknown as ChildProcessByStdio<Writable, Readable, Readable>;
    }) as typeof import("node:child_process").spawn,
  });

  await manager.initAutoStandby();

  const phases: string[] = [];
  const offTrain = manager.subscribeTraining((progress) => phases.push(progress.phase));

  const startRes = await manager.trainStart({ mode: "append" });
  assert.equal(startRes.ok, true);
  assert.equal(manager.getSnapshot().previewActive, true);
  assert.equal(spawned[0].commands.at(-1)?.cmd, "train_start");
  assert.equal(spawned[0].commands.at(-1)?.mode, "append");

  spawned[0].emitJson({
    event: "training_progress",
    phase: "collecting",
    progress: 0.25,
    step: "Follow the dot — look LEFT",
    step_index: 2,
    total_steps: 6,
    target: { x: 0.08, y: 0.5 },
    quality_hint: "ok",
    coverage: { center: 20, left: 10, right: 0, up: 0, down: 0 },
    remaining_s: 3.0,
    pairs: 30,
    message: "Collecting gaze samples…",
  });
  spawned[0].emitJson({
    event: "training_progress",
    phase: "training",
    progress: 0.85,
    pairs: 120,
    epoch: 20,
    total_epochs: 35,
    message: "Fine-tuning personal model…",
  });
  spawned[0].emitJson({
    event: "training_progress",
    phase: "completed",
    progress: 1.0,
    pairs: 120,
    val_loss: 0.012,
    baseline_loss: 0.025,
    improvement_pct: 52.0,
    sharpness_ratio: 0.88,
    quality_grade: "excellent",
    coverage: { center: 24, left: 24, right: 24, up: 24, down: 24 },
    calibration_offset: { yaw: 0.04, pitch: -0.02 },
    message: "Personal neural model ready.",
  });
  await new Promise((r) => setTimeout(r, 15));

  assert.deepEqual(phases, ["collecting", "training", "completed"]);
  assert.equal(savedSettings.mode, "neural", "completed training should persist mode=neural");
  assert.deepEqual(savedSettings.calibrationOffset, { yaw: 0.04, pitch: -0.02 });
  assert.equal(manager.getSnapshot().training?.phase, "completed");
  assert.equal(manager.getSnapshot().training?.quality_grade, "excellent");
  assert.equal(manager.getSnapshot().training?.improvement_pct, 52.0);
  assert.equal(manager.getSnapshot().training?.sharpness_ratio, 0.88);
  assert.equal(manager.getSnapshot().training?.coverage?.center, 24);

  const cancelRes = await manager.trainCancel();
  assert.equal(cancelRes.ok, true);
  assert.equal(phases.at(-1), "cancelled");

  const resetRes = await manager.trainResetModel();
  assert.equal(resetRes.ok, true);
  assert.equal(spawned[0].commands.at(-1)?.cmd, "train_reset_model");

  offTrain();
  await manager.shutdown();
});

test("linuxSystemAudio: hasExecutableInPath resolves executable without spawning which", () => {
  const dir = mkdtempSync(join(tmpdir(), "eave-path-test-"));
  try {
    const bin = join(dir, "fake-pw-record");
    writeFileSync(bin, "#!/bin/sh\nexit 0\n");
    chmodSync(bin, 0o755);
    assert.equal(hasExecutableInPath("fake-pw-record", dir), true);
    assert.equal(hasExecutableInPath("missing-bin-xyz", dir), false);
    assert.equal(hasExecutableInPath(bin, ""), true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
