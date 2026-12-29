import { spawn, type ChildProcessByStdio } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface, type Interface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import type { SafeEyeContactDiagnostics } from "../../shared/diagnostics";
import {
  DEFAULT_EYE_CONTACT_SETTINGS,
  deriveEyeContactState,
  normalizeEyeContactSettings,
  type EyeContactCalibrationOffset,
  type EyeContactConnectionState,
  type EyeContactDeviceList,
  type EyeContactMode,
  type EyeContactOperationResult,
  type EyeContactParamsPatch,
  type EyeContactPreset,
  type EyeContactPreviewFrame,
  type EyeContactPreviewOptions,
  type EyeContactRuntimeInfo,
  type EyeContactSettings,
  type EyeContactStateSnapshot,
  type EyeContactStatus,
  type EyeContactTrainingCoverage,
  type EyeContactTrainingMode,
  type EyeContactTrainingProgress,
} from "../../shared/eyeContact";
import { sanitizeErrorText } from "../../shared/feedback";

const REQUEST_TIMEOUT_MS = 12_000;
const READY_TIMEOUT_MS = 60_000;
const MAX_RECOVERY_ATTEMPTS = 3;
const RECOVERY_BACKOFF_MS = [1_500, 3_000, 6_000] as const;
const STABLE_UPTIME_RESET_MS = 15_000;

export interface EyeContactRuntimePaths {
  engineDir: string;
  scriptPath: string;
  modelsDir: string;
  pythonPath: string;
  dataDir: string;
  lockPath: string;
  engineSource: EyeContactRuntimeInfo["engineSource"];
  pythonReady: boolean;
  available: boolean;
}

export interface EyeContactSettingsHooks {
  getSettings: () => EyeContactSettings;
  saveSettings: (patch: Partial<EyeContactSettings>) => void;
}

export interface EyeContactManagerOptions {
  resolvePaths?: () => EyeContactRuntimePaths;
  spawnFn?: typeof spawn;
  getSettings?: () => EyeContactSettings;
  saveSettings?: (patch: Partial<EyeContactSettings>) => void;
  platform?: NodeJS.Platform;
  recoveryBackoffMs?: readonly number[];
  maxRecoveryAttempts?: number;
  requestTimeoutMs?: number;
  readyTimeoutMs?: number;
}

interface PendingRequest {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

let userDataDirResolver: (() => string) | null = null;
let isPackagedResolver: (() => boolean) | null = null;
let resourcesPathResolver: (() => string) | null = null;
let settingsHooks: EyeContactSettingsHooks | null = null;

export function registerEyeContactUserDataDirResolver(fn: () => string): void {
  userDataDirResolver = fn;
}

export function registerEyeContactEnvResolvers(opts: {
  isPackaged: () => boolean;
  resourcesPath: () => string;
}): void {
  isPackagedResolver = opts.isPackaged;
  resourcesPathResolver = opts.resourcesPath;
}

export function registerEyeContactSettingsHooks(hooks: EyeContactSettingsHooks): void {
  settingsHooks = hooks;
}

function getPlatformSupportNote(platform: NodeJS.Platform): {
  support: EyeContactRuntimeInfo["platformSupport"];
  note: string;
} {
  if (platform === "linux") {
    return {
      support: "native-loopback",
      note: "Uses V4L2 loopback (v4l2loopback) for native virtual camera output and low-overhead standby detection.",
    };
  }
  if (platform === "win32") {
    return {
      support: "external-virtcam",
      note: "Requires a Windows virtual camera driver (such as OBS Virtual Camera). Standby consumer detection is Linux-only.",
    };
  }
  if (platform === "darwin") {
    return {
      support: "external-virtcam",
      note: "Requires OBS Virtual Camera on macOS. Native macOS CMIOExtension support is planned as a separate milestone.",
    };
  }
  return {
    support: "unsupported",
    note: "Virtual camera output is not supported on this platform.",
  };
}

function isProcessAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function isVerifiedEyeContactPid(pid: number): boolean {
  if (process.platform !== "linux" || !isProcessAlive(pid)) return false;
  try {
    const cmdline = readFileSync(`/proc/${pid}/cmdline`, "utf-8");
    return cmdline.includes("service.py") || cmdline.includes("engine_service.py");
  } catch {
    return false;
  }
}

function pythonVenvPath(baseDir: string, platform: NodeJS.Platform = process.platform): string {
  return platform === "win32"
    ? join(baseDir, "Scripts", "python.exe")
    : join(baseDir, "bin", "python");
}

/**
 * Resolves the embedded Eave Eye Contact engine path and Python runtime without
 * relying on hardcoded developer home directories when packaged.
 */
export function resolveEyeContactPaths(
  platform: NodeJS.Platform = process.platform,
): EyeContactRuntimePaths {
  const isPackaged = isPackagedResolver?.() ?? false;
  const resourcesPath = resourcesPathResolver?.() ?? "";
  const userData = userDataDirResolver?.() || join(homedir(), ".eave");
  const dataDir = join(userData, "eye-contact");
  const lockPath = join(dataDir, "engine.lock");

  const envEngineDir = process.env.EAVE_EYE_CONTACT_DIR?.trim();
  const candidates: Array<{ dir: string; source: EyeContactRuntimeInfo["engineSource"] }> = [];
  if (envEngineDir) {
    candidates.push({ dir: envEngineDir, source: "override" });
  }
  if (isPackaged && resourcesPath) {
    candidates.push({ dir: join(resourcesPath, "eye-contact"), source: "bundled" });
  }
  candidates.push({ dir: join(process.cwd(), "engine", "eye-contact"), source: "workspace" });
  candidates.push({ dir: resolve(__dirname, "../../engine/eye-contact"), source: "workspace" });

  let engineDir = candidates[0]?.dir ?? join(process.cwd(), "engine", "eye-contact");
  let engineSource: EyeContactRuntimeInfo["engineSource"] = "missing";
  let scriptPath = join(engineDir, "service.py");

  for (const c of candidates) {
    const candidateScript = join(c.dir, "service.py");
    if (existsSync(candidateScript)) {
      engineDir = c.dir;
      scriptPath = candidateScript;
      engineSource = c.source;
      break;
    }
  }

  const modelsDir = join(engineDir, "models");

  const envPy = process.env.EAVE_EYE_CONTACT_PYTHON?.trim();
  const pyCandidates: string[] = [];
  if (envPy) pyCandidates.push(envPy);
  pyCandidates.push(pythonVenvPath(join(engineDir, ".venv"), platform));
  pyCandidates.push(pythonVenvPath(join(dataDir, "venv"), platform));
  if (isPackaged && resourcesPath) {
    pyCandidates.push(pythonVenvPath(join(resourcesPath, "eye-contact", "runtime"), platform));
  }
  if (!isPackaged) {
    // Dev-only read-only fallback to existing local virtualenv while lean venv is optional.
    pyCandidates.push(pythonVenvPath(join(homedir(), "Documents", "Open-Broadcast", ".venv"), platform));
  }

  let pythonPath = platform === "win32" ? "python" : "python3";
  let pythonReady = false;
  for (const p of pyCandidates) {
    if (p && existsSync(p)) {
      pythonPath = p;
      pythonReady = true;
      break;
    }
  }
  if (!pythonReady && !isPackaged) {
    // Allow PATH python3 fallback in dev.
    pythonReady = existsSync("/usr/bin/python3") || existsSync("/usr/local/bin/python3");
  }

  return {
    engineDir,
    scriptPath,
    modelsDir,
    pythonPath,
    dataDir,
    lockPath,
    engineSource,
    pythonReady,
    available: engineSource !== "missing" && existsSync(scriptPath),
  };
}

function buildConfigPayload(settings: EyeContactSettings): Record<string, unknown> {
  return {
    enabled: settings.enabled,
    standby_enabled: settings.standbyEnabled,
    auto_sync_session: settings.autoSyncLiveInterview,
    camera_index: settings.cameraIndex,
    virtcam_device: settings.virtcamDevice,
    preset: settings.preset,
    mode: settings.mode,
    strength: settings.strength,
    amplification: settings.amplification,
    attention_offset: settings.attentionOffset,
    adaptive_neural: settings.adaptiveNeural,
    neural_interval: settings.neuralInterval,
    calibration_offset: {
      yaw: settings.calibrationOffset.yaw,
      pitch: settings.calibrationOffset.pitch,
    },
  };
}

/**
 * Single authoritative main-process supervisor for Eave's embedded Eye Contact engine.
 * Owns lifecycle, settings sync, 8-state derivation, hold arbitration, crash recovery,
 * stale-lock cleanup, and safe diagnostics summaries.
 */
export class EyeContactManager {
  private proc: ChildProcessByStdio<Writable, Readable, Readable> | null = null;
  private rl: Interface | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private listeners = new Set<(snapshot: EyeContactStateSnapshot) => void>();
  private previewListeners = new Set<(frame: EyeContactPreviewFrame) => void>();
  private trainingListeners = new Set<(progress: EyeContactTrainingProgress) => void>();
  private readyPromise: Promise<void> | null = null;
  private shutdownPromise: Promise<void> | null = null;
  private recoveryTimer: ReturnType<typeof setTimeout> | null = null;
  private stableTimer: ReturnType<typeof setTimeout> | null = null;

  private intentionalShutdown = false;
  private recovering = false;
  private recoveryAttempt = 0;
  private desiredActive = false;
  private desiredSessionActive = false;
  private modelLoading = false;
  private previewActive = false;
  private training: EyeContactTrainingProgress | null = null;
  private connectionState: EyeContactConnectionState = "disconnected";
  private engineVersion: string | undefined;
  private lastError: string | null = null;
  private lastErrorCode: string | null = null;
  private directWebcamAlert: EyeContactStateSnapshot["directWebcamAlert"] = null;
  private status: EyeContactStatus | null = null;

  private readonly resolvePathsFn: () => EyeContactRuntimePaths;
  private readonly spawnFn: typeof spawn;
  private readonly getSettingsFn: () => EyeContactSettings;
  private readonly saveSettingsFn: (patch: Partial<EyeContactSettings>) => void;
  private readonly platform: NodeJS.Platform;
  private readonly recoveryBackoffMs: readonly number[];
  private readonly maxRecoveryAttempts: number;
  private readonly requestTimeoutMs: number;
  private readonly readyTimeoutMs: number;

  constructor(opts: EyeContactManagerOptions = {}) {
    this.platform = opts.platform ?? process.platform;
    this.resolvePathsFn = opts.resolvePaths ?? (() => resolveEyeContactPaths(this.platform));
    this.spawnFn = opts.spawnFn ?? spawn;
    this.getSettingsFn =
      opts.getSettings ??
      (() =>
        settingsHooks
          ? normalizeEyeContactSettings(settingsHooks.getSettings(), DEFAULT_EYE_CONTACT_SETTINGS)
          : { ...DEFAULT_EYE_CONTACT_SETTINGS });
    this.saveSettingsFn =
      opts.saveSettings ??
      ((patch) => {
        settingsHooks?.saveSettings(patch);
      });
    this.recoveryBackoffMs = opts.recoveryBackoffMs ?? RECOVERY_BACKOFF_MS;
    this.maxRecoveryAttempts = opts.maxRecoveryAttempts ?? MAX_RECOVERY_ATTEMPTS;
    this.requestTimeoutMs = opts.requestTimeoutMs ?? REQUEST_TIMEOUT_MS;
    this.readyTimeoutMs = opts.readyTimeoutMs ?? READY_TIMEOUT_MS;
  }

  public isRunning(): boolean {
    return this.proc !== null;
  }

  private buildRuntimeInfo(paths: EyeContactRuntimePaths): EyeContactRuntimeInfo {
    const plat = getPlatformSupportNote(this.platform);
    return {
      engineSource: paths.engineSource,
      pythonReady: paths.pythonReady,
      modelsVerified: this.status?.models_verified ?? existsSync(join(paths.modelsDir, "weights", "face_landmarker.task")),
      missingModels: this.status?.missing_models ?? [],
      platformSupport: plat.support,
      platformNote: plat.note,
      virtcamLabel: this.status?.virtcam_label ?? null,
    };
  }

  public getSnapshot(): EyeContactStateSnapshot {
    const paths = this.resolvePathsFn();
    const state = deriveEyeContactState({
      connectionState: this.connectionState,
      recovering: this.recovering,
      modelLoading: this.modelLoading,
      lastErrorCode: this.lastErrorCode,
      status: this.status,
    });
    return {
      state,
      connectionState: this.connectionState,
      available: paths.available,
      engineVersion: this.engineVersion,
      lastError: this.lastError,
      lastErrorCode: this.lastErrorCode,
      modelLoading: this.modelLoading,
      previewActive: this.previewActive,
      training: this.training,
      recoveryAttempt: this.recoveryAttempt,
      maxRecoveryAttempts: this.maxRecoveryAttempts,
      runtimeInfo: this.buildRuntimeInfo(paths),
      directWebcamAlert: this.directWebcamAlert,
      status: this.status,
    };
  }

  public getDiagnosticsSummary(): SafeEyeContactDiagnostics {
    const snap = this.getSnapshot();
    const s = snap.status;
    return {
      state: snap.state,
      available: snap.available,
      preset: s?.preset ?? null,
      mode: s?.mode ?? null,
      virtcamActive: Boolean(s?.virtcam_active),
      virtcamAvailable: s?.virtcam_available ?? false,
      cameraFps: s?.metrics?.fps?.camera ?? null,
      processedFps: s?.metrics?.fps?.processed ?? null,
      cpuPercent: s?.metrics?.cpu_percent ?? null,
      memoryMb: s?.metrics?.memory_mb ?? null,
      lastErrorCode: snap.lastErrorCode,
      lastError: snap.lastError,
    };
  }

  public subscribe(listener: (snapshot: EyeContactStateSnapshot) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  public subscribePreview(listener: (frame: EyeContactPreviewFrame) => void): () => void {
    this.previewListeners.add(listener);
    return () => {
      this.previewListeners.delete(listener);
    };
  }

  public subscribeTraining(listener: (progress: EyeContactTrainingProgress) => void): () => void {
    this.trainingListeners.add(listener);
    return () => {
      this.trainingListeners.delete(listener);
    };
  }

  private emitPreview(frame: EyeContactPreviewFrame): void {
    for (const cb of this.previewListeners) {
      try {
        cb(frame);
      } catch {
        // Isolate preview subscriber errors.
      }
    }
  }

  private emitTraining(progress: EyeContactTrainingProgress): void {
    this.training = progress;
    for (const cb of this.trainingListeners) {
      try {
        cb(progress);
      } catch {
        // Isolate training subscriber errors.
      }
    }
  }

  private emit(): void {
    const snap = this.getSnapshot();
    for (const cb of this.listeners) {
      try {
        cb(snap);
      } catch {
        // Isolate subscriber errors so engine supervision stays healthy.
      }
    }
  }

  private clearTimers(): void {
    if (this.recoveryTimer) {
      clearTimeout(this.recoveryTimer);
      this.recoveryTimer = null;
    }
    if (this.stableTimer) {
      clearTimeout(this.stableTimer);
      this.stableTimer = null;
    }
  }

  private rejectAllPending(reason: string): void {
    for (const [id, entry] of this.pending.entries()) {
      clearTimeout(entry.timer);
      entry.reject(new Error(reason));
      this.pending.delete(id);
    }
  }

  private persistPatch(patch: Partial<EyeContactSettings>): void {
    try {
      this.saveSettingsFn(patch);
    } catch {
      // Never break live camera handling if settings persistence fails temporarily.
    }
  }

  private scheduleStableReset(): void {
    if (this.stableTimer) clearTimeout(this.stableTimer);
    this.stableTimer = setTimeout(() => {
      this.recoveryAttempt = 0;
      this.stableTimer = null;
    }, STABLE_UPTIME_RESET_MS);
    if (typeof this.stableTimer.unref === "function") this.stableTimer.unref();
  }

  private scheduleRecovery(): void {
    if (this.intentionalShutdown || this.recoveryTimer) return;
    if (this.recoveryAttempt >= this.maxRecoveryAttempts) {
      this.recovering = false;
      this.connectionState = "error";
      this.lastErrorCode = "RECOVERY_EXHAUSTED";
      this.lastError = "Eye Contact stopped unexpectedly and could not restart automatically. Use Restart engine to try again.";
      this.emit();
      return;
    }

    const delay =
      this.recoveryBackoffMs[
        Math.min(this.recoveryAttempt, this.recoveryBackoffMs.length - 1)
      ] ?? 3000;
    this.recoveryAttempt += 1;
    this.recovering = true;
    this.connectionState = "error";
    this.lastErrorCode = "ENGINE_CRASHED";
    this.lastError = `Eye Contact interrupted. Restarting automatically (attempt ${this.recoveryAttempt}/${this.maxRecoveryAttempts})…`;
    this.emit();

    this.recoveryTimer = setTimeout(() => {
      this.recoveryTimer = null;
      if (this.intentionalShutdown) return;
      void (async () => {
        try {
          await this.ensureSpawned();
          this.recovering = false;
          if (this.desiredActive) {
            await this.sendCommand("start", {});
          } else if (this.desiredSessionActive) {
            await this.sendCommand("set_session_active", { active: true });
          }
          this.emit();
        } catch {
          // Next exit/error will drive subsequent bounded backoff or exhaust cleanly.
          if (this.recoveryAttempt >= this.maxRecoveryAttempts) {
            this.recovering = false;
            this.emit();
          }
        }
      })();
    }, delay);
    if (typeof this.recoveryTimer.unref === "function") this.recoveryTimer.unref();
  }

  private async ensureSpawned(): Promise<void> {
    if (this.proc && this.connectionState === "connected") {
      return;
    }
    if (this.readyPromise) {
      return this.readyPromise;
    }

    const paths = this.resolvePathsFn();
    if (!paths.available) {
      this.connectionState = "error";
      this.recovering = false;
      this.lastErrorCode = "ENGINE_NOT_FOUND";
      this.lastError = "Eave Eye Contact engine files were not found in this installation.";
      this.emit();
      throw new Error(this.lastError);
    }

    try {
      mkdirSync(paths.dataDir, { recursive: true, mode: 0o700 });
    } catch {
      // Non-fatal if already writable or mocked in tests.
    }

    this.intentionalShutdown = false;
    this.connectionState = "starting";
    this.lastError = null;
    this.lastErrorCode = null;
    this.emit();

    this.readyPromise = new Promise<void>((resolveReady, rejectReady) => {
      let settled = false;
      let sawAlreadyRunning = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          this.readyPromise = null;
          this.forceKill();
          this.connectionState = "error";
          this.recovering = false;
          this.lastErrorCode = "READY_TIMEOUT";
          this.lastError = "Timed out waiting for Eye Contact engine startup.";
          this.emit();
          rejectReady(new Error(this.lastError));
        }
      }, this.readyTimeoutMs);

      const child = this.spawnFn(
        paths.pythonPath,
        [paths.scriptPath, "--data-dir", paths.dataDir, "--models-dir", paths.modelsDir],
        {
          cwd: paths.engineDir,
          stdio: ["pipe", "pipe", "pipe"],
          env: { ...process.env, PYTHONUNBUFFERED: "1" },
        },
      ) as ChildProcessByStdio<Writable, Readable, Readable>;
      this.proc = child;

      const rl = createInterface({ input: child.stdout });
      this.rl = rl;

      rl.on("line", (rawLine) => {
        const line = rawLine.trim();
        if (!line) return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(line) as Record<string, unknown>;
        } catch {
          return;
        }

        if (msg.event === "ready") {
          this.connectionState = "connected";
          this.recovering = false;
          this.engineVersion = typeof msg.version === "string" ? msg.version : undefined;
          this.status = (msg.status as EyeContactStatus) ?? null;
          this.modelLoading = Boolean(this.status?.model_loading);
          this.lastError = null;
          this.lastErrorCode = null;
          this.scheduleStableReset();

          // Push Eave's authoritative settings immediately on engine ready.
          const settings = this.getSettingsFn();
          void this.sendCommand("configure", buildConfigPayload(settings))
            .then((cfgResp) => {
              if (cfgResp.status && typeof cfgResp.status === "object") {
                this.status = cfgResp.status as EyeContactStatus;
                this.modelLoading = Boolean(this.status.model_loading);
              }
              this.emit();
            })
            .catch(() => {
              this.emit();
            })
            .finally(() => {
              if (!settled) {
                settled = true;
                clearTimeout(timer);
                this.readyPromise = null;
                resolveReady();
              }
            });
          return;
        }

        if (msg.event === "preview_frame" && typeof msg.jpeg === "string") {
          // Dedicated fast path: never spam status listeners, tray, or diagnostics.
          this.emitPreview({
            jpeg: msg.jpeg,
            compare: Boolean(msg.compare),
            mirror: Boolean(msg.mirror),
            width: typeof msg.width === "number" ? msg.width : 640,
            height: typeof msg.height === "number" ? msg.height : 480,
            gaze:
              msg.gaze && typeof msg.gaze === "object"
                ? {
                    face_detected: Boolean((msg.gaze as Record<string, unknown>).face_detected),
                    blinking: Boolean((msg.gaze as Record<string, unknown>).blinking),
                    looking_at_camera: Boolean(
                      (msg.gaze as Record<string, unknown>).looking_at_camera,
                    ),
                    yaw:
                      typeof (msg.gaze as Record<string, unknown>).yaw === "number"
                        ? ((msg.gaze as Record<string, unknown>).yaw as number)
                        : 0,
                    pitch:
                      typeof (msg.gaze as Record<string, unknown>).pitch === "number"
                        ? ((msg.gaze as Record<string, unknown>).pitch as number)
                        : 0,
                  }
                : {
                    face_detected: false,
                    blinking: false,
                    looking_at_camera: false,
                    yaw: 0,
                    pitch: 0,
                  },
          });
          return;
        }

        if (msg.event === "training_progress" && typeof msg.phase === "string") {
          const rawCov = msg.coverage && typeof msg.coverage === "object" ? (msg.coverage as Record<string, unknown>) : null;
          const coverage: EyeContactTrainingCoverage | undefined = rawCov
            ? {
                center: typeof rawCov.center === "number" ? rawCov.center : 0,
                left: typeof rawCov.left === "number" ? rawCov.left : 0,
                right: typeof rawCov.right === "number" ? rawCov.right : 0,
                up: typeof rawCov.up === "number" ? rawCov.up : 0,
                down: typeof rawCov.down === "number" ? rawCov.down : 0,
              }
            : undefined;
          const rawTarget = msg.target && typeof msg.target === "object" ? (msg.target as Record<string, unknown>) : null;
          const target =
            rawTarget && typeof rawTarget.x === "number" && typeof rawTarget.y === "number"
              ? { x: rawTarget.x, y: rawTarget.y }
              : undefined;
          const rawCal =
            msg.calibration_offset && typeof msg.calibration_offset === "object"
              ? (msg.calibration_offset as Record<string, unknown>)
              : null;
          const calibrationOffset =
            rawCal && typeof rawCal.yaw === "number" && typeof rawCal.pitch === "number"
              ? { yaw: rawCal.yaw, pitch: rawCal.pitch }
              : undefined;
          const rawGrade = msg.quality_grade;
          const qualityGrade =
            rawGrade === "excellent" || rawGrade === "good" || rawGrade === "fair"
              ? rawGrade
              : undefined;

          const progress: EyeContactTrainingProgress = {
            phase: msg.phase as EyeContactTrainingProgress["phase"],
            progress: typeof msg.progress === "number" ? msg.progress : 0,
            message: typeof msg.message === "string" ? msg.message : "",
            ...(typeof msg.step === "string" ? { step: msg.step } : {}),
            ...(typeof msg.step_index === "number" ? { step_index: msg.step_index } : {}),
            ...(typeof msg.total_steps === "number" ? { total_steps: msg.total_steps } : {}),
            ...(target ? { target } : {}),
            ...(typeof msg.remaining_s === "number" ? { remaining_s: msg.remaining_s } : {}),
            ...(typeof msg.pairs === "number" ? { pairs: msg.pairs } : {}),
            ...(coverage ? { coverage } : {}),
            ...(typeof msg.quality_hint === "string" ? { quality_hint: msg.quality_hint } : {}),
            ...(typeof msg.epoch === "number" ? { epoch: msg.epoch } : {}),
            ...(typeof msg.total_epochs === "number" ? { total_epochs: msg.total_epochs } : {}),
            ...(typeof msg.val_loss === "number" ? { val_loss: msg.val_loss } : {}),
            ...(typeof msg.baseline_loss === "number" ? { baseline_loss: msg.baseline_loss } : {}),
            ...(typeof msg.improvement_pct === "number" ? { improvement_pct: msg.improvement_pct } : {}),
            ...(typeof msg.sharpness_ratio === "number" ? { sharpness_ratio: msg.sharpness_ratio } : {}),
            ...(qualityGrade ? { quality_grade: qualityGrade } : {}),
            ...(calibrationOffset ? { calibration_offset: calibrationOffset } : {}),
          };
          this.emitTraining(progress);
          if (progress.phase === "completed") {
            const patch: Partial<EyeContactSettings> = { mode: "neural" };
            if (calibrationOffset) {
              patch.calibrationOffset = calibrationOffset;
            }
            this.persistPatch(patch);
            this.emit();
          } else if (progress.phase === "cancelled" || progress.phase === "error") {
            this.emit();
          }
          return;
        }

        if (msg.event === "model_loading") {
          this.modelLoading = Boolean(msg.loading);
          if (msg.error && typeof msg.error === "string") {
            this.lastErrorCode = "MODEL_LOAD_FAILED";
            this.lastError = sanitizeErrorText(msg.error) || "Could not load neural eye-contact model.";
          } else if (msg.loading === false && msg.loaded === true) {
            if (this.lastErrorCode === "MODEL_LOAD_FAILED") {
              this.lastError = null;
              this.lastErrorCode = null;
            }
          }
          this.emit();
          return;
        }

        if (msg.event === "metrics" && msg.data && typeof msg.data === "object") {
          this.status = msg.data as EyeContactStatus;
          this.modelLoading = Boolean(this.status.model_loading);
          this.emit();
          return;
        }

        if (msg.event === "camera_reconnected") {
          this.lastError = null;
          this.lastErrorCode = null;
          this.emit();
          return;
        }

        if (msg.event === "auto_state") {
          if (msg.state === "active") {
            this.lastError = null;
            this.lastErrorCode = null;
            this.directWebcamAlert = null;
          }
          this.emit();
          return;
        }

        if (msg.event === "direct_webcam_detected") {
          const active = Boolean(msg.active);
          if (active && typeof msg.app === "string" && msg.app) {
            this.directWebcamAlert = {
              app: msg.app,
              device: typeof msg.device === "string" ? msg.device : "/dev/video0",
              virtcamDevice:
                typeof msg.virtcam_device === "string" ? msg.virtcam_device : "/dev/video10",
            };
          } else {
            this.directWebcamAlert = null;
          }
          this.emit();
          return;
        }

        if (msg.event === "error") {
          const code = typeof msg.code === "string" ? msg.code : "ENGINE_ERROR";
          const errMsg = sanitizeErrorText(msg.message) || "Eye Contact engine error.";
          this.lastErrorCode = code;
          this.lastError = errMsg;
          if (code === "ALREADY_RUNNING") {
            sawAlreadyRunning = true;
            this.connectionState = "error";
            this.recovering = false;
          } else if (code === "MODEL_MISSING") {
            this.connectionState = "error";
            this.recovering = false;
          }
          // Camera errors keep the engine alive so standby & retry remain available.
          this.emit();
          if (!settled && (code === "ALREADY_RUNNING" || code === "MODEL_MISSING" || code === "INTERNAL_ERROR")) {
            settled = true;
            clearTimeout(timer);
            this.readyPromise = null;
            rejectReady(new Error(errMsg));
          }
          return;
        }

        const id = typeof msg.id === "number" ? msg.id : null;
        if (id !== null && this.pending.has(id)) {
          const entry = this.pending.get(id)!;
          this.pending.delete(id);
          clearTimeout(entry.timer);
          entry.resolve(msg);
        }
      });

      child.stderr.on("data", () => {
        // Consume stderr so pipe buffers never stall the Python engine.
      });

      child.on("error", (err) => {
        const msg = sanitizeErrorText(err) || "Failed to launch Eye Contact engine.";
        this.connectionState = "error";
        this.lastError = msg;
        this.lastErrorCode = "SPAWN_FAILED";
        this.modelLoading = false;
        this.proc = null;
        this.rl = null;
        this.rejectAllPending(msg);
        this.emit();
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          this.readyPromise = null;
          rejectReady(new Error(msg));
        }
      });

      child.on("exit", (code) => {
        const wasConnected = this.connectionState === "connected";
        const wasStarting = !settled;
        this.proc = null;
        this.rl?.close();
        this.rl = null;
        this.modelLoading = false;
        this.directWebcamAlert = null;
        this.rejectAllPending("Eye Contact engine stopped.");

        if (this.intentionalShutdown || code === 0) {
          this.recovering = false;
          this.connectionState = "disconnected";
          this.status = null;
          this.emit();
        } else if (!sawAlreadyRunning && (wasConnected || this.recovering)) {
          this.status = null;
          this.scheduleRecovery();
        } else {
          this.connectionState = "error";
          this.status = null;
          this.emit();
        }

        if (wasStarting) {
          settled = true;
          clearTimeout(timer);
          this.readyPromise = null;
          rejectReady(new Error(this.lastError || `Engine exited with code ${code ?? "unknown"}.`));
        }
      });
    });

    return this.readyPromise;
  }

  private sendCommand(
    cmd: string,
    payload: Record<string, unknown> = {},
  ): Promise<Record<string, unknown>> {
    return new Promise((resolveCmd, rejectCmd) => {
      if (!this.proc || !this.proc.stdin.writable) {
        rejectCmd(new Error("Engine is not running."));
        return;
      }
      const id = this.nextId++;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectCmd(new Error(`Command "${cmd}" timed out.`));
      }, this.requestTimeoutMs);
      this.pending.set(id, { resolve: resolveCmd, reject: rejectCmd, timer });
      try {
        this.proc.stdin.write(`${JSON.stringify({ id, cmd, ...payload })}\n`);
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        rejectCmd(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private async call(
    cmd: string,
    payload: Record<string, unknown> = {},
    autoStart = true,
  ): Promise<EyeContactOperationResult> {
    try {
      if (autoStart) {
        await this.ensureSpawned();
      } else if (!this.proc) {
        return { ok: true, snapshot: this.getSnapshot() };
      }
      const resp = await this.sendCommand(cmd, payload);
      if (resp.status && typeof resp.status === "object") {
        this.status = resp.status as EyeContactStatus;
        this.modelLoading = Boolean(this.status.model_loading);
      }
      if (resp.model_loading === true) {
        this.modelLoading = true;
      }
      if (resp.ok === false) {
        const err = typeof resp.error === "string" ? resp.error : `Command "${cmd}" failed.`;
        const code = typeof resp.code === "string" ? resp.code : "COMMAND_FAILED";
        this.lastError = err;
        this.lastErrorCode = code;
        this.emit();
        return { ok: false, code, error: err, snapshot: this.getSnapshot() };
      }
      this.lastError = null;
      this.lastErrorCode = null;
      this.emit();
      return {
        ok: true,
        snapshot: this.getSnapshot(),
        ...(resp.devices ? { devices: resp.devices as EyeContactDeviceList } : {}),
        ...(typeof resp.calibrated === "boolean" ? { calibrated: resp.calibrated } : {}),
        ...(resp.calibration_offset && typeof resp.calibration_offset === "object"
          ? { calibrationOffset: resp.calibration_offset as EyeContactCalibrationOffset }
          : {}),
        ...(resp.model_loading === true ? { modelLoading: true } : {}),
      };
    } catch (err) {
      const msg = sanitizeErrorText(err) || `Command "${cmd}" failed.`;
      return {
        ok: false,
        code: this.lastErrorCode || "ENGINE_ERROR",
        error: msg,
        snapshot: this.getSnapshot(),
      };
    }
  }

  public async listDevices(): Promise<EyeContactOperationResult> {
    return this.call("list_devices", {}, true);
  }

  public async start(): Promise<EyeContactOperationResult> {
    this.desiredActive = true;
    return this.call("start", {}, true);
  }

  public async stop(): Promise<EyeContactOperationResult> {
    this.desiredActive = false;
    return this.call("stop", {}, false);
  }

  public async setEnabled(enabled: boolean): Promise<EyeContactOperationResult> {
    this.persistPatch({ enabled });
    const res = await this.call("set_enabled", { enabled }, true);
    if (res.ok && this.status) {
      this.status.enabled = enabled;
      this.emit();
    }
    return { ...res, snapshot: this.getSnapshot() };
  }

  public async setCamera(cameraIndex: number): Promise<EyeContactOperationResult> {
    this.persistPatch({ cameraIndex });
    return this.call("set_camera", { camera_index: cameraIndex }, true);
  }

  public async setMode(mode: EyeContactMode): Promise<EyeContactOperationResult> {
    this.persistPatch({ mode });
    const res = await this.call("set_mode", { mode }, true);
    if (res.ok && this.status && !res.modelLoading) {
      this.status.mode = mode;
      this.emit();
    }
    return { ...res, snapshot: this.getSnapshot() };
  }

  public async setPreset(preset: EyeContactPreset): Promise<EyeContactOperationResult> {
    this.persistPatch({
      preset,
      mode: preset === "neural_quality" ? "neural" : "geometric",
    });
    return this.call("set_preset", { preset }, true);
  }

  public async setParams(patch: EyeContactParamsPatch): Promise<EyeContactOperationResult> {
    const settingsPatch: Partial<EyeContactSettings> = {};
    if (typeof patch.strength === "number") settingsPatch.strength = patch.strength;
    if (typeof patch.amplification === "number") settingsPatch.amplification = patch.amplification;
    if (typeof patch.attention_offset === "number") settingsPatch.attentionOffset = patch.attention_offset;
    if (typeof patch.adaptive_neural === "boolean") settingsPatch.adaptiveNeural = patch.adaptive_neural;
    if (typeof patch.neural_interval === "number") settingsPatch.neuralInterval = patch.neural_interval;
    if (Object.keys(settingsPatch).length > 0) this.persistPatch(settingsPatch);
    return this.call("set_params", { ...patch }, true);
  }

  public async setStandby(
    enabled: boolean,
    autoSyncSession?: boolean,
  ): Promise<EyeContactOperationResult> {
    const patch: Partial<EyeContactSettings> = { standbyEnabled: enabled };
    if (typeof autoSyncSession === "boolean") {
      patch.autoSyncLiveInterview = autoSyncSession;
    }
    this.persistPatch(patch);
    const payload: Record<string, unknown> = { enabled };
    if (typeof autoSyncSession === "boolean") {
      payload.auto_sync_session = autoSyncSession;
    }
    return this.call("set_standby", payload, enabled);
  }

  public async setSessionActive(active: boolean): Promise<EyeContactOperationResult> {
    this.desiredSessionActive = active;
    if (active && !this.resolvePathsFn().available) {
      return { ok: true, snapshot: this.getSnapshot() };
    }
    if (active && !this.getSettingsFn().autoSyncLiveInterview) {
      return { ok: true, snapshot: this.getSnapshot() };
    }
    return this.call("set_session_active", { active }, active);
  }

  public async initAutoStandby(): Promise<void> {
    try {
      const paths = this.resolvePathsFn();
      if (!paths.available) return;
      const settings = this.getSettingsFn();
      if (!settings.standbyEnabled) return;
      await this.ensureSpawned();
    } catch {
      // Best-effort background arming; never interrupt Eave startup.
    }
  }

  public async calibrate(action: "start" | "stop" | "reset"): Promise<EyeContactOperationResult> {
    const cmd =
      action === "start"
        ? "calibrate_start"
        : action === "stop"
          ? "calibrate_stop"
          : "calibrate_reset";
    const res = await this.call(cmd, {}, true);
    if (res.ok) {
      if (action === "stop" && res.calibrationOffset) {
        this.persistPatch({ calibrationOffset: res.calibrationOffset });
      } else if (action === "reset") {
        this.persistPatch({ calibrationOffset: { yaw: 0, pitch: 0 } });
      }
      if (this.status) {
        this.status.calibrating = action === "start";
        if (typeof res.calibrated === "boolean") {
          this.status.calibrated = res.calibrated;
        }
        this.emit();
      }
    }
    return { ...res, snapshot: this.getSnapshot() };
  }

  public async setVirtcam(enabled: boolean, device?: string): Promise<EyeContactOperationResult> {
    if (device) this.persistPatch({ virtcamDevice: device });
    const res = await this.call(
      "set_virtcam",
      { enabled, ...(device ? { device } : {}) },
      true,
    );
    if (res.ok && this.status) {
      this.status.virtcam_active = enabled;
      if (device) this.status.virtcam_device = device;
      this.emit();
    }
    return { ...res, snapshot: this.getSnapshot() };
  }

  public async setPreview(
    enabled: boolean,
    opts: EyeContactPreviewOptions = {},
  ): Promise<EyeContactOperationResult> {
    this.previewActive = enabled;
    const payload: Record<string, unknown> = {
      enabled,
      ...(typeof opts.compare === "boolean" ? { compare: opts.compare } : {}),
      ...(typeof opts.mirror === "boolean" ? { mirror: opts.mirror } : {}),
      ...(typeof opts.fps === "number" && Number.isFinite(opts.fps)
        ? { fps: Math.max(4, Math.min(15, Math.round(opts.fps))) }
        : {}),
      ...(typeof opts.stopCapture === "boolean" ? { stop_capture: opts.stopCapture } : {}),
    };
    const res = await this.call("set_preview", payload, enabled);
    if (!res.ok && enabled) {
      this.previewActive = false;
      this.emit();
    }
    return { ...res, snapshot: this.getSnapshot() };
  }

  public async trainStart(opts?: {
    mode?: EyeContactTrainingMode;
  }): Promise<EyeContactOperationResult> {
    this.previewActive = true;
    const mode: EyeContactTrainingMode =
      opts?.mode === "quick" || opts?.mode === "append" ? opts.mode : "standard";
    const res = await this.call("train_start", { mode }, true);
    if (!res.ok) {
      this.emitTraining({
        phase: "error",
        progress: 0,
        message: res.error || "Could not start personal model training.",
      });
    }
    return { ...res, snapshot: this.getSnapshot() };
  }

  public async trainCancel(): Promise<EyeContactOperationResult> {
    return this.call("train_cancel", {}, false);
  }

  public async trainResetModel(): Promise<EyeContactOperationResult> {
    return this.call("train_reset_model", {}, true);
  }

  private tryCleanupStaleLock(): void {
    const { lockPath } = this.resolvePathsFn();
    if (!existsSync(lockPath)) return;
    try {
      const raw = readFileSync(lockPath, "utf-8").trim();
      let pid = 0;
      if (raw.startsWith("{")) {
        const parsed = JSON.parse(raw) as { pid?: unknown };
        pid = typeof parsed.pid === "number" ? parsed.pid : 0;
      } else {
        pid = Number.parseInt(raw, 10) || 0;
      }
      if (pid > 0 && pid !== process.pid && isVerifiedEyeContactPid(pid)) {
        try {
          process.kill(pid, "SIGTERM");
        } catch {
          // Ignore exit race.
        }
      } else if (pid > 0 && !isProcessAlive(pid)) {
        rmSync(lockPath, { force: true });
      }
    } catch {
      // Ignore unreadable lock files.
    }
  }

  public async restart(): Promise<EyeContactOperationResult> {
    this.recoveryAttempt = 0;
    this.recovering = false;
    await this.shutdown();
    this.tryCleanupStaleLock();
    this.intentionalShutdown = false;
    try {
      await this.ensureSpawned();
      if (this.desiredActive) {
        return await this.call("start", {}, true);
      }
      return { ok: true, snapshot: this.getSnapshot() };
    } catch (err) {
      const msg = sanitizeErrorText(err) || "Could not restart Eye Contact engine.";
      return {
        ok: false,
        code: this.lastErrorCode || "RESTART_FAILED",
        error: msg,
        snapshot: this.getSnapshot(),
      };
    }
  }

  public async shutdown(): Promise<void> {
    if (this.shutdownPromise) return this.shutdownPromise;
    this.intentionalShutdown = true;
    this.clearTimers();
    this.recovering = false;

    const p = this.proc;
    if (!p) {
      this.connectionState = "disconnected";
      this.status = null;
      this.directWebcamAlert = null;
      this.modelLoading = false;
      this.emit();
      return;
    }

    this.shutdownPromise = (async () => {
      try {
        await this.sendCommand("shutdown");
      } catch {
        // Fall through to termination below.
      }
      if (this.proc === p) {
        await new Promise<void>((resolveExit) => {
          const termTimer = setTimeout(() => {
            this.forceKill("SIGTERM");
            const killTimer = setTimeout(() => {
              try {
                if (p.exitCode === null && p.signalCode === null) {
                  p.kill("SIGKILL");
                }
              } catch {
                // Already exited.
              }
              resolveExit();
            }, 1_000);
            p.once("exit", () => {
              clearTimeout(killTimer);
              resolveExit();
            });
          }, 2_500);
          p.once("exit", () => {
            clearTimeout(termTimer);
            resolveExit();
          });
        });
      }
      this.connectionState = "disconnected";
      this.status = null;
      this.directWebcamAlert = null;
      this.modelLoading = false;
      this.emit();
    })().finally(() => {
      this.shutdownPromise = null;
    });

    return this.shutdownPromise;
  }

  public async eraseLocalData(): Promise<void> {
    await this.shutdown();
    const { dataDir, lockPath } = this.resolvePathsFn();
    try {
      rmSync(lockPath, { force: true });
      rmSync(join(dataDir, "models"), { recursive: true, force: true });
    } catch {
      // Best-effort cleanup.
    }
  }

  public forceKillSync(): void {
    this.intentionalShutdown = true;
    this.clearTimers();
    this.forceKill("SIGTERM");
  }

  private forceKill(sig: NodeJS.Signals = "SIGTERM"): void {
    if (this.proc) {
      try {
        this.proc.kill(sig);
      } catch {
        // Already exited.
      }
      this.proc = null;
    }
    this.rl?.close();
    this.rl = null;
  }
}

export const eyeContactManager = new EyeContactManager();
