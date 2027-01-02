import { spawn, type ChildProcess } from "node:child_process";
import { randomUUID } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { join, resolve } from "node:path";
import { createInterface, type Interface as ReadlineInterface } from "node:readline";
import { sanitizeErrorText } from "../../shared/feedback";
import {
  NEUTTS_APPROX_DOWNLOAD_MB,
  NEUTTS_APPROX_RAM_GB,
  NEUTTS_MODEL_ID,
  type NeuTtsCloneRequest,
  type NeuTtsCloneResult,
  type NeuTtsInstallProgress,
  type NeuTtsModelState,
  type NeuTtsOperationResult,
  type NeuTtsStatus,
  type NeuTtsStreamChunk,
  type NeuTtsVoiceProfile,
  type TtsNeuTtsSynthesizeRequest,
} from "../../shared/tts";

const MANIFEST_FILE = "manifest.json";
const PROFILES_FILE = "profiles.json";
const REQUIRED_MODEL_FILES = [
  "neutts-backbone-q8_0.gguf",
  "neutts-decoder-q8_0.gguf",
] as const;
const VOICE_ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf";
const SAFE_PROFILE_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/;
const DEFAULT_CMD_TIMEOUT_MS = 60_000;
const INSTALL_CMD_TIMEOUT_MS = 12 * 60 * 1000;
const CLONE_CMD_TIMEOUT_MS = 120_000;

let userDataDirResolver: (() => string) | null = null;
let envResolvers: {
  isPackaged: () => boolean;
  resourcesPath: () => string;
} | null = null;

export function registerNeuTtsUserDataDirResolver(fn: () => string): void {
  userDataDirResolver = fn;
}

export function registerNeuTtsEnvResolvers(resolvers: {
  isPackaged: () => boolean;
  resourcesPath: () => string;
}): void {
  envResolvers = resolvers;
}

function isSafeChildPath(root: string, candidate: string): boolean {
  const rootRes = resolve(root);
  const candRes = resolve(candidate);
  const sep = process.platform === "win32" ? "\\" : "/";
  return candRes.startsWith(`${rootRes}${sep}`);
}

function clampThreads(threads: number | undefined): number {
  if (typeof threads !== "number" || !Number.isFinite(threads)) return 2;
  return Math.max(1, Math.min(4, Math.round(threads)));
}

function defaultEngineBaseDir(): string {
  if (envResolvers?.isPackaged()) {
    return join(envResolvers.resourcesPath(), "neutts");
  }
  const cwdCandidate = join(process.cwd(), "engine", "neutts");
  if (existsSync(cwdCandidate)) return cwdCandidate;
  return join(resolve(__dirname, "..", ".."), "engine", "neutts");
}

function defaultPythonPath(engineDir: string): string {
  const venvPy =
    process.platform === "win32"
      ? join(engineDir, ".venv", "Scripts", "python.exe")
      : join(engineDir, ".venv", "bin", "python");
  if (existsSync(venvPy)) return venvPy;
  const userVenvBase = userDataDirResolver?.();
  if (userVenvBase) {
    const alt =
      process.platform === "win32"
        ? join(userVenvBase, "engines", "neutts", ".venv", "Scripts", "python.exe")
        : join(userVenvBase, "engines", "neutts", ".venv", "bin", "python");
    if (existsSync(alt)) return alt;
  }
  return "";
}

function measureFilesBytes(dir: string): { present: boolean; missing: string[]; totalBytes: number } {
  if (!existsSync(dir)) {
    return { present: false, missing: [...REQUIRED_MODEL_FILES], totalBytes: 0 };
  }
  const missing: string[] = [];
  let totalBytes = 0;
  for (const fname of REQUIRED_MODEL_FILES) {
    const full = join(dir, fname);
    if (!existsSync(full)) {
      missing.push(fname);
      continue;
    }
    try {
      const sz = statSync(full).size;
      if (sz < 1024) missing.push(fname);
      else totalBytes += sz;
    } catch {
      missing.push(fname);
    }
  }
  for (const opt of [VOICE_ENCODER_FILE, "config.json", "LICENSE", "SHA256SUMS"]) {
    const full = join(dir, opt);
    if (existsSync(full)) {
      try {
        totalBytes += statSync(full).size;
      } catch {
        // Ignore stat error on optional metadata file.
      }
    }
  }
  return { present: missing.length === 0, missing, totalBytes };
}

function readManifestSync(modelsDir: string): {
  modelId: string;
  verifiedAt?: number;
  smokeTestDurationMs?: number;
} | null {
  const path = join(modelsDir, MANIFEST_FILE);
  if (!existsSync(path)) return null;
  try {
    const parsed = JSON.parse(readFileSync(path, "utf-8")) as {
      modelId?: string;
      verifiedAt?: number;
      smokeTestDurationMs?: number;
    };
    if (parsed && parsed.modelId === NEUTTS_MODEL_ID) {
      return {
        modelId: parsed.modelId,
        verifiedAt: typeof parsed.verifiedAt === "number" ? parsed.verifiedAt : undefined,
        smokeTestDurationMs:
          typeof parsed.smokeTestDurationMs === "number" ? parsed.smokeTestDurationMs : undefined,
      };
    }
    return null;
  } catch {
    return null;
  }
}

function readProfilesSync(voicesDir: string): NeuTtsVoiceProfile[] {
  const path = join(voicesDir, PROFILES_FILE);
  if (!existsSync(path)) return [];
  try {
    const raw = JSON.parse(readFileSync(path, "utf-8")) as unknown;
    if (!Array.isArray(raw)) return [];
    const out: NeuTtsVoiceProfile[] = [];
    for (const item of raw) {
      if (!item || typeof item !== "object") continue;
      const obj = item as Record<string, unknown>;
      const id = typeof obj.id === "string" ? obj.id.trim() : "";
      const mtvFile = typeof obj.mtvFile === "string" ? obj.mtvFile.trim() : "";
      if (!id || !SAFE_PROFILE_ID_RE.test(id)) continue;
      if (!mtvFile || mtvFile.includes("/") || mtvFile.includes("\\") || !mtvFile.endsWith(".mtv")) {
        continue;
      }
      const mtvPath = join(voicesDir, mtvFile);
      if (!isSafeChildPath(voicesDir, mtvPath) || !existsSync(mtvPath)) continue;
      let byteSize = 0;
      try {
        byteSize = statSync(mtvPath).size;
      } catch {
        continue;
      }
      out.push({
        id,
        name: typeof obj.name === "string" && obj.name.trim() ? obj.name.trim() : id,
        language: typeof obj.language === "string" && obj.language.trim() ? obj.language.trim() : "en",
        transcript: typeof obj.transcript === "string" ? obj.transcript : "",
        mtvFile,
        createdAt: typeof obj.createdAt === "number" ? obj.createdAt : 0,
        durationSec: typeof obj.durationSec === "number" ? obj.durationSec : 0,
        warnings: Array.isArray(obj.warnings)
          ? obj.warnings.filter((w): w is string => typeof w === "string")
          : [],
        byteSize,
      });
    }
    return out;
  } catch {
    return [];
  }
}

interface PendingRpc {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export interface LocalNeuTtsManagerDeps {
  getModelsDir?: () => string;
  getVoicesDir?: () => string;
  getEngineDir?: () => string;
  getPythonPath?: (engineDir: string) => string;
  spawnFn?: typeof spawn;
  getThreads?: () => number;
}

export class LocalNeuTtsManager {
  private readonly getModelsDirFn: () => string;
  private readonly getVoicesDirFn: () => string;
  private readonly getEngineDirFn: () => string;
  private readonly getPythonPathFn: (engineDir: string) => string;
  private readonly spawnFn: typeof spawn;
  private readonly getThreadsFn: () => number;

  private proc: ChildProcess | null = null;
  private rl: ReadlineInterface | null = null;
  private readyPromise: Promise<void> | null = null;
  private pending = new Map<string, PendingRpc>();
  private shuttingDown = false;
  private opState: "idle" | "downloading" | "verifying" = "idle";
  private lastError: string | undefined;
  private configuredThreads = 2;

  private progressListeners = new Set<(p: NeuTtsInstallProgress) => void>();
  private activeStreamCallbacks = new Map<string, (chunk: NeuTtsStreamChunk) => void>();
  private activeInstallPromise: Promise<NeuTtsOperationResult> | null = null;

  constructor(deps?: LocalNeuTtsManagerDeps) {
    this.getModelsDirFn =
      deps?.getModelsDir ??
      (() => {
        const base = userDataDirResolver?.() || process.cwd();
        const dir = join(base, "models", "neutts");
        if (!existsSync(dir)) mkdirSync(dir, { recursive: true, mode: 0o700 });
        return dir;
      });
    this.getVoicesDirFn =
      deps?.getVoicesDir ??
      (() => {
        const base = userDataDirResolver?.() || process.cwd();
        const dir = join(base, "models", "neutts", "voices");
        if (!existsSync(dir)) mkdirSync(dir, { recursive: true, mode: 0o700 });
        return dir;
      });
    this.getEngineDirFn = deps?.getEngineDir ?? defaultEngineBaseDir;
    this.getPythonPathFn = deps?.getPythonPath ?? defaultPythonPath;
    this.spawnFn = deps?.spawnFn ?? spawn;
    this.getThreadsFn = deps?.getThreads ?? (() => this.configuredThreads);
  }

  private getRuntimeInfo(): { available: boolean; detail: string; servicePath: string; pythonPath: string } {
    const engineDir = this.getEngineDirFn();
    const servicePath = join(engineDir, "service.py");
    if (!existsSync(servicePath)) {
      return {
        available: false,
        detail: "NeuTTS engine script (engine/neutts/service.py) is missing.",
        servicePath,
        pythonPath: "",
      };
    }
    const pythonPath = this.getPythonPathFn(engineDir);
    if (!pythonPath || !existsSync(pythonPath)) {
      return {
        available: false,
        detail:
          "NeuTTS local Python runtime (.venv) is not set up yet. Create engine/neutts/.venv with `neutts>=2.1.0` to enable offline NeuTTS Mini 1.",
        servicePath,
        pythonPath: "",
      };
    }
    return {
      available: true,
      detail: "NeuTTS Mini 1 CPU runtime ready (no PyTorch, telemetry disabled).",
      servicePath,
      pythonPath,
    };
  }

  isRunning(): boolean {
    return Boolean(this.proc && this.proc.exitCode === null && this.proc.signalCode === null);
  }

  subscribeProgress(cb: (p: NeuTtsInstallProgress) => void): () => void {
    this.progressListeners.add(cb);
    return () => {
      this.progressListeners.delete(cb);
    };
  }

  private emitProgress(p: NeuTtsInstallProgress): void {
    for (const cb of this.progressListeners) {
      try {
        cb(p);
      } catch {
        // Ignore subscriber error.
      }
    }
  }

  getStatus(): NeuTtsStatus {
    const modelsDir = this.getModelsDirFn();
    const voicesDir = this.getVoicesDirFn();
    const runtime = this.getRuntimeInfo();
    const files = measureFilesBytes(modelsDir);
    const manifest = readManifestSync(modelsDir);
    const profiles = readProfilesSync(voicesDir);
    const threads = clampThreads(this.getThreadsFn());

    let state: NeuTtsModelState;
    let detail: string;
    if (!runtime.available) {
      state = "runtime-missing";
      detail = runtime.detail;
    } else if (this.opState === "downloading") {
      state = "downloading";
      detail = "Downloading NeuTTS Mini 1 (~128 MB)...";
    } else if (this.opState === "verifying") {
      state = "verifying";
      detail = "Verifying NeuTTS Mini 1 checksums and offline synthesis...";
    } else if (files.present) {
      state = "ready";
      detail = manifest?.verifiedAt
        ? `NeuTTS Mini 1 ready offline (${threads} CPU threads · ${profiles.length} cloned voice${profiles.length === 1 ? "" : "s"}).`
        : "NeuTTS Mini 1 model files found offline. Click Verify to confirm checksums.";
    } else if (files.totalBytes > 0) {
      state = "corrupted";
      detail = `Incomplete NeuTTS download (missing ${files.missing.join(", ")}). Reinstall to repair.`;
    } else if (this.lastError) {
      state = "error";
      detail = this.lastError;
    } else {
      state = "not-installed";
      detail = `Download NeuTTS Mini 1 (~${NEUTTS_APPROX_DOWNLOAD_MB} MB, free for personal & small commercial use) for natural offline streaming & voice cloning.`;
    }

    return {
      modelId: NEUTTS_MODEL_ID,
      state,
      runtimeAvailable: runtime.available,
      runtimeDetail: runtime.detail,
      approxDownloadMb: NEUTTS_APPROX_DOWNLOAD_MB,
      approxRamGb: NEUTTS_APPROX_RAM_GB,
      downloadedBytes: files.totalBytes,
      threads,
      profileCount: profiles.length,
      voiceEncoderInstalled: existsSync(join(modelsDir, VOICE_ENCODER_FILE)),
      telemetryDisabled: true,
      verifiedAt: manifest?.verifiedAt ?? null,
      smokeTestDurationMs: manifest?.smokeTestDurationMs ?? null,
      missingFiles: files.missing,
      detail,
      ...(this.lastError ? { lastError: this.lastError } : {}),
    };
  }

  listProfilesSync(): NeuTtsVoiceProfile[] {
    return readProfilesSync(this.getVoicesDirFn());
  }

  private async ensureStarted(): Promise<void> {
    if (this.isRunning() && this.readyPromise) {
      return this.readyPromise;
    }
    const runtime = this.getRuntimeInfo();
    if (!runtime.available) {
      throw new Error(runtime.detail);
    }

    this.shuttingDown = false;
    const modelsDir = this.getModelsDirFn();
    const voicesDir = this.getVoicesDirFn();
    mkdirSync(modelsDir, { recursive: true, mode: 0o700 });
    mkdirSync(voicesDir, { recursive: true, mode: 0o700 });
    const threads = clampThreads(this.getThreadsFn());

    const child = this.spawnFn(
      runtime.pythonPath,
      [runtime.servicePath, "--models-dir", modelsDir, "--voices-dir", voicesDir, "--threads", String(threads)],
      {
        stdio: ["pipe", "pipe", "pipe"],
        env: {
          ...process.env,
          NEUTTS_TELEMETRY: "0",
          DO_NOT_TRACK: "1",
          PYTHONUNBUFFERED: "1",
        },
      },
    );
    this.proc = child;

    const ready = new Promise<void>((resolveReady, rejectReady) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          rejectReady(new Error("NeuTTS engine timed out while starting."));
        }
      }, 20_000);

      if (!child.stdout) {
        clearTimeout(timer);
        rejectReady(new Error("NeuTTS engine stdout pipe unavailable."));
        return;
      }

      const rl = createInterface({ input: child.stdout });
      this.rl = rl;

      rl.on("line", (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(trimmed) as Record<string, unknown>;
        } catch {
          return;
        }

        if (msg.event === "ready") {
          if (!settled) {
            settled = true;
            clearTimeout(timer);
            resolveReady();
          }
          return;
        }

        if (msg.event === "install_progress") {
          const state =
            msg.state === "downloading" ||
            msg.state === "verifying" ||
            msg.state === "ready" ||
            msg.state === "cancelled" ||
            msg.state === "error"
              ? msg.state
              : "downloading";
          if (state === "downloading") this.opState = "downloading";
          else if (state === "verifying") this.opState = "verifying";
          else this.opState = "idle";
          this.emitProgress({
            state,
            progressPct: typeof msg.progressPct === "number" ? msg.progressPct : 0,
            downloadedBytes: typeof msg.downloadedBytes === "number" ? msg.downloadedBytes : 0,
            totalBytes: typeof msg.totalBytes === "number" ? msg.totalBytes : 0,
            currentFile: typeof msg.currentFile === "string" ? msg.currentFile : undefined,
            message: typeof msg.message === "string" ? msg.message : "",
          });
          return;
        }

        if (msg.event === "audio_chunk" || msg.event === "audio_done") {
          const reqId = typeof msg.requestId === "string" ? msg.requestId : "";
          const cb = reqId ? this.activeStreamCallbacks.get(reqId) : undefined;
          if (cb) {
            cb(msg as unknown as NeuTtsStreamChunk);
          }
          if (msg.event === "audio_done" && reqId) {
            this.activeStreamCallbacks.delete(reqId);
          }
          return;
        }

        const id = typeof msg.id === "string" ? msg.id : "";
        if (id) {
          const entry = this.pending.get(id);
          if (entry) {
            this.pending.delete(id);
            clearTimeout(entry.timer);
            entry.resolve(msg);
          }
        }
      });

      child.stderr?.on("data", (buf: Buffer) => {
        const text = buf.toString("utf-8").trim();
        if (text && process.env.EAVE_DEBUG_NEUTTS === "1") {
          console.debug("[neutts]", sanitizeErrorText(text));
        }
      });

      child.once("error", (err) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          rejectReady(err);
        }
        this.handleProcessExit(`NeuTTS engine error: ${sanitizeErrorText(err)}`);
      });

      child.once("exit", (code, sig) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          rejectReady(new Error(`NeuTTS engine exited early (${sig || code}).`));
        }
        this.handleProcessExit(
          this.shuttingDown ? "NeuTTS engine stopped." : `NeuTTS engine exited (${sig || code}).`,
        );
      });
    });

    this.readyPromise = ready;
    return ready;
  }

  private handleProcessExit(reason: string): void {
    this.rl?.close();
    this.rl = null;
    this.proc = null;
    this.readyPromise = null;
    this.opState = "idle";

    for (const [id, entry] of this.pending.entries()) {
      clearTimeout(entry.timer);
      this.pending.delete(id);
      entry.reject(new Error(reason));
    }

    for (const [reqId, cb] of this.activeStreamCallbacks.entries()) {
      this.activeStreamCallbacks.delete(reqId);
      try {
        cb({
          event: "audio_done",
          requestId: reqId,
          ok: false,
          cancelled: this.shuttingDown,
          error: reason,
        });
      } catch {
        // Ignore callback failure on exit.
      }
    }
  }

  private async sendRpc(
    cmd: string,
    payload: Record<string, unknown> = {},
    timeoutMs = DEFAULT_CMD_TIMEOUT_MS,
  ): Promise<Record<string, unknown>> {
    await this.ensureStarted();
    const child = this.proc;
    if (!child || !child.stdin || child.killed) {
      throw new Error("NeuTTS engine process is unavailable.");
    }
    const id = randomUUID();
    return new Promise<Record<string, unknown>>((resolveRpc, rejectRpc) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectRpc(new Error(`NeuTTS command '${cmd}' timed out.`));
      }, timeoutMs);
      this.pending.set(id, { resolve: resolveRpc, reject: rejectRpc, timer });
      try {
        child.stdin!.write(`${JSON.stringify({ id, cmd, ...payload })}\n`);
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        rejectRpc(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  async setThreads(threads: number): Promise<void> {
    const next = clampThreads(threads);
    this.configuredThreads = next;
    if (this.isRunning()) {
      try {
        await this.sendRpc("set_threads", { threads: next }, 10_000);
      } catch {
        // Next spawn picks up configuredThreads.
      }
    }
  }

  async install(onProgress?: (p: NeuTtsInstallProgress) => void): Promise<NeuTtsOperationResult> {
    if (this.activeInstallPromise) {
      return this.activeInstallPromise;
    }
    const off = onProgress ? this.subscribeProgress(onProgress) : undefined;
    this.opState = "downloading";
    this.lastError = undefined;

    const promise = (async (): Promise<NeuTtsOperationResult> => {
      try {
        const res = await this.sendRpc("install_models", {}, INSTALL_CMD_TIMEOUT_MS);
        const ok = Boolean(res.ok);
        const cancelled = Boolean(res.cancelled);
        if (!ok && !cancelled) {
          this.lastError = typeof res.error === "string" ? res.error : "Install failed.";
        }
        return {
          ok,
          cancelled,
          ...(typeof res.code === "string" ? { code: res.code } : {}),
          ...(typeof res.error === "string" ? { error: res.error } : {}),
          ...(typeof res.smokeLatencyMs === "number" ? { smokeLatencyMs: res.smokeLatencyMs } : {}),
          status: this.getStatus(),
        };
      } catch (err) {
        const msg = sanitizeErrorText(err) || "NeuTTS installation failed.";
        this.lastError = msg;
        return { ok: false, error: msg, status: this.getStatus() };
      } finally {
        this.opState = "idle";
        this.activeInstallPromise = null;
        off?.();
      }
    })();

    this.activeInstallPromise = promise;
    return promise;
  }

  cancelInstall(): void {
    if (this.isRunning()) {
      void this.sendRpc("cancel_install", {}, 5_000).catch(() => undefined);
    }
  }

  async verify(): Promise<NeuTtsOperationResult> {
    this.opState = "verifying";
    this.lastError = undefined;
    try {
      const res = await this.sendRpc("verify", {}, 60_000);
      const ok = Boolean(res.ok);
      if (!ok) {
        this.lastError = typeof res.error === "string" ? res.error : "Verification failed.";
      }
      return {
        ok,
        ...(typeof res.code === "string" ? { code: res.code } : {}),
        ...(typeof res.error === "string" ? { error: res.error } : {}),
        ...(typeof res.smokeLatencyMs === "number" ? { smokeLatencyMs: res.smokeLatencyMs } : {}),
        status: this.getStatus(),
      };
    } catch (err) {
      const msg = sanitizeErrorText(err) || "Verification failed.";
      this.lastError = msg;
      return { ok: false, error: msg, status: this.getStatus() };
    } finally {
      this.opState = "idle";
    }
  }

  async deleteModel(): Promise<NeuTtsOperationResult> {
    await this.shutdown();
    const modelsDir = this.getModelsDirFn();
    try {
      for (const fname of [...REQUIRED_MODEL_FILES, "config.json", "LICENSE", "SHA256SUMS", MANIFEST_FILE]) {
        const full = join(modelsDir, fname);
        if (isSafeChildPath(modelsDir, full) && existsSync(full)) {
          rmSync(full, { force: true });
        }
      }
      this.lastError = undefined;
      return { ok: true, status: this.getStatus() };
    } catch (err) {
      return {
        ok: false,
        error: sanitizeErrorText(err) || "Failed to delete NeuTTS models.",
        status: this.getStatus(),
      };
    }
  }

  async eraseAllModels(): Promise<void> {
    await this.shutdown();
    const modelsDir = this.getModelsDirFn();
    try {
      if (existsSync(modelsDir)) {
        for (const entry of readdirSync(modelsDir)) {
          const full = join(modelsDir, entry);
          if (isSafeChildPath(modelsDir, full)) {
            rmSync(full, { recursive: true, force: true });
          }
        }
      }
    } catch {
      // Best-effort erase.
    }
  }

  async synthesizeStream(
    req: TtsNeuTtsSynthesizeRequest,
    onChunk: (chunk: NeuTtsStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{ ok: boolean; started?: boolean; cancelled?: boolean; error?: string; code?: string }> {
    if (signal?.aborted) {
      return { ok: false, cancelled: true, error: "Cancelled" };
    }
    this.activeStreamCallbacks.set(req.requestId, onChunk);

    const onAbort = (): void => {
      this.cancelSynthesize(req.requestId);
    };
    signal?.addEventListener("abort", onAbort, { once: true });

    try {
      const res = await this.sendRpc(
        "synthesize_stream",
        {
          requestId: req.requestId,
          text: req.text,
          voice: req.voice,
          ...(req.language ? { language: req.language } : {}),
        },
        25_000,
      );
      if (!res.ok) {
        this.activeStreamCallbacks.delete(req.requestId);
        return {
          ok: false,
          ...(typeof res.code === "string" ? { code: res.code } : {}),
          error: typeof res.error === "string" ? res.error : "NeuTTS synthesis failed.",
        };
      }
      return { ok: true, started: true };
    } catch (err) {
      this.activeStreamCallbacks.delete(req.requestId);
      return {
        ok: false,
        error: sanitizeErrorText(err) || "NeuTTS synthesis failed.",
      };
    } finally {
      signal?.removeEventListener("abort", onAbort);
    }
  }

  cancelSynthesize(requestId?: string): void {
    if (requestId) {
      this.activeStreamCallbacks.delete(requestId);
    } else {
      this.activeStreamCallbacks.clear();
    }
    if (this.isRunning()) {
      void this.sendRpc("cancel", requestId ? { requestId } : {}, 5_000).catch(() => undefined);
    }
  }

  async listProfiles(): Promise<NeuTtsVoiceProfile[]> {
    return this.listProfilesSync();
  }

  async cloneVoice(req: NeuTtsCloneRequest): Promise<NeuTtsCloneResult> {
    let tempWavPath: string | null = null;
    try {
      let wavPath = req.wavPath;
      if (req.wavBytes && req.wavBytes.byteLength > 0) {
        const tmpDir = join(this.getModelsDirFn(), "tmp");
        mkdirSync(tmpDir, { recursive: true, mode: 0o700 });
        tempWavPath = join(tmpDir, `clone-${randomUUID()}.wav`);
        writeFileSync(tempWavPath, req.wavBytes, { mode: 0o600 });
        wavPath = tempWavPath;
      }
      if (!wavPath) {
        return { ok: false, code: "INVALID_PARAMS", error: "Audio sample is required." };
      }
      const res = await this.sendRpc(
        "clone_voice",
        {
          name: req.name,
          transcript: req.transcript,
          language: req.language,
          wavPath,
        },
        CLONE_CMD_TIMEOUT_MS,
      );
      if (!res.ok) {
        return {
          ok: false,
          ...(typeof res.code === "string" ? { code: res.code } : {}),
          error: typeof res.error === "string" ? res.error : "Voice cloning failed.",
        };
      }
      return {
        ok: true,
        profile: res.profile as NeuTtsVoiceProfile,
        warnings: Array.isArray(res.warnings)
          ? res.warnings.filter((w): w is string => typeof w === "string")
          : [],
        encodeDurationMs:
          typeof res.encodeDurationMs === "number" ? res.encodeDurationMs : undefined,
      };
    } catch (err) {
      return {
        ok: false,
        error: sanitizeErrorText(err) || "Voice cloning failed.",
      };
    } finally {
      if (tempWavPath && existsSync(tempWavPath)) {
        try {
          unlinkSync(tempWavPath);
        } catch {
          // Best-effort temp sample cleanup.
        }
      }
    }
  }

  async renameProfile(
    id: string,
    name: string,
  ): Promise<{ ok: boolean; profile?: NeuTtsVoiceProfile; profiles?: NeuTtsVoiceProfile[]; error?: string }> {
    try {
      const res = await this.sendRpc("rename_profile", { profileId: id, name }, 15_000);
      if (!res.ok) {
        return { ok: false, error: typeof res.error === "string" ? res.error : "Rename failed." };
      }
      return {
        ok: true,
        profile: res.profile as NeuTtsVoiceProfile,
        profiles: Array.isArray(res.profiles) ? (res.profiles as NeuTtsVoiceProfile[]) : this.listProfilesSync(),
      };
    } catch (err) {
      return { ok: false, error: sanitizeErrorText(err) || "Rename failed." };
    }
  }

  async deleteProfile(
    id: string,
  ): Promise<{ ok: boolean; profiles?: NeuTtsVoiceProfile[]; error?: string }> {
    try {
      const res = await this.sendRpc("delete_profile", { profileId: id }, 15_000);
      if (!res.ok) {
        return { ok: false, error: typeof res.error === "string" ? res.error : "Delete failed." };
      }
      return {
        ok: true,
        profiles: Array.isArray(res.profiles) ? (res.profiles as NeuTtsVoiceProfile[]) : this.listProfilesSync(),
      };
    } catch (err) {
      return { ok: false, error: sanitizeErrorText(err) || "Delete failed." };
    }
  }

  async shutdown(): Promise<void> {
    if (!this.isRunning()) {
      this.handleProcessExit("NeuTTS engine stopped.");
      return;
    }
    this.shuttingDown = true;
    const child = this.proc;
    try {
      await Promise.race([
        this.sendRpc("shutdown", {}, 3_000).catch(() => undefined),
        new Promise<void>((r) => setTimeout(r, 3_000)),
      ]);
    } finally {
      if (child && child.exitCode === null && child.signalCode === null) {
        try {
          child.kill("SIGTERM");
        } catch {
          // Ignore exit race.
        }
      }
      this.handleProcessExit("NeuTTS engine stopped.");
    }
  }

  forceKillSync(): void {
    this.shuttingDown = true;
    const child = this.proc;
    if (child && child.exitCode === null && child.signalCode === null) {
      try {
        child.kill("SIGKILL");
      } catch {
        // Ignore already exited process.
      }
    }
    this.handleProcessExit("NeuTTS engine stopped.");
  }
}

export const localNeuTtsManager = new LocalNeuTtsManager();
