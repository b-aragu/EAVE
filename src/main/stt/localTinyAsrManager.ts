import { spawn, type ChildProcess } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import {
  createReadStream,
  createWriteStream,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
} from "node:fs";
import { join, resolve } from "node:path";
import { createInterface, type Interface as ReadlineInterface } from "node:readline";
import { pipeline } from "node:stream/promises";
import { createGunzip } from "node:zlib";
import { sanitizeErrorText } from "../../shared/feedback";
import {
  TINYASR_FALLBACK_MANIFEST,
  TINYASR_LIBRARY_VERSION,
  TINYASR_MANIFEST_URL,
  applyTinyAsrEvents,
  buildTinyAsrLanguageCatalog,
  createInitialTinyAsrTranscriptState,
  evaluateTinyLidDecision,
  getTinyAsrBaseCode,
  getTinyAsrDisplayText,
  getTinyAsrUnpackedFileName,
  normalizeTinyAsrCode,
  resolveTinyAsrManifest,
  type TinyAsrEvent,
  type TinyAsrInstallProgress,
  type TinyAsrInstalledPack,
  type TinyAsrManifestEntry,
  type TinyAsrOperationResult,
  type TinyAsrRuntimeState,
  type TinyAsrSessionPushResult,
  type TinyAsrSessionStartRequest,
  type TinyAsrStatus,
  type TinyAsrTranscribeRequest,
  type TinyAsrTranscribeResult,
  type TinyAsrWord,
} from "../../shared/tinyAsrModels";
import { writeJsonAtomicDurable } from "../atomicWrite";

const MANIFEST_FILE = "models.json";
const MANIFEST_META_FILE = "manifest-meta.json";
const INSTALLED_FILE = "installed.json";
const STATE_FILE = "state.json";
const MANIFEST_TTL_MS = 24 * 60 * 60 * 1000;
const DEFAULT_RPC_TIMEOUT_MS = 60_000;
const LOAD_TIMEOUT_MS = 45_000;
const DOWNLOAD_TIMEOUT_MS = 5 * 60 * 1000;
const BIN_NAME = process.platform === "win32" ? "eave-tinyasr.exe" : "eave-tinyasr";
const SAFE_PACK_FILE_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

let userDataDirResolver: (() => string) | null = null;
let envResolvers: {
  isPackaged: () => boolean;
  resourcesPath: () => string;
} | null = null;

export function registerTinyAsrUserDataDirResolver(fn: () => string): void {
  userDataDirResolver = fn;
}

export function registerTinyAsrEnvResolvers(resolvers: {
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

function defaultBinaryPath(): string {
  if (envResolvers?.isPackaged()) {
    const packed = join(envResolvers.resourcesPath(), "tinyasr", "bin", BIN_NAME);
    if (existsSync(packed)) return packed;
  }
  const cwdBin = join(process.cwd(), "engine", "tinyasr", "bin", BIN_NAME);
  if (existsSync(cwdBin)) return cwdBin;
  const cwdRelease = join(process.cwd(), "engine", "tinyasr", "target", "release", BIN_NAME);
  if (existsSync(cwdRelease)) return cwdRelease;
  const relBin = join(resolve(__dirname, "..", ".."), "engine", "tinyasr", "bin", BIN_NAME);
  if (existsSync(relBin)) return relBin;
  return "";
}

function sha256File(filePath: string): Promise<string> {
  return new Promise((resolveHash, rejectHash) => {
    const h = createHash("sha256");
    const rs = createReadStream(filePath);
    rs.on("data", (chunk) => h.update(chunk));
    rs.on("end", () => resolveHash(h.digest("hex")));
    rs.on("error", rejectHash);
  });
}

function float32BytesToB64(bytes: Uint8Array): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
}

interface ManifestCacheMeta {
  updatedAt: number;
  source: "remote" | "cache" | "fallback";
}

interface TinyAsrPersistedState {
  lastDetectedLanguage: string | null;
  savedVariants: Record<string, string>;
}

interface PendingRpc {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export interface LocalTinyAsrManagerDeps {
  getModelsDir?: () => string;
  getBinaryPath?: () => string;
  spawnFn?: typeof spawn;
  fetchFn?: typeof fetch;
  getThreads?: () => number;
}

export class LocalTinyAsrManager {
  private readonly getModelsDirFn: () => string;
  private readonly getBinaryPathFn: () => string;
  private readonly spawnFn: typeof spawn;
  private readonly fetchFn: typeof fetch;
  private readonly getThreadsFn: () => number;

  private proc: ChildProcess | null = null;
  private rl: ReadlineInterface | null = null;
  private readyPromise: Promise<void> | null = null;
  private pending = new Map<string, PendingRpc>();
  private shuttingDown = false;

  private runtimeVersion = TINYASR_LIBRARY_VERSION;
  private loadedModelPath: string | null = null;
  private hasLid = false;
  private configuredThreads = 2;

  private opState: "idle" | "downloading" | "verifying" = "idle";
  private lastError: string | undefined;
  private installAbort: AbortController | null = null;
  private activeInstallPromise: Promise<TinyAsrOperationResult> | null = null;
  private progressListeners = new Set<(p: TinyAsrInstallProgress) => void>();
  private activeTranscribeRequests = new Set<string>();
  private sessionMeta = new Map<string, { language: string; packFile: string }>();

  constructor(deps?: LocalTinyAsrManagerDeps) {
    this.getModelsDirFn =
      deps?.getModelsDir ??
      (() => {
        const base = userDataDirResolver?.() || process.cwd();
        const dir = join(base, "models", "tinyasr");
        if (!existsSync(dir)) mkdirSync(dir, { recursive: true, mode: 0o700 });
        return dir;
      });
    this.getBinaryPathFn = deps?.getBinaryPath ?? defaultBinaryPath;
    this.spawnFn = deps?.spawnFn ?? spawn;
    this.fetchFn = deps?.fetchFn ?? fetch;
    this.getThreadsFn = deps?.getThreads ?? (() => this.configuredThreads);
  }

  isRunning(): boolean {
    return Boolean(this.proc && this.proc.exitCode === null && this.proc.signalCode === null);
  }

  subscribeProgress(cb: (p: TinyAsrInstallProgress) => void): () => void {
    this.progressListeners.add(cb);
    return () => {
      this.progressListeners.delete(cb);
    };
  }

  private emitProgress(p: TinyAsrInstallProgress): void {
    for (const cb of this.progressListeners) {
      try {
        cb(p);
      } catch {
        // Ignore subscriber error.
      }
    }
  }

  private readManifestSync(): {
    entries: TinyAsrManifestEntry[];
    updatedAt: number | null;
    source: "remote" | "cache" | "fallback";
  } {
    const dir = this.getModelsDirFn();
    const manifestPath = join(dir, MANIFEST_FILE);
    const metaPath = join(dir, MANIFEST_META_FILE);
    if (existsSync(manifestPath)) {
      try {
        const raw = JSON.parse(readFileSync(manifestPath, "utf-8")) as unknown;
        if (Array.isArray(raw) && raw.length > 0) {
          let updatedAt: number | null = null;
          let source: "remote" | "cache" | "fallback" = "cache";
          if (existsSync(metaPath)) {
            try {
              const meta = JSON.parse(readFileSync(metaPath, "utf-8")) as Partial<ManifestCacheMeta>;
              if (typeof meta.updatedAt === "number") updatedAt = meta.updatedAt;
              if (meta.source === "remote" || meta.source === "cache") source = meta.source;
            } catch {
              // Ignore bad meta file.
            }
          }
          return { entries: raw as TinyAsrManifestEntry[], updatedAt, source };
        }
      } catch {
        // Fall through to bundled snapshot.
      }
    }
    return {
      entries: [...TINYASR_FALLBACK_MANIFEST],
      updatedAt: null,
      source: "fallback",
    };
  }

  private readInstalledSync(): Record<string, TinyAsrInstalledPack> {
    const dir = this.getModelsDirFn();
    const path = join(dir, INSTALLED_FILE);
    if (!existsSync(path)) return {};
    try {
      const raw = JSON.parse(readFileSync(path, "utf-8")) as Record<string, TinyAsrInstalledPack>;
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
      const out: Record<string, TinyAsrInstalledPack> = {};
      for (const [k, v] of Object.entries(raw)) {
        if (!SAFE_PACK_FILE_RE.test(k) || !v || typeof v !== "object") continue;
        const fp = join(dir, k);
        if (!isSafeChildPath(dir, fp) || !existsSync(fp)) continue;
        try {
          const sz = statSync(fp).size;
          if (sz < 1024) continue;
          if (typeof v.version === "number" && v.version <= this.runtimeVersion) {
            out[k] = { ...v, fileName: k, bytes: sz };
          }
        } catch {
          // Skip unreadable file.
        }
      }
      return out;
    } catch {
      return {};
    }
  }

  private writeInstalledSync(installed: Record<string, TinyAsrInstalledPack>): void {
    const dir = this.getModelsDirFn();
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    writeJsonAtomicDurable(join(dir, INSTALLED_FILE), installed);
  }

  private readPersistedStateSync(): TinyAsrPersistedState {
    const path = join(this.getModelsDirFn(), STATE_FILE);
    if (!existsSync(path)) return { lastDetectedLanguage: null, savedVariants: {} };
    try {
      const raw = JSON.parse(readFileSync(path, "utf-8")) as Partial<TinyAsrPersistedState>;
      return {
        lastDetectedLanguage:
          typeof raw.lastDetectedLanguage === "string" && raw.lastDetectedLanguage.trim()
            ? raw.lastDetectedLanguage.trim()
            : null,
        savedVariants:
          raw.savedVariants && typeof raw.savedVariants === "object" && !Array.isArray(raw.savedVariants)
            ? Object.fromEntries(
                Object.entries(raw.savedVariants).filter(
                  (kv): kv is [string, string] => typeof kv[0] === "string" && typeof kv[1] === "string",
                ),
              )
            : {},
      };
    } catch {
      return { lastDetectedLanguage: null, savedVariants: {} };
    }
  }

  private writePersistedStateSync(state: TinyAsrPersistedState): void {
    const dir = this.getModelsDirFn();
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    writeJsonAtomicDurable(join(dir, STATE_FILE), state);
  }

  async refreshManifest(force = false): Promise<TinyAsrStatus> {
    const cached = this.readManifestSync();
    const fresh =
      cached.updatedAt !== null && Date.now() - cached.updatedAt < MANIFEST_TTL_MS;
    if (!force && fresh && cached.source !== "fallback") {
      return this.getStatus();
    }
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 12_000);
      try {
        const res = await this.fetchFn(TINYASR_MANIFEST_URL, { signal: ctrl.signal });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const raw = (await res.json()) as unknown;
        if (!Array.isArray(raw) || raw.length === 0) {
          throw new Error("Invalid TinyASR manifest format.");
        }
        const dir = this.getModelsDirFn();
        mkdirSync(dir, { recursive: true, mode: 0o700 });
        writeJsonAtomicDurable(join(dir, MANIFEST_FILE), raw);
        writeJsonAtomicDurable(join(dir, MANIFEST_META_FILE), {
          updatedAt: Date.now(),
          source: "remote",
        } satisfies ManifestCacheMeta);
      } finally {
        clearTimeout(timer);
      }
    } catch {
      // Offline or transient error: keep cached or bundled fallback manifest cleanly.
    }
    return this.getStatus();
  }

  getRuntimeInfo(): { available: boolean; binaryPath: string; detail: string } {
    const binaryPath = this.getBinaryPathFn();
    if (!binaryPath || !existsSync(binaryPath)) {
      return {
        available: false,
        binaryPath: "",
        detail:
          "TinyASR native sidecar binary is not built yet. Run `npm run build:tinyasr` to build it locally.",
      };
    }
    return {
      available: true,
      binaryPath,
      detail: `TinyASR native CPU runtime v${this.runtimeVersion} ready (Apache-2.0, zero Python deps).`,
    };
  }

  getStatus(): TinyAsrStatus {
    const modelsDir = this.getModelsDirFn();
    const runtime = this.getRuntimeInfo();
    const manifest = this.readManifestSync();
    const resolved = resolveTinyAsrManifest(manifest.entries, this.runtimeVersion);
    const installed = this.readInstalledSync();
    const persisted = this.readPersistedStateSync();
    const languages = buildTinyAsrLanguageCatalog(resolved, installed, persisted.savedVariants);

    const vadEntry = resolved.get("silero-vad")?.entry;
    const lidEntry = resolved.get("tinylid")?.entry;
    const paraEntry = resolved.get("tinypar")?.entry;
    const vadFile = vadEntry ? getTinyAsrUnpackedFileName(vadEntry.model) : "silero_vad.onnx";
    const lidFile = lidEntry ? getTinyAsrUnpackedFileName(lidEntry.model) : "tinylid.bin";
    const paraFile = paraEntry ? getTinyAsrUnpackedFileName(paraEntry.model) : "tinypar.tpar";

    const helpersInstalled = {
      vad: Boolean(installed[vadFile]),
      lid: Boolean(installed[lidFile]),
      para: Boolean(installed[paraFile]),
    };

    const installedLanguages = languages
      .filter((l) => l.installed)
      .map((l) => l.selectedCode);
    const hasSpeechPack = installedLanguages.length > 0 && helpersInstalled.vad;

    let state: TinyAsrRuntimeState;
    let detail: string;
    if (!runtime.available) {
      state = "runtime-missing";
      detail = runtime.detail;
    } else if (this.opState === "downloading") {
      state = "downloading";
      detail = "Downloading TinyASR model pack...";
    } else if (this.opState === "verifying") {
      state = "verifying";
      detail = "Verifying TinyASR models offline...";
    } else if (hasSpeechPack) {
      state = "ready";
      const count = new Set(languages.filter((l) => l.installed).map((l) => l.packFileName)).size;
      detail = `TinyASR ready offline (${count} pack${count === 1 ? "" : "s"}, ${installedLanguages.length} languages · ${clampThreads(this.getThreadsFn())} CPU threads).`;
    } else if (Object.keys(installed).length > 0 && !helpersInstalled.vad) {
      state = "corrupted";
      detail = "TinyASR helper model (Silero VAD) is missing. Reinstall a language pack to repair.";
    } else if (this.lastError) {
      state = "error";
      detail = this.lastError;
    } else {
      state = "not-installed";
      detail = "Download a TinyASR language pack (~34 MB + ~6 MB helpers) for fast offline streaming speech recognition.";
    }

    return {
      state,
      runtimeAvailable: runtime.available,
      runtimeVersion: this.runtimeVersion,
      runtimeDetail: runtime.detail,
      modelsDir,
      manifestUpdatedAt: manifest.updatedAt,
      manifestSource: manifest.source,
      helpersInstalled,
      installedPacks: Object.values(installed),
      installedLanguages,
      languages,
      activeLanguage: persisted.lastDetectedLanguage ?? installedLanguages[0] ?? null,
      lastDetectedLanguage: persisted.lastDetectedLanguage,
      threads: clampThreads(this.getThreadsFn()),
      modelLoaded: this.loadedModelPath !== null,
      detail,
      ...(this.lastError ? { lastError: this.lastError } : {}),
    };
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
    const threads = clampThreads(this.getThreadsFn());
    const child = this.spawnFn(runtime.binaryPath, ["--threads", String(threads)], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.proc = child;

    const ready = new Promise<void>((resolveReady, rejectReady) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          rejectReady(new Error("TinyASR sidecar timed out while starting."));
        }
      }, 15_000);

      if (!child.stdout) {
        clearTimeout(timer);
        rejectReady(new Error("TinyASR sidecar stdout pipe unavailable."));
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
          const info = msg.info as Record<string, unknown> | undefined;
          if (info && typeof info.version === "number") {
            this.runtimeVersion = info.version;
          }
          if (!settled) {
            settled = true;
            clearTimeout(timer);
            resolveReady();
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
        if (process.env.EAVE_DEBUG_TINYASR === "1") {
          console.debug("[tinyasr]", sanitizeErrorText(buf.toString("utf-8").trim()));
        }
      });

      child.once("error", (err) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          rejectReady(err);
        }
        this.handleProcessExit(`TinyASR sidecar error: ${sanitizeErrorText(err)}`);
      });

      child.once("exit", (code, sig) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          rejectReady(new Error(`TinyASR sidecar exited early (${sig || code}).`));
        }
        this.handleProcessExit(
          this.shuttingDown ? "TinyASR sidecar stopped." : `TinyASR sidecar exited (${sig || code}).`,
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
    this.loadedModelPath = null;
    this.hasLid = false;
    this.sessionMeta.clear();
    for (const [id, entry] of this.pending.entries()) {
      clearTimeout(entry.timer);
      this.pending.delete(id);
      entry.reject(new Error(reason));
    }
  }

  private async sendRpc(
    cmd: string,
    payload: Record<string, unknown> = {},
    timeoutMs = DEFAULT_RPC_TIMEOUT_MS,
  ): Promise<Record<string, unknown>> {
    await this.ensureStarted();
    const child = this.proc;
    if (!child || !child.stdin || child.killed) {
      throw new Error("TinyASR sidecar process is unavailable.");
    }
    const id = randomUUID();
    return new Promise<Record<string, unknown>>((resolveRpc, rejectRpc) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectRpc(new Error(`TinyASR command '${cmd}' timed out.`));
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
        await this.sendRpc("set_threads", { threads: next }, 5_000);
      } catch {
        // Applies cleanly on next spawn.
      }
    }
  }

  private async downloadAndUnpackAtomically(
    entry: TinyAsrManifestEntry,
    onByteProgress: (bytes: number, total: number, fileName: string) => void,
    signal: AbortSignal,
  ): Promise<TinyAsrInstalledPack> {
    const dir = this.getModelsDirFn();
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    const fileName = getTinyAsrUnpackedFileName(entry.model);
    if (!SAFE_PACK_FILE_RE.test(fileName)) {
      throw new Error(`Refusing unsafe TinyASR filename: ${fileName}`);
    }
    const finalPath = join(dir, fileName);
    const tmpGz = join(dir, `.tmp-${fileName}-${process.pid}-${Date.now()}.gz`);
    const tmpOut = join(dir, `.tmp-${fileName}-${process.pid}-${Date.now()}`);

    const dlCtrl = new AbortController();
    const onAbort = (): void => dlCtrl.abort();
    signal.addEventListener("abort", onAbort, { once: true });
    const timer = setTimeout(() => dlCtrl.abort(), DOWNLOAD_TIMEOUT_MS);

    try {
      const res = await this.fetchFn(entry.model, { signal: dlCtrl.signal });
      if (!res.ok || !res.body) {
        throw new Error(`Failed downloading ${fileName} (HTTP ${res.status})`);
      }
      const total = Number(res.headers.get("content-length") || "0") || 0;
      const ws = createWriteStream(tmpGz, { mode: 0o600 });
      const reader = res.body.getReader();
      let downloaded = 0;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          ws.write(Buffer.from(value));
          downloaded += value.byteLength;
          onByteProgress(downloaded, total, fileName);
        }
      }
      await new Promise<void>((r, rej) => {
        ws.end(() => r());
        ws.once("error", rej);
      });

      if (entry.model.endsWith(".gz")) {
        await pipeline(createReadStream(tmpGz), createGunzip(), createWriteStream(tmpOut, { mode: 0o600 }));
        unlinkSync(tmpGz);
      } else {
        renameSync(tmpGz, tmpOut);
      }

      const sz = statSync(tmpOut).size;
      if (sz < 1024) {
        throw new Error(`Extracted ${fileName} is unexpectedly small (${sz} bytes).`);
      }
      const sha256 = await sha256File(tmpOut);
      renameSync(tmpOut, finalPath);
      return {
        fileName,
        url: entry.model,
        version: entry.version,
        bytes: sz,
        installedAt: Date.now(),
        sha256,
      };
    } catch (err) {
      for (const f of [tmpGz, tmpOut]) {
        if (existsSync(f)) {
          try {
            unlinkSync(f);
          } catch {
            // Best-effort cleanup of partial download.
          }
        }
      }
      throw err;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
    }
  }

  async installLanguage(
    langCode: string,
    onProgress?: (p: TinyAsrInstallProgress) => void,
  ): Promise<TinyAsrOperationResult> {
    if (this.activeInstallPromise) return this.activeInstallPromise;
    const off = onProgress ? this.subscribeProgress(onProgress) : undefined;
    const abortCtrl = new AbortController();
    this.installAbort = abortCtrl;
    this.opState = "downloading";
    this.lastError = undefined;

    const promise = (async (): Promise<TinyAsrOperationResult> => {
      try {
        await this.refreshManifest(false);
        const manifest = this.readManifestSync();
        const resolved = resolveTinyAsrManifest(manifest.entries, this.runtimeVersion);
        const norm = normalizeTinyAsrCode(langCode || "en");
        const langResolved = resolved.get(norm) ?? resolved.get(getTinyAsrBaseCode(norm));
        if (!langResolved) {
          throw new Error(
            `Language "${langCode}" is not available in the official TinyASR v${this.runtimeVersion} manifest.`,
          );
        }

        const needed: TinyAsrManifestEntry[] = [];
        const installed = this.readInstalledSync();
        for (const helper of ["silero-vad", "tinylid", "tinypar"]) {
          const hEntry = resolved.get(helper)?.entry;
          if (!hEntry) continue;
          const fn = getTinyAsrUnpackedFileName(hEntry.model);
          if (!installed[fn] || installed[fn].url !== hEntry.model) {
            needed.push(hEntry);
          }
        }
        const speechFile = getTinyAsrUnpackedFileName(langResolved.entry.model);
        if (!installed[speechFile] || installed[speechFile].url !== langResolved.entry.model) {
          needed.push(langResolved.entry);
        }

        for (let i = 0; i < needed.length; i++) {
          if (abortCtrl.signal.aborted) {
            this.emitProgress({
              state: "cancelled",
              progressPct: 0,
              downloadedBytes: 0,
              totalBytes: 0,
              message: "Download cancelled.",
            });
            return { ok: false, cancelled: true, error: "Download cancelled.", status: this.getStatus() };
          }
          const item = needed[i];
          const itemName = getTinyAsrUnpackedFileName(item.model);
          const basePct = Math.round((i / needed.length) * 85);
          const spanPct = Math.round(85 / needed.length);

          this.emitProgress({
            state: "downloading",
            progressPct: basePct + 2,
            downloadedBytes: 0,
            totalBytes: 0,
            currentFile: itemName,
            message: `Downloading ${itemName}...`,
          });

          const pack = await this.downloadAndUnpackAtomically(
            item,
            (dl, tot, fn) => {
              const frac = tot > 0 ? Math.min(1, dl / tot) : 0.5;
              this.emitProgress({
                state: "downloading",
                progressPct: Math.min(89, basePct + Math.round(frac * spanPct)),
                downloadedBytes: dl,
                totalBytes: tot,
                currentFile: fn,
                message: `Downloading ${fn}...`,
              });
            },
            abortCtrl.signal,
          );
          installed[pack.fileName] = pack;
          this.writeInstalledSync(installed);
        }

        this.opState = "verifying";
        this.emitProgress({
          state: "verifying",
          progressPct: 92,
          downloadedBytes: 0,
          totalBytes: 0,
          message: "Verifying TinyASR model pack offline...",
        });

        // Verify load via native sidecar if built; otherwise keep unpacked files ready.
        let smokeMs: number | undefined;
        if (this.getRuntimeInfo().available) {
          const loadRes = await this.ensureModelLoadedForLanguage(langResolved.canonicalCode);
          smokeMs = loadRes.loadMs;
        }

        this.emitProgress({
          state: "ready",
          progressPct: 100,
          downloadedBytes: 0,
          totalBytes: 0,
          message: `TinyASR ${langResolved.canonicalCode} ready offline.`,
        });
        return {
          ok: true,
          ...(smokeMs !== undefined ? { smokeLatencyMs: smokeMs } : {}),
          status: this.getStatus(),
        };
      } catch (err) {
        const aborted = abortCtrl.signal.aborted;
        const msg = aborted ? "Download cancelled." : sanitizeErrorText(err) || "TinyASR install failed.";
        if (!aborted) this.lastError = msg;
        this.emitProgress({
          state: aborted ? "cancelled" : "error",
          progressPct: 0,
          downloadedBytes: 0,
          totalBytes: 0,
          message: msg,
        });
        return {
          ok: false,
          cancelled: aborted,
          error: msg,
          status: this.getStatus(),
        };
      } finally {
        this.opState = "idle";
        this.installAbort = null;
        this.activeInstallPromise = null;
        off?.();
      }
    })();

    this.activeInstallPromise = promise;
    return promise;
  }

  cancelInstall(): void {
    this.installAbort?.abort();
  }

  async deleteLanguagePack(fileName: string): Promise<TinyAsrOperationResult> {
    if (!SAFE_PACK_FILE_RE.test(fileName)) {
      return { ok: false, error: "Invalid model filename.", status: this.getStatus() };
    }
    const dir = this.getModelsDirFn();
    const target = join(dir, fileName);
    if (!isSafeChildPath(dir, target)) {
      return { ok: false, error: "Unsafe model path.", status: this.getStatus() };
    }
    if (this.loadedModelPath === target && this.isRunning()) {
      await this.sendRpc("unload_model", {}, 5_000).catch(() => undefined);
      this.loadedModelPath = null;
    }
    if (existsSync(target)) {
      rmSync(target, { force: true });
    }
    const installed = this.readInstalledSync();
    delete installed[fileName];
    this.writeInstalledSync(installed);
    return { ok: true, status: this.getStatus() };
  }

  async eraseAllModels(): Promise<void> {
    this.cancelInstall();
    await this.shutdown();
    const dir = this.getModelsDirFn();
    try {
      if (existsSync(dir)) {
        for (const entry of readdirSync(dir)) {
          const full = join(dir, entry);
          if (isSafeChildPath(dir, full)) {
            rmSync(full, { recursive: true, force: true });
          }
        }
      }
    } catch {
      // Best-effort cleanup.
    }
  }

  private resolvePackForLanguage(langCode: string): {
    canonicalCode: string;
    asrPath: string;
    vadPath: string;
    lidPath?: string;
    paraPath?: string;
    packFileName: string;
  } | null {
    const dir = this.getModelsDirFn();
    const manifest = this.readManifestSync();
    const resolved = resolveTinyAsrManifest(manifest.entries, this.runtimeVersion);
    const installed = this.readInstalledSync();

    const norm = normalizeTinyAsrCode(langCode);
    const langEntry = resolved.get(norm) ?? resolved.get(getTinyAsrBaseCode(norm));
    if (!langEntry) return null;

    const packFileName = getTinyAsrUnpackedFileName(langEntry.entry.model);
    const asrPack = installed[packFileName];
    const vadEntry = resolved.get("silero-vad")?.entry;
    const vadFile = vadEntry ? getTinyAsrUnpackedFileName(vadEntry.model) : "silero_vad.onnx";
    const vadPack = installed[vadFile];
    if (!asrPack || !vadPack) return null;
    if (asrPack.version > this.runtimeVersion || vadPack.version > this.runtimeVersion) return null;

    const lidEntry = resolved.get("tinylid")?.entry;
    const lidFile = lidEntry ? getTinyAsrUnpackedFileName(lidEntry.model) : "tinylid.bin";
    const paraEntry = resolved.get("tinypar")?.entry;
    const paraFile = paraEntry ? getTinyAsrUnpackedFileName(paraEntry.model) : "tinypar.tpar";

    return {
      canonicalCode: langEntry.canonicalCode,
      packFileName,
      asrPath: join(dir, packFileName),
      vadPath: join(dir, vadFile),
      ...(installed[lidFile] ? { lidPath: join(dir, lidFile) } : {}),
      ...(installed[paraFile] ? { paraPath: join(dir, paraFile) } : {}),
    };
  }

  private listInstalledCandidateCodes(): string[] {
    const manifest = this.readManifestSync();
    const resolved = resolveTinyAsrManifest(manifest.entries, this.runtimeVersion);
    const installed = this.readInstalledSync();
    const persisted = this.readPersistedStateSync();
    const rows = buildTinyAsrLanguageCatalog(resolved, installed, persisted.savedVariants);
    return rows.filter((r) => r.installed).map((r) => r.selectedCode);
  }

  private async ensureModelLoadedForLanguage(langCode: string): Promise<{
    canonicalCode: string;
    loadMs: number;
  }> {
    const pack = this.resolvePackForLanguage(langCode);
    if (!pack) {
      throw new Error(
        `TinyASR language pack for "${langCode}" is not installed. Download it in Speech settings.`,
      );
    }
    const res = await this.sendRpc(
      "load_model",
      {
        asrPath: pack.asrPath,
        vadPath: pack.vadPath,
        ...(pack.lidPath ? { lidPath: pack.lidPath } : {}),
        ...(pack.paraPath ? { paraPath: pack.paraPath } : {}),
        threads: clampThreads(this.getThreadsFn()),
      },
      LOAD_TIMEOUT_MS,
    );
    if (!res.ok) {
      // Per INTEGRATION.md: if load fails, report clearly so user can re-download corrupted file.
      throw new Error(typeof res.error === "string" ? res.error : "Failed to load TinyASR model.");
    }
    const info = res.info as Record<string, unknown> | undefined;
    if (info) {
      this.loadedModelPath = typeof info.loadedModelPath === "string" ? info.loadedModelPath : pack.asrPath;
      this.hasLid = Boolean(info.hasLid);
    }
    return {
      canonicalCode: pack.canonicalCode,
      loadMs: typeof res.loadMs === "number" ? res.loadMs : 0,
    };
  }

  async verify(): Promise<TinyAsrOperationResult> {
    this.opState = "verifying";
    this.lastError = undefined;
    try {
      const candidates = this.listInstalledCandidateCodes();
      if (candidates.length === 0) {
        return {
          ok: false,
          error: "No TinyASR language packs are installed yet.",
          status: this.getStatus(),
        };
      }
      const target = candidates.includes("en") ? "en" : candidates[0];
      const loaded = await this.ensureModelLoadedForLanguage(target);
      // Run a short silence transcription check to verify full native path offline.
      const silence = new Float32Array(8_000);
      const res = await this.sendRpc(
        "transcribe_file",
        {
          pcmF32B64: float32BytesToB64(new Uint8Array(silence.buffer)),
          language: loaded.canonicalCode,
          beam: 1,
        },
        15_000,
      );
      if (!res.ok) {
        throw new Error(typeof res.error === "string" ? res.error : "Verification failed.");
      }
      return {
        ok: true,
        smokeLatencyMs: loaded.loadMs + (typeof res.durationMs === "number" ? res.durationMs : 0),
        status: this.getStatus(),
      };
    } catch (err) {
      const msg = sanitizeErrorText(err) || "TinyASR verification failed.";
      this.lastError = msg;
      return { ok: false, error: msg, status: this.getStatus() };
    } finally {
      this.opState = "idle";
    }
  }

  async transcribe(
    req: TinyAsrTranscribeRequest,
    signal?: AbortSignal,
  ): Promise<TinyAsrTranscribeResult> {
    if (signal?.aborted) {
      return { ok: false, text: "", cancelled: true, errorCode: "cancelled", error: "Cancelled" };
    }
    const runtime = this.getRuntimeInfo();
    if (!runtime.available) {
      return {
        ok: false,
        text: "",
        errorCode: "runtime-missing",
        error: runtime.detail,
      };
    }
    const installedCandidates = this.listInstalledCandidateCodes();
    if (installedCandidates.length === 0) {
      return {
        ok: false,
        text: "",
        errorCode: "not-installed",
        error: "No TinyASR language pack is installed yet. Open Settings → Speech to download English (~34 MB).",
      };
    }

    const reqId = req.requestId || randomUUID();
    this.activeTranscribeRequests.add(reqId);
    const t0 = Date.now();
    try {
      const pcmB64 = float32BytesToB64(req.audio);
      const requested = (req.language || "auto").trim();
      const isAuto = !requested || requested.toLowerCase() === "auto";
      const persisted = this.readPersistedStateSync();

      let targetLang = isAuto
        ? (req.fallbackLanguage && this.resolvePackForLanguage(req.fallbackLanguage)
            ? req.fallbackLanguage
            : persisted.lastDetectedLanguage && this.resolvePackForLanguage(persisted.lastDetectedLanguage)
              ? persisted.lastDetectedLanguage
              : installedCandidates.includes("en")
                ? "en"
                : installedCandidates[0])
        : requested;

      if (!this.resolvePackForLanguage(targetLang)) {
        // Never silently pick an unrelated language if user explicitly picked an uninstalled one.
        if (!isAuto) {
          return {
            ok: false,
            text: "",
            errorCode: "not-installed",
            error: `TinyASR language pack for "${requested}" is not installed. Download it in Settings → Speech.`,
          };
        }
        targetLang = installedCandidates[0];
      }

      const loaded = await this.ensureModelLoadedForLanguage(targetLang);
      if (signal?.aborted || !this.activeTranscribeRequests.has(reqId)) {
        return { ok: false, text: "", cancelled: true, errorCode: "cancelled", error: "Cancelled" };
      }

      let detectedLanguage = loaded.canonicalCode;
      let languageProbability: number | undefined;
      let persistedFallbackLanguage: string | undefined;

      // Auto-detection via TinyLID when multiple installed languages exist and user picked "auto".
      const candidateList =
        req.candidates && req.candidates.length > 0
          ? req.candidates.filter((c) => Boolean(this.resolvePackForLanguage(c)))
          : installedCandidates;

      if (isAuto && this.hasLid && candidateList.length > 1) {
        const lidRes = await this.sendRpc(
          "detect_language",
          { pcmF32B64: pcmB64, candidates: candidateList },
          15_000,
        );
        if (lidRes.ok && lidRes.detected && typeof lidRes.language === "string") {
          const prob = typeof lidRes.probability === "number" ? lidRes.probability : 0;
          const speechSec = typeof lidRes.speechSec === "number" ? lidRes.speechSec : 0;
          const decision = evaluateTinyLidDecision(speechSec, prob, true);
          languageProbability = prob;
          if (decision.accept) {
            detectedLanguage = lidRes.language;
            if (decision.persistAsFallback) {
              persistedFallbackLanguage = lidRes.language;
              this.writePersistedStateSync({
                ...persisted,
                lastDetectedLanguage: lidRes.language,
              });
            }
            if (normalizeTinyAsrCode(detectedLanguage) !== normalizeTinyAsrCode(loaded.canonicalCode)) {
              await this.ensureModelLoadedForLanguage(detectedLanguage);
            }
          }
        }
      }

      if (signal?.aborted || !this.activeTranscribeRequests.has(reqId)) {
        return { ok: false, text: "", cancelled: true, errorCode: "cancelled", error: "Cancelled" };
      }

      const trRes = await this.sendRpc(
        "transcribe_file",
        {
          pcmF32B64: pcmB64,
          language: detectedLanguage,
          beam: req.beam ?? 4,
          ...(req.contextPhrases && req.contextPhrases.length > 0
            ? { contextPhrases: req.contextPhrases }
            : {}),
        },
        45_000,
      );
      if (!trRes.ok) {
        return {
          ok: false,
          text: "",
          errorCode: "unknown",
          error: typeof trRes.error === "string" ? trRes.error : "TinyASR transcription failed.",
        };
      }

      return {
        ok: true,
        text: typeof trRes.text === "string" ? trRes.text : "",
        words: Array.isArray(trRes.words) ? (trRes.words as TinyAsrWord[]) : [],
        detectedLanguage,
        ...(languageProbability !== undefined ? { languageProbability } : {}),
        ...(persistedFallbackLanguage ? { persistedFallbackLanguage } : {}),
        latencyMs: Date.now() - t0,
        providerModel: `tinyasr-${detectedLanguage}`,
      };
    } catch (err) {
      if (signal?.aborted) {
        return { ok: false, text: "", cancelled: true, errorCode: "cancelled", error: "Cancelled" };
      }
      return {
        ok: false,
        text: "",
        errorCode: "unknown",
        error: sanitizeErrorText(err) || "TinyASR transcription failed.",
      };
    } finally {
      this.activeTranscribeRequests.delete(reqId);
    }
  }

  cancelTranscribe(requestId?: string): void {
    if (requestId) this.activeTranscribeRequests.delete(requestId);
    else this.activeTranscribeRequests.clear();
  }

  async sessionStart(req: TinyAsrSessionStartRequest): Promise<{
    ok: boolean;
    sessionId: string;
    language?: string;
    error?: string;
  }> {
    try {
      const requested = (req.language || "auto").trim();
      const installedCandidates = this.listInstalledCandidateCodes();
      if (installedCandidates.length === 0) {
        return {
          ok: false,
          sessionId: req.sessionId,
          error: "No TinyASR language pack is installed yet.",
        };
      }
      const persisted = this.readPersistedStateSync();
      const targetLang =
        !requested || requested.toLowerCase() === "auto"
          ? persisted.lastDetectedLanguage && this.resolvePackForLanguage(persisted.lastDetectedLanguage)
            ? persisted.lastDetectedLanguage
            : installedCandidates.includes("en")
              ? "en"
              : installedCandidates[0]
          : requested;

      const loaded = await this.ensureModelLoadedForLanguage(targetLang);
      const res = await this.sendRpc(
        "session_start",
        {
          sessionId: req.sessionId,
          language: loaded.canonicalCode,
          lowCpu: req.lowCpu ?? true,
          beam: req.beam ?? 4,
          ...(req.contextPhrases && req.contextPhrases.length > 0
            ? { contextPhrases: req.contextPhrases }
            : {}),
        },
        15_000,
      );
      if (!res.ok) {
        return {
          ok: false,
          sessionId: req.sessionId,
          error: typeof res.error === "string" ? res.error : "Failed to start TinyASR session.",
        };
      }
      const resolvedLang = typeof res.language === "string" ? res.language : loaded.canonicalCode;
      this.sessionMeta.set(req.sessionId, {
        language: resolvedLang,
        packFile: this.resolvePackForLanguage(resolvedLang)?.packFileName || "",
      });
      return { ok: true, sessionId: req.sessionId, language: resolvedLang };
    } catch (err) {
      return {
        ok: false,
        sessionId: req.sessionId,
        error: sanitizeErrorText(err) || "Failed to start TinyASR session.",
      };
    }
  }

  async sessionPush(sessionId: string, audio: Uint8Array): Promise<TinyAsrSessionPushResult> {
    try {
      const res = await this.sendRpc(
        "session_push",
        { sessionId, pcmF32B64: float32BytesToB64(audio) },
        20_000,
      );
      if (!res.ok) {
        return {
          ok: false,
          sessionId,
          events: [],
          error: typeof res.error === "string" ? res.error : "TinyASR stream push failed.",
        };
      }
      return {
        ok: true,
        sessionId,
        language: typeof res.language === "string" ? res.language : undefined,
        events: Array.isArray(res.events) ? (res.events as TinyAsrEvent[]) : [],
      };
    } catch (err) {
      return {
        ok: false,
        sessionId,
        events: [],
        error: sanitizeErrorText(err) || "TinyASR stream push failed.",
      };
    }
  }

  async sessionFinish(sessionId: string): Promise<TinyAsrSessionPushResult> {
    try {
      const res = await this.sendRpc("session_finish", { sessionId }, 20_000);
      this.sessionMeta.delete(sessionId);
      if (!res.ok) {
        return {
          ok: false,
          sessionId,
          events: [],
          error: typeof res.error === "string" ? res.error : "TinyASR stream finish failed.",
        };
      }
      return {
        ok: true,
        sessionId,
        language: typeof res.language === "string" ? res.language : undefined,
        events: Array.isArray(res.events) ? (res.events as TinyAsrEvent[]) : [],
      };
    } catch (err) {
      this.sessionMeta.delete(sessionId);
      return {
        ok: false,
        sessionId,
        events: [],
        error: sanitizeErrorText(err) || "TinyASR stream finish failed.",
      };
    }
  }

  sessionCancel(sessionId: string): void {
    this.sessionMeta.delete(sessionId);
    if (this.isRunning()) {
      void this.sendRpc("session_cancel", { sessionId }, 5_000).catch(() => undefined);
    }
  }

  async shutdown(): Promise<void> {
    if (!this.isRunning()) {
      this.handleProcessExit("TinyASR sidecar stopped.");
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
      this.handleProcessExit("TinyASR sidecar stopped.");
    }
  }

  forceKillSync(): void {
    this.shuttingDown = true;
    const child = this.proc;
    if (child && child.exitCode === null && child.signalCode === null) {
      try {
        child.kill("SIGKILL");
      } catch {
        // Ignore already-exited process.
      }
    }
    this.handleProcessExit("TinyASR sidecar stopped.");
  }
}

// Re-export reducer helpers for convenience in main/tests
export { applyTinyAsrEvents, createInitialTinyAsrTranscriptState, getTinyAsrDisplayText };

export const localTinyAsrManager = new LocalTinyAsrManager();
