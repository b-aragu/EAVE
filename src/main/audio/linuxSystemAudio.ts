import { execFileSync, spawn, type ChildProcessByStdio } from "node:child_process";
import { accessSync, constants } from "node:fs";
import { delimiter, join } from "node:path";
import type { Readable } from "node:stream";
import type { SystemAudioBackendKind, SystemAudioCapabilities } from "@shared/types";

export interface SystemAudioChunkEvent {
  captureId: string;
  samples: Float32Array;
  sampleRate: number;
  peakRms: number;
}

export interface SystemAudioEndedEvent {
  captureId: string;
  reason: string;
  unexpected: boolean;
}

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 2048; // 128ms @ 16 kHz mono
const BYTES_PER_SAMPLE = 2; // s16le

export function hasExecutableInPath(cmd: string, envPath: string = process.env.PATH ?? ""): boolean {
  if (!cmd) return false;
  if (cmd.includes("/")) {
    try {
      accessSync(cmd, constants.X_OK);
      return true;
    } catch {
      return false;
    }
  }
  const dirs = envPath.split(delimiter).filter(Boolean);
  for (const dir of dirs) {
    try {
      accessSync(join(dir, cmd), constants.X_OK);
      return true;
    } catch {
      // Continue checking remaining PATH entries.
    }
  }
  return false;
}

function hasBinary(cmd: string): boolean {
  return hasExecutableInPath(cmd);
}

function getDefaultPulseMonitorSource(): string | null {
  try {
    const sink = execFileSync("pactl", ["get-default-sink"], {
      encoding: "utf-8",
      timeout: 1500,
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
    if (!sink || /\s/.test(sink)) return null;
    return `${sink}.monitor`;
  } catch {
    return null;
  }
}

const capabilityCache = new Map<NodeJS.Platform, SystemAudioCapabilities>();

/**
 * Detects whether this Linux host supports native audio-only system loopback
 * via PipeWire (`pw-record -P stream.capture.sink=true`) or PulseAudio monitor (`parec`),
 * avoiding `getDisplayMedia` screen-sharing prompts altogether.
 */
export function detectLinuxSystemAudioBackend(
  platform: NodeJS.Platform = process.platform,
  forceRefresh = false,
): SystemAudioCapabilities {
  if (!forceRefresh && capabilityCache.has(platform)) {
    return capabilityCache.get(platform)!;
  }

  let result: SystemAudioCapabilities;
  if (platform !== "linux") {
    result = {
      available: false,
      backend: "display-media",
      sourceLabel: platform === "win32" ? "System loopback (OS)" : "Call audio capture",
      detail:
        platform === "darwin"
          ? "macOS requires a screen/window audio grant or virtual loopback device (e.g. BlackHole)."
          : "Uses system display loopback capture when enabled.",
      requiresScreenSharePrompt: true,
    };
  } else if (hasBinary("pw-record")) {
    result = {
      available: true,
      backend: "pipewire-loopback",
      sourceLabel: "PipeWire system output (audio only)",
      detail:
        "Captures speaker/call playback natively through PipeWire without requesting screen sharing or video.",
      requiresScreenSharePrompt: false,
    };
  } else if (hasBinary("parec")) {
    const monitor = getDefaultPulseMonitorSource();
    result = {
      available: true,
      backend: "pulseaudio-monitor",
      sourceLabel: monitor ? `PulseAudio monitor (${monitor})` : "PulseAudio sink monitor",
      detail:
        "Captures speaker/call playback natively through PulseAudio monitor without screen sharing.",
      requiresScreenSharePrompt: false,
    };
  } else {
    result = {
      available: false,
      backend: "unavailable",
      sourceLabel: "No native Linux loopback tool found",
      detail:
        "Install PipeWire audio utilities (`pw-record` / `pipewire-bin`) to capture call audio without Wayland screen-sharing prompts.",
      requiresScreenSharePrompt: true,
    };
  }

  capabilityCache.set(platform, result);
  return result;
}

export class LinuxSystemAudioManager {
  private proc: ChildProcessByStdio<null, Readable, Readable> | null = null;
  private activeCaptureId: string | null = null;
  private activeBackend: SystemAudioBackendKind = "unavailable";
  private sourceLabel = "";
  private stopping = false;
  private trailingByte: number | null = null;
  private sampleAccum = new Float32Array(CHUNK_SAMPLES);
  private sampleWritePos = 0;

  getCapabilities(forceRefresh = false): SystemAudioCapabilities {
    return detectLinuxSystemAudioBackend(process.platform, forceRefresh);
  }

  isRunning(): boolean {
    return this.proc !== null && !this.stopping;
  }

  start(opts: {
    captureId: string;
    onChunk: (ev: SystemAudioChunkEvent) => void;
    onEnded: (ev: SystemAudioEndedEvent) => void;
  }): {
    ok: boolean;
    backend: SystemAudioBackendKind;
    sourceLabel: string;
    error?: string;
  } {
    this.stop("restarted");

    const caps = detectLinuxSystemAudioBackend();
    if (!caps.available) {
      return {
        ok: false,
        backend: caps.backend,
        sourceLabel: caps.sourceLabel,
        error: caps.detail,
      };
    }

    let bin: string;
    let args: string[];
    if (caps.backend === "pipewire-loopback") {
      bin = "pw-record";
      args = [
        `--format=s16`,
        `--rate=${TARGET_SAMPLE_RATE}`,
        "--channels=1",
        "--latency=64ms",
        "-P",
        "stream.capture.sink=true",
        "-",
      ];
    } else {
      const monitor = getDefaultPulseMonitorSource();
      bin = "parec";
      args = [
        "--format=s16le",
        `--rate=${TARGET_SAMPLE_RATE}`,
        "--channels=1",
        ...(monitor ? [`--device=${monitor}`] : []),
      ];
    }

    this.stopping = false;
    this.trailingByte = null;
    this.sampleWritePos = 0;
    this.activeCaptureId = opts.captureId;
    this.activeBackend = caps.backend;
    this.sourceLabel = caps.sourceLabel;

    let proc: ChildProcessByStdio<null, Readable, Readable>;
    try {
      proc = spawn(bin, args, {
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch (err) {
      this.activeCaptureId = null;
      return {
        ok: false,
        backend: caps.backend,
        sourceLabel: caps.sourceLabel,
        error:
          err instanceof Error
            ? `Failed to start native system audio (${bin}): ${err.message}`
            : `Failed to start native system audio (${bin}).`,
      };
    }

    this.proc = proc;
    const captureId = opts.captureId;
    let stderrTail = "";

    proc.stderr.on("data", (chunk: Buffer) => {
      stderrTail = `${stderrTail}${chunk.toString("utf8")}`.slice(-300);
    });

    proc.stdout.on("data", (rawChunk: Buffer) => {
      if (this.stopping || this.proc !== proc || this.activeCaptureId !== captureId) return;
      if (!rawChunk || rawChunk.length === 0) return;

      let buf = rawChunk;
      if (this.trailingByte !== null) {
        buf = Buffer.concat([Buffer.from([this.trailingByte]), rawChunk]);
        this.trailingByte = null;
      }

      if (buf.length % BYTES_PER_SAMPLE !== 0) {
        this.trailingByte = buf[buf.length - 1];
        buf = buf.subarray(0, buf.length - 1);
      }

      const sampleCount = Math.floor(buf.length / BYTES_PER_SAMPLE);
      for (let i = 0; i < sampleCount; i++) {
        const s16 = buf.readInt16LE(i * BYTES_PER_SAMPLE);
        this.sampleAccum[this.sampleWritePos++] = s16 < 0 ? s16 / 0x8000 : s16 / 0x7fff;
        if (this.sampleWritePos >= CHUNK_SAMPLES) {
          const samples = new Float32Array(this.sampleAccum);
          this.sampleWritePos = 0;
          let sumSq = 0;
          for (let j = 0; j < samples.length; j++) {
            sumSq += samples[j] * samples[j];
          }
          const peakRms = Math.sqrt(sumSq / samples.length);
          opts.onChunk({
            captureId,
            samples,
            sampleRate: TARGET_SAMPLE_RATE,
            peakRms,
          });
        }
      }
    });

    const finalizeExit = (code: number | null, signal: NodeJS.Signals | null): void => {
      const wasExpected = this.stopping || this.proc !== proc || this.activeCaptureId !== captureId;
      if (this.proc === proc) {
        this.proc = null;
        this.activeCaptureId = null;
      }
      if (wasExpected) return;
      const reason =
        stderrTail.trim() ||
        (signal
          ? `System audio stream terminated (${signal}).`
          : `System audio stream stopped (exit code ${code ?? "unknown"}).`);
      opts.onEnded({
        captureId,
        reason,
        unexpected: true,
      });
    };

    proc.on("error", (err) => {
      stderrTail = err.message;
      finalizeExit(null, null);
    });
    proc.on("exit", (code, signal) => {
      finalizeExit(code, signal);
    });

    return {
      ok: true,
      backend: caps.backend,
      sourceLabel: caps.sourceLabel,
    };
  }

  stop(reason = "stopped"): void {
    void reason;
    this.stopping = true;
    this.activeCaptureId = null;
    this.trailingByte = null;
    this.sampleWritePos = 0;
    const p = this.proc;
    this.proc = null;
    if (!p) return;
    try {
      p.stdout.removeAllListeners();
      p.stderr.removeAllListeners();
      if (p.exitCode !== null || p.signalCode !== null) return;
      p.kill("SIGTERM");
      const killTimer = setTimeout(() => {
        try {
          if (p.exitCode === null && p.signalCode === null) {
            p.kill("SIGKILL");
          }
        } catch {
          /* ignore */
        }
      }, 450);
      p.once("exit", () => clearTimeout(killTimer));
      if (typeof killTimer.unref === "function") killTimer.unref();
    } catch {
      /* ignore */
    }
  }

  getActiveInfo(): { backend: SystemAudioBackendKind; sourceLabel: string } {
    return {
      backend: this.activeBackend,
      sourceLabel: this.sourceLabel,
    };
  }
}
