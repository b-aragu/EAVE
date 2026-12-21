import type {
  SourceChannel,
  Speaker,
  SystemAudioBackendKind,
  SystemAudioCapabilities,
} from "@shared/types";
import {
  classifyAudioError,
  formatAudioFeedback,
  type FormattedFeedback,
} from "../../../shared/feedback";
import type { AudioSegmentMetadata } from "../../../shared/speakerAttribution";
import { concatFloat32, resampleTo16k, rms } from "./audioUtils";

export interface AudioChannelStatus {
  micActive: boolean;
  systemActive: boolean;
  micError?: string;
  systemError?: string;
  systemBackend?: SystemAudioBackendKind;
  micDeviceLabel?: string;
  systemSourceLabel?: string;
  requiresScreenSharePrompt?: boolean;
}

export interface EmittedUtteranceMeta extends AudioSegmentMetadata {
  recentSystemPeakRms: number;
}

export interface AudioEngineOptions {
  micEnabled: boolean;
  systemEnabled: boolean;
  micDeviceId?: string;
  vadThreshold: number;
  silenceMs: number;
  /** Fired with a finalized utterance, already resampled to 16 kHz mono, plus capture metadata. */
  onUtterance: (
    speaker: Speaker,
    samples16k: Float32Array,
    meta?: EmittedUtteranceMeta,
  ) => void;
  onLevel?: (speaker: Speaker, level: number) => void;
  onError?: (message: string) => void;
  onFeedback?: (fb: FormattedFeedback) => void;
  onChannelStatus?: (status: AudioChannelStatus) => void;
  onAllSourcesDisconnected?: () => void;
}

const MIN_UTTERANCE_SEC = 0.26;
const MIN_VOICED_MS = 160;
const MAX_UTTERANCE_SEC = 15;
const MAX_BUFFER_SAMPLES = 48_000 * (MAX_UTTERANCE_SEC + 1);
const MAX_SYS_RMS_HISTORY_MS = 8000;

interface ChannelStats {
  startedAt: number;
  voicedFrames: number;
  totalFrames: number;
  voicedMs: number;
  peakRms: number;
  rmsSum: number;
  noiseFloorAtStart: number;
}

interface Channel {
  speaker: Speaker;
  sourceChannel: SourceChannel;
  sourceId: string;
  deviceLabel: string;
  sampleRate: number;
  stream?: MediaStream;
  source?: MediaStreamAudioSourceNode;
  worklet?: AudioWorkletNode;
  processor?: ScriptProcessorNode;
  sink?: GainNode;
  nativeCaptureId?: string;
  nativeUnsubChunk?: () => void;
  nativeUnsubEnded?: () => void;
  collecting: boolean;
  buffer: Float32Array[];
  bufferLen: number;
  lastVoiceTs: number;
  reportedEnded?: boolean;
  trackRef?: MediaStreamTrack | null;
  noiseFloor: number;
  stats: ChannelStats;
}

function emptyStats(noiseFloor = 0.004): ChannelStats {
  return {
    startedAt: 0,
    voicedFrames: 0,
    totalFrames: 0,
    voicedMs: 0,
    peakRms: 0,
    rmsSum: 0,
    noiseFloorAtStart: noiseFloor,
  };
}

/** Checks native main-process loopback audio availability (PipeWire/PulseAudio on Linux). */
export async function getSystemAudioCapabilities(): Promise<SystemAudioCapabilities> {
  try {
    const fn = window.eave?.systemAudio?.getCapabilities;
    if (typeof fn === "function") {
      return await fn();
    }
  } catch {
    // Fall back below when IPC unavailable (e.g. unit tests)
  }
  return {
    available: false,
    backend: "display-media",
    sourceLabel: "System call audio",
    detail: "Uses browser display loopback when available.",
    requiresScreenSharePrompt: true,
  };
}

/** Shared helper for opening the selected (or default) microphone stream. */
export async function openMicrophoneStream(micDeviceId?: string): Promise<MediaStream> {
  const baseAudio: MediaTrackConstraints = {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
    channelCount: 1,
  };
  if (micDeviceId) {
    try {
      return await navigator.mediaDevices.getUserMedia({
        audio: { ...baseAudio, deviceId: { exact: micDeviceId } },
      });
    } catch (err) {
      // If the previously selected device was unplugged, fall back to system default.
      if (err instanceof DOMException && err.name === "OverconstrainedError") {
        return navigator.mediaDevices.getUserMedia({ audio: baseAudio });
      }
      throw err;
    }
  }
  return navigator.mediaDevices.getUserMedia({ audio: baseAudio });
}

/**
 * Fallback display-media loopback capture for platforms without native audio loopback
 * (e.g. Windows desktopCapturer loopback). Explicitly avoids being called on Linux
 * when PipeWire/PulseAudio loopback is available so no screen-sharing dialog appears.
 */
export async function openSystemAudioStream(): Promise<MediaStream> {
  const display = await navigator.mediaDevices.getDisplayMedia({
    video: true,
    audio: true,
  });
  display.getVideoTracks().forEach((t) => t.stop());
  const audioTracks = display.getAudioTracks();
  if (audioTracks.length === 0) {
    throw new Error(
      "No call audio track was shared. On Linux, PipeWire/PulseAudio monitor capture avoids screen sharing; on macOS, install BlackHole for system audio loopback.",
    );
  }
  return new MediaStream(audioTracks);
}

/** Lists available audio input devices (labels populate after mic permission is granted). */
export async function listMicrophoneDevices(): Promise<MediaDeviceInfo[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const all = await navigator.mediaDevices.enumerateDevices();
  return all.filter((d) => d.kind === "audioinput");
}

/**
 * Lightweight single-source diagnostic probe reusing the exact same capture helpers
 * and RMS metering as AudioEngine. Lets users verify Mic and Call Audio independently
 * without triggering screen sharing on Linux PipeWire.
 */
export class AudioProbe {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private processor: ScriptProcessorNode | null = null;
  private sink: GainNode | null = null;
  private trackRef: MediaStreamTrack | null = null;
  private nativeActive = false;
  private nativeUnsubs: Array<() => void> = [];
  private startSeq = 0;

  async start(
    kind: "microphone" | "system",
    opts: {
      micDeviceId?: string;
      onLevel: (level: number, detected: boolean) => void;
      onEnded?: () => void;
    },
  ): Promise<{ label: string; backend?: SystemAudioBackendKind }> {
    this.stop();
    const seq = ++this.startSeq;

    try {
      if (kind === "system") {
        const caps = await getSystemAudioCapabilities();
        if (seq !== this.startSeq) return { label: "" };
        if (caps.available && window.eave?.systemAudio) {
          const captureId = `probe-sys-${Date.now()}`;
          let detected = false;
          const offChunk = window.eave.systemAudio.onChunk((ev) => {
            if (seq !== this.startSeq || ev.captureId !== captureId) return;
            const level = ev.peakRms || rms(ev.samples);
            if (level > 0.008) detected = true;
            opts.onLevel(level, detected);
          });
          const offEnded = window.eave.systemAudio.onEnded((ev) => {
            if (seq !== this.startSeq || ev.captureId !== captureId) return;
            this.stop();
            opts.onEnded?.();
          });
          this.nativeUnsubs = [offChunk, offEnded];
          this.nativeActive = true;
          const started = await window.eave.systemAudio.start(captureId);
          if (seq !== this.startSeq) {
            this.stop();
            return { label: "" };
          }
          if (!started.ok) {
            this.stop();
            throw new Error(started.error || "Could not start PipeWire/PulseAudio loopback.");
          }
          return {
            label: started.sourceLabel || caps.sourceLabel,
            backend: started.backend,
          };
        }
      }

      const stream =
        kind === "microphone"
          ? await openMicrophoneStream(opts.micDeviceId)
          : await openSystemAudioStream();

      if (seq !== this.startSeq) {
        stream.getTracks().forEach((t) => {
          t.onended = null;
          t.stop();
        });
        return { label: "" };
      }

      this.stream = stream;
      const track = stream.getAudioTracks()[0];
      this.trackRef = track;
      if (track) {
        track.onended = () => {
          this.stop();
          opts.onEnded?.();
        };
      }

      this.ctx = new AudioContext();
      if (this.ctx.state === "suspended") await this.ctx.resume();
      if (seq !== this.startSeq || !this.ctx) {
        return { label: "" };
      }

      this.source = this.ctx.createMediaStreamSource(stream);
      this.processor = this.ctx.createScriptProcessor(2048, 1, 1);
      this.sink = this.ctx.createGain();
      this.sink.gain.value = 0;

      let detected = false;
      this.processor.onaudioprocess = (e): void => {
        const level = rms(e.inputBuffer.getChannelData(0));
        if (level > 0.008) detected = true;
        opts.onLevel(level, detected);
      };

      this.source.connect(this.processor);
      this.processor.connect(this.sink);
      this.sink.connect(this.ctx.destination);

      return {
        label: track?.label || (kind === "microphone" ? "Default microphone" : "System call audio"),
        backend: kind === "system" ? "display-media" : undefined,
      };
    } catch (err) {
      this.stop();
      throw err;
    }
  }

  stop(): void {
    this.startSeq += 1;
    if (this.nativeActive) {
      this.nativeActive = false;
      for (const off of this.nativeUnsubs) {
        try {
          off();
        } catch {
          /* ignore */
        }
      }
      this.nativeUnsubs = [];
      void window.eave?.systemAudio?.stop?.().catch(() => undefined);
    }
    try {
      if (this.processor) this.processor.onaudioprocess = null;
      this.source?.disconnect();
      this.processor?.disconnect();
      this.sink?.disconnect();
      if (this.trackRef) {
        this.trackRef.onended = null;
        this.trackRef = null;
      }
      this.stream?.getTracks().forEach((t) => {
        t.onended = null;
        t.stop();
      });
    } catch {
      /* ignore */
    }
    this.source = null;
    this.processor = null;
    this.sink = null;
    this.stream = null;
    this.ctx?.close().catch(() => undefined);
    this.ctx = null;
  }
}

/**
 * Captures the microphone ("you") and system/loopback audio ("them") cleanly on
 * completely separate pipelines, runs a voiced-energy-gated VAD on each, and emits
 * one 16 kHz mono utterance with capture/energy metadata whenever a speaker pauses.
 */
export class AudioEngine {
  private ctx: AudioContext | null = null;
  private channels: Channel[] = [];
  private stopping = false;
  private startSeq = 0;
  private workletReady = false;
  private onDeviceChange: (() => void) | null = null;
  private systemRmsHistory: Array<{ ts: number; rms: number }> = [];
  private segmentSeq = 0;
  private channelStatus: AudioChannelStatus = { micActive: false, systemActive: false };

  constructor(private opts: AudioEngineOptions) {}

  /** Updates live VAD threshold and silence duration while audio capture is active. */
  updateTuning(patch: { vadThreshold?: number; silenceMs?: number }): void {
    if (typeof patch.vadThreshold === "number" && Number.isFinite(patch.vadThreshold)) {
      this.opts.vadThreshold = Math.max(0.002, Math.min(0.2, patch.vadThreshold));
    }
    if (typeof patch.silenceMs === "number" && Number.isFinite(patch.silenceMs)) {
      this.opts.silenceMs = Math.max(200, Math.min(5000, Math.round(patch.silenceMs)));
    }
  }

  /** Returns active clamped VAD threshold and silence duration. */
  getTuning(): { vadThreshold: number; silenceMs: number } {
    return { vadThreshold: this.opts.vadThreshold, silenceMs: this.opts.silenceMs };
  }

  private recordSystemEnergy(rmsVal: number, now: number): void {
    this.systemRmsHistory.push({ ts: now, rms: rmsVal });
    const cutoff = now - MAX_SYS_RMS_HISTORY_MS;
    while (this.systemRmsHistory.length > 0 && this.systemRmsHistory[0].ts < cutoff) {
      this.systemRmsHistory.shift();
    }
  }

  private getRecentSystemPeakRms(startTs: number, endTs: number): number {
    let peak = 0;
    const from = startTs - 1200;
    for (let i = this.systemRmsHistory.length - 1; i >= 0; i--) {
      const sample = this.systemRmsHistory[i];
      if (sample.ts < from) break;
      if (sample.ts <= endTs && sample.rms > peak) peak = sample.rms;
    }
    return peak;
  }

  private notifyDisconnect(speaker: Speaker, ch?: Channel, customError?: string): void {
    if (this.stopping) return;
    if (ch?.reportedEnded) return;
    if (ch) ch.reportedEnded = true;
    const fb = formatAudioFeedback(speaker === "you" ? "mic-disconnected" : "system-disconnected");
    const msg = customError ? `${fb.message} (${customError})` : fb.message;
    this.channelStatus = {
      ...this.channelStatus,
      ...(speaker === "you"
        ? { micActive: false, micError: msg }
        : { systemActive: false, systemError: msg }),
    };
    this.opts.onChannelStatus?.({ ...this.channelStatus });
    this.opts.onFeedback?.({ ...fb, message: msg });
    this.opts.onError?.(msg);
    if (this.channels.length > 0 && this.channels.every((c) => c.reportedEnded)) {
      const onAll = this.opts.onAllSourcesDisconnected;
      this.stop();
      onAll?.();
    }
  }

  async start(): Promise<void> {
    this.stop();
    const seq = ++this.startSeq;
    this.stopping = false;
    this.systemRmsHistory = [];
    this.channelStatus = {
      micActive: false,
      systemActive: false,
      systemBackend: this.opts.systemEnabled ? undefined : "disabled",
    };

    const releaseStream = (stream: MediaStream): void => {
      stream.getTracks().forEach((t) => {
        t.onended = null;
        t.stop();
      });
    };

    try {
      let rate = 16000;
      if (this.opts.micEnabled || this.opts.systemEnabled) {
        const ctx = new AudioContext();
        this.ctx = ctx;
        ctx.onstatechange = () => {
          if (
            !this.stopping &&
            this.ctx === ctx &&
            ctx.state === "suspended" &&
            this.channels.length > 0
          ) {
            void ctx.resume().catch(() => undefined);
          }
        };

        if (ctx.state === "suspended") {
          await ctx.resume();
        }
        if (this.stopping || seq !== this.startSeq) return;

        this.workletReady = false;
        if (
          typeof AudioWorkletNode !== "undefined" &&
          ctx.audioWorklet &&
          typeof window !== "undefined"
        ) {
          try {
            const workletUrl = new URL("./vadCaptureWorklet.js", window.location.href).href;
            await ctx.audioWorklet.addModule(workletUrl);
            if (this.stopping || seq !== this.startSeq) return;
            this.workletReady = true;
          } catch {
            this.workletReady = false;
          }
        }
        rate = ctx.sampleRate;
      }

      if (this.opts.micEnabled) {
        try {
          const mic = await openMicrophoneStream(this.opts.micDeviceId);
          if (this.stopping || seq !== this.startSeq) {
            releaseStream(mic);
            return;
          }
          const track = mic.getAudioTracks()[0];
          const label = track?.label || "Default microphone";
          const ch = this.addWebAudioChannel(
            "you",
            "mic",
            this.opts.micDeviceId || track?.id || "default-mic",
            label,
            mic,
            rate,
          );
          if (ch && track) {
            ch.trackRef = track;
            track.onended = () => this.notifyDisconnect("you", ch);
          }
          if (ch) {
            this.channelStatus.micActive = true;
            this.channelStatus.micDeviceLabel = label;
          }
        } catch (err) {
          if (this.stopping || seq !== this.startSeq) return;
          const fb = formatAudioFeedback(classifyAudioError("microphone", err));
          this.channelStatus.micError = fb.message;
          this.opts.onFeedback?.(fb);
          this.opts.onError?.(fb.message);
        }
      }

      if (this.stopping || seq !== this.startSeq) return;

      if (this.opts.systemEnabled) {
        try {
          const caps = await getSystemAudioCapabilities();
          if (this.stopping || seq !== this.startSeq) return;
          this.channelStatus.requiresScreenSharePrompt = caps.requiresScreenSharePrompt;

          if (caps.available && window.eave?.systemAudio) {
            const captureId = `live-sys-${Date.now()}`;
            const maxSamples = Math.min(MAX_BUFFER_SAMPLES, 16000 * MAX_UTTERANCE_SEC);
            const ch: Channel = {
              speaker: "them",
              sourceChannel: "system",
              sourceId: `native:${caps.backend}`,
              deviceLabel: caps.sourceLabel,
              sampleRate: 16000,
              nativeCaptureId: captureId,
              collecting: false,
              buffer: [],
              bufferLen: 0,
              lastVoiceTs: 0,
              noiseFloor: Math.max(0.003, this.opts.vadThreshold * 0.45),
              stats: emptyStats(Math.max(0.003, this.opts.vadThreshold * 0.45)),
            };

            const offChunk = window.eave.systemAudio.onChunk((ev) => {
              if (this.stopping || seq !== this.startSeq || ev.captureId !== captureId) return;
              this.processAudioChunk("them", ch, ev.samples, ev.sampleRate || 16000, maxSamples, false);
            });
            const offEnded = window.eave.systemAudio.onEnded((ev) => {
              if (this.stopping || seq !== this.startSeq || ev.captureId !== captureId) return;
              this.notifyDisconnect("them", ch, ev.reason);
            });

            ch.nativeUnsubChunk = offChunk;
            ch.nativeUnsubEnded = offEnded;

            const res = await window.eave.systemAudio.start(captureId);
            if (this.stopping || seq !== this.startSeq) {
              offChunk();
              offEnded();
              void window.eave.systemAudio.stop().catch(() => undefined);
              return;
            }
            if (!res.ok) {
              offChunk();
              offEnded();
              throw new Error(res.error || "Native system audio capture unavailable.");
            }
            ch.deviceLabel = res.sourceLabel || caps.sourceLabel;
            this.channels.push(ch);
            this.channelStatus.systemActive = true;
            this.channelStatus.systemBackend = res.backend;
            this.channelStatus.systemSourceLabel = ch.deviceLabel;
            this.channelStatus.requiresScreenSharePrompt = false;
          } else if (caps.backend === "unavailable") {
            // Host lacks PipeWire/PulseAudio loopback tools — report clearly without sneaking a screen share prompt
            this.channelStatus.systemBackend = "unavailable";
            this.channelStatus.systemError = caps.detail;
            this.opts.onFeedback?.({
              dedupeKey: "audio:system-unavailable",
              tone: "warning",
              title: "System audio capture unavailable",
              message: caps.detail,
              blocking: false,
              action: { label: "Audio settings", kind: "open-audio-settings" },
            });
          } else {
            const audioOnly = await openSystemAudioStream();
            if (this.stopping || seq !== this.startSeq) {
              releaseStream(audioOnly);
              return;
            }
            const track = audioOnly.getAudioTracks()[0];
            const label = track?.label || "System / call audio";
            const ch = this.addWebAudioChannel(
              "them",
              "system",
              track?.id || "display-loopback",
              label,
              audioOnly,
              rate,
            );
            if (ch && track) {
              ch.trackRef = track;
              track.onended = () => this.notifyDisconnect("them", ch);
            }
            if (ch) {
              this.channelStatus.systemActive = true;
              this.channelStatus.systemBackend = "display-media";
              this.channelStatus.systemSourceLabel = label;
            }
          }
        } catch (err) {
          if (this.stopping || seq !== this.startSeq) return;
          const fb = formatAudioFeedback(classifyAudioError("system", err));
          this.channelStatus.systemBackend = "unavailable";
          this.channelStatus.systemError = fb.message;
          this.opts.onFeedback?.(fb);
          this.opts.onError?.(fb.message);
        }
      }

      if (this.stopping || seq !== this.startSeq) return;

      if (this.channels.length === 0) {
        const fb = formatAudioFeedback("no-audio-sources");
        this.opts.onChannelStatus?.({ ...this.channelStatus });
        this.opts.onFeedback?.(fb);
        throw new Error(fb.message);
      }

      this.opts.onChannelStatus?.({ ...this.channelStatus });

      if (typeof navigator !== "undefined" && navigator.mediaDevices?.addEventListener) {
        this.onDeviceChange = (): void => {
          if (this.stopping) return;
          for (const ch of [...this.channels]) {
            if (this.stopping) break;
            if (!ch.stream) continue;
            const tracks = ch.stream.getAudioTracks();
            if (tracks.length > 0 && tracks.every((t) => t.readyState === "ended")) {
              this.notifyDisconnect(ch.speaker, ch);
            }
          }
        };
        navigator.mediaDevices.addEventListener("devicechange", this.onDeviceChange);
      }
    } catch (err) {
      this.stop();
      throw err;
    }
  }

  private processAudioChunk(
    speaker: Speaker,
    ch: Channel,
    input: Float32Array,
    rate: number,
    maxSamples: number,
    cloneForBuffer: boolean,
  ): void {
    if (this.stopping || input.length === 0) return;
    const level = rms(input);
    this.opts.onLevel?.(speaker, level);
    const now = performance.now();
    const wallNow = Date.now();
    if (speaker === "them") {
      this.recordSystemEnergy(level, wallNow);
    }

    const effectiveThreshold = Math.max(this.opts.vadThreshold, ch.noiseFloor * 2.15);
    const releaseThreshold = effectiveThreshold * 0.8;
    const voiced = ch.collecting ? level > releaseThreshold : level > effectiveThreshold;
    const chunkMs = (input.length / rate) * 1000;

    if (!voiced && !ch.collecting) {
      // Adaptive ambient noise floor tracking on non-speech frames
      const clampedLevel = Math.max(0.0015, Math.min(0.04, level));
      ch.noiseFloor = Math.max(0.002, Math.min(0.035, ch.noiseFloor * 0.96 + clampedLevel * 0.04));
    }

    if (voiced) {
      if (!ch.collecting) {
        ch.collecting = true;
        ch.stats = {
          startedAt: wallNow,
          voicedFrames: 0,
          totalFrames: 0,
          voicedMs: 0,
          peakRms: 0,
          rmsSum: 0,
          noiseFloorAtStart: ch.noiseFloor,
        };
      }
      ch.lastVoiceTs = now;
      ch.stats.voicedFrames += 1;
      ch.stats.totalFrames += 1;
      ch.stats.voicedMs += chunkMs;
      ch.stats.rmsSum += level;
      if (level > ch.stats.peakRms) ch.stats.peakRms = level;
      ch.buffer.push(cloneForBuffer ? new Float32Array(input) : input);
      ch.bufferLen += input.length;
      if (ch.bufferLen >= maxSamples) this.flush(speaker, ch, rate);
    } else if (ch.collecting) {
      ch.stats.totalFrames += 1;
      ch.stats.rmsSum += level;
      ch.buffer.push(cloneForBuffer ? new Float32Array(input) : input);
      ch.bufferLen += input.length;
      if (ch.bufferLen >= maxSamples || now - ch.lastVoiceTs >= this.opts.silenceMs) {
        this.flush(speaker, ch, rate);
      }
    }
  }

  private addWebAudioChannel(
    speaker: Speaker,
    sourceChannel: SourceChannel,
    sourceId: string,
    deviceLabel: string,
    stream: MediaStream,
    rate: number,
  ): Channel | undefined {
    if (!this.ctx) return undefined;
    const source = this.ctx.createMediaStreamSource(stream);
    const sink = this.ctx.createGain();
    sink.gain.value = 0;

    const ch: Channel = {
      speaker,
      sourceChannel,
      sourceId,
      deviceLabel,
      sampleRate: rate,
      stream,
      source,
      sink,
      collecting: false,
      buffer: [],
      bufferLen: 0,
      lastVoiceTs: 0,
      noiseFloor: Math.max(0.003, this.opts.vadThreshold * 0.45),
      stats: emptyStats(Math.max(0.003, this.opts.vadThreshold * 0.45)),
    };

    const maxSamples = Math.min(MAX_BUFFER_SAMPLES, Math.ceil(rate * MAX_UTTERANCE_SEC));

    if (this.workletReady) {
      try {
        const worklet = new AudioWorkletNode(this.ctx, "eave-vad-capture", {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        ch.worklet = worklet;
        worklet.port.onmessage = (ev: MessageEvent<{ chunk?: Float32Array }>): void => {
          const chunk = ev.data?.chunk;
          if (!chunk || chunk.length === 0) return;
          this.processAudioChunk(speaker, ch, chunk, rate, maxSamples, false);
        };
        source.connect(worklet);
        worklet.connect(sink);
        sink.connect(this.ctx.destination);
        this.channels.push(ch);
        return ch;
      } catch {
        ch.worklet = undefined;
      }
    }

    const processor = this.ctx.createScriptProcessor(4096, 1, 1);
    ch.processor = processor;
    processor.onaudioprocess = (e): void => {
      this.processAudioChunk(speaker, ch, e.inputBuffer.getChannelData(0), rate, maxSamples, true);
    };

    source.connect(processor);
    processor.connect(sink);
    sink.connect(this.ctx.destination);
    this.channels.push(ch);
    return ch;
  }

  private flush(speaker: Speaker, ch: Channel, rate: number): void {
    const { buffer, bufferLen, stats } = ch;
    const noiseFloor = Math.max(0.0015, stats.noiseFloorAtStart || ch.noiseFloor || 0.004);
    ch.buffer = [];
    ch.bufferLen = 0;
    ch.collecting = false;
    ch.stats = emptyStats(ch.noiseFloor);
    if (this.stopping) return;
    if (bufferLen / rate < MIN_UTTERANCE_SEC) return;

    const snrRatio = stats.peakRms / noiseFloor;
    const minPeak = Math.max(this.opts.vadThreshold * 1.2, 0.008);
    const isStrongShortReply =
      stats.voicedMs >= MIN_VOICED_MS &&
      snrRatio >= 2.2 &&
      stats.peakRms >= Math.max(this.opts.vadThreshold * 1.4, 0.014);

    // Reject tiny isolated noise spikes, steady fan hum, or low-SNR room noise
    if (stats.peakRms < minPeak || snrRatio < 1.8) {
      return;
    }
    if (!isStrongShortReply && stats.voicedMs < 220) {
      return;
    }

    const merged = concatFloat32(buffer);
    const samples16k = resampleTo16k(merged, rate);
    if (this.stopping || samples16k.length < 1600) return;

    const endedAt = Date.now();
    const startedAt = stats.startedAt || endedAt - Math.round((samples16k.length / 16000) * 1000);
    const meta: EmittedUtteranceMeta = {
      segmentId: `seg-${++this.segmentSeq}-${startedAt}`,
      sourceId: ch.sourceId,
      sourceChannel: ch.sourceChannel,
      deviceLabel: ch.deviceLabel,
      startedAt,
      endedAt,
      durationMs: Math.round((samples16k.length / 16000) * 1000),
      sampleRate: 16000,
      channels: 1,
      peakRms: Number(stats.peakRms.toFixed(4)),
      avgRms: Number((stats.rmsSum / Math.max(1, stats.totalFrames)).toFixed(4)),
      voicedRatio: Number((stats.voicedFrames / Math.max(1, stats.totalFrames)).toFixed(3)),
      noiseFloor: Number(noiseFloor.toFixed(4)),
      snrRatio: Number(snrRatio.toFixed(2)),
      recentSystemPeakRms:
        speaker === "you"
          ? Number(this.getRecentSystemPeakRms(startedAt, endedAt).toFixed(4))
          : Number(stats.peakRms.toFixed(4)),
    };
    this.opts.onUtterance(speaker, samples16k, meta);
  }

  stop(): void {
    this.startSeq += 1;
    this.stopping = true;
    this.systemRmsHistory = [];
    if (
      this.onDeviceChange &&
      typeof navigator !== "undefined" &&
      navigator.mediaDevices?.removeEventListener
    ) {
      navigator.mediaDevices.removeEventListener("devicechange", this.onDeviceChange);
    }
    this.onDeviceChange = null;

    let stoppedNative = false;
    for (const ch of this.channels) {
      try {
        ch.buffer = [];
        ch.bufferLen = 0;
        ch.collecting = false;
        ch.stats = emptyStats();
        if (ch.nativeCaptureId) {
          ch.nativeUnsubChunk?.();
          ch.nativeUnsubEnded?.();
          stoppedNative = true;
        }
        if (ch.worklet) {
          ch.worklet.port.onmessage = null;
          ch.worklet.disconnect();
        }
        if (ch.processor) {
          ch.processor.onaudioprocess = null;
          ch.processor.disconnect();
        }
        ch.source?.disconnect();
        ch.sink?.disconnect();
        if (ch.trackRef) {
          ch.trackRef.onended = null;
          ch.trackRef = null;
        }
        ch.stream?.getTracks().forEach((t) => {
          t.onended = null;
          t.stop();
        });
      } catch {
        /* ignore */
      }
    }
    if (stoppedNative) {
      void window.eave?.systemAudio?.stop?.().catch(() => undefined);
    }
    this.channels = [];
    this.channelStatus = { micActive: false, systemActive: false };
    this.opts.onChannelStatus?.({ micActive: false, systemActive: false });
    this.opts.onLevel?.("you", 0);
    this.opts.onLevel?.("them", 0);
    if (this.ctx) {
      this.ctx.onstatechange = null;
      this.ctx.close().catch(() => undefined);
    }
    this.ctx = null;
  }
}

export function formatAudioError(source: "microphone" | "system", err: unknown): string {
  return formatAudioFeedback(classifyAudioError(source, err)).message;
}
