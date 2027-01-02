import { useEffect, useMemo, useRef, useState } from "react";
import { sanitizeErrorText } from "@shared/feedback";
import {
  DEFAULT_TTS_SETTINGS,
  GEMINI_TTS_MODELS,
  GROQ_TTS_MODELS,
  NEUTTS_APPROX_DOWNLOAD_MB,
  NEUTTS_APPROX_RAM_GB,
  NEUTTS_SUPPORTED_LANGUAGES,
  OPENAI_TTS_MODELS,
  encodeFloat32MonoAsWav,
  getDefaultModelForProvider,
  getDefaultVoiceForProvider,
  getVoicesForProvider,
  isCloudTtsProvider,
  isPitchSupportedForTtsProvider,
  type CloudTtsProviderId,
  type KokoroInstallProgress,
  type NeuTtsInstallProgress,
  type NeuTtsVoiceProfile,
  type TtsPlaybackSnapshot,
  type TtsProviderId,
  type TtsSettings,
  type TtsStatus,
  type TtsVoiceInfo,
} from "@shared/tts";
import type { RendererSettings, SettingsPatch } from "@shared/types";
import { feedback } from "../lib/feedbackService";
import { ttsController } from "../lib/ttsController";
import {
  Check,
  CheckCircle2,
  Download,
  ICON_STROKE,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Trash2,
  Volume2,
} from "./icons";
import { SecureKeyField } from "./SecureKeyField";
import {
  Button,
  FOCUS_RING,
  Input,
  Notice,
  Select,
  SettingRow,
  Spinner,
  Switch,
} from "./ui";

function LabeledRange({
  label,
  valueText,
  hint,
  min,
  max,
  step,
  value,
  disabled = false,
  onChange,
}: {
  label: string;
  valueText: string;
  hint?: string;
  min: number;
  max: number;
  step: number;
  value: number;
  disabled?: boolean;
  onChange: (v: number) => void;
}): JSX.Element {
  return (
    <label className={`block space-y-1.5 ${disabled ? "opacity-55" : ""}`}>
      <div className="flex items-center justify-between gap-2 font-caption1">
        <span className="font-medium text-ink-primary">{label}</span>
        <span className="font-mono tabular-nums text-ink-secondary">{valueText}</span>
      </div>
      <input
        type="range"
        aria-label={label}
        disabled={disabled}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className={`h-1.5 w-full cursor-pointer appearance-none rounded-full bg-bg-elevated accent-accent disabled:cursor-not-allowed ${FOCUS_RING}`}
      />
      {hint && <span className="block font-caption2 text-ink-muted">{hint}</span>}
    </label>
  );
}

const CLOUD_KEY_METADATA: Record<
  CloudTtsProviderId,
  {
    label: string;
    description: string;
    keyUrl: string;
    keyUrlLabel: string;
    models: readonly string[];
  }
> = {
  openai: {
    label: "OpenAI",
    description: "Used for OpenAI Cloud Speech (gpt-4o-mini-tts / tts-1-hd) and AI models.",
    keyUrl: "https://platform.openai.com/api-keys",
    keyUrlLabel: "Get OpenAI key",
    models: OPENAI_TTS_MODELS,
  },
  gemini: {
    label: "Gemini",
    description: "Used for Google Gemini native audio synthesis (gemini-2.5-flash-preview-tts) and AI models.",
    keyUrl: "https://aistudio.google.com/apikey",
    keyUrlLabel: "Get Gemini key",
    models: GEMINI_TTS_MODELS,
  },
  groq: {
    label: "Groq",
    description: "Used for Groq Orpheus English speech (canopylabs/orpheus-v1-english), Whisper STT, and AI models.",
    keyUrl: "https://console.groq.com/keys",
    keyUrlLabel: "Get Groq key",
    models: GROQ_TTS_MODELS,
  },
};

function groupVoicesByLanguage(
  voices: readonly TtsVoiceInfo[],
): Array<{ groupLabel: string; voices: TtsVoiceInfo[] }> {
  const map = new Map<string, TtsVoiceInfo[]>();
  for (const v of voices) {
    const key = v.languageLabel || v.language || "Other voices";
    const list = map.get(key) ?? [];
    list.push(v);
    map.set(key, list);
  }
  return Array.from(map.entries()).map(([groupLabel, list]) => ({
    groupLabel,
    voices: list,
  }));
}

interface VoiceSettingsPanelProps {
  settings: RendererSettings;
  ttsStatus: TtsStatus | null;
  ttsPlayback: TtsPlaybackSnapshot;
  savingConsent: boolean;
  onEnableExternalAi: () => Promise<void>;
  onRefreshStatus: () => void;
  onSettingsUpdated: (next: RendererSettings) => void;
  savePatch: (
    patch: SettingsPatch,
    opts?: { toast?: string; dedupeKey?: string; tone?: "success" | "info" },
  ) => Promise<boolean>;
}

export function VoiceSettingsPanel({
  settings,
  ttsStatus,
  ttsPlayback,
  savingConsent,
  onEnableExternalAi,
  onRefreshStatus,
  onSettingsUpdated,
  savePatch,
}: VoiceSettingsPanelProps): JSX.Element {
  const ttsCfg: TtsSettings = useMemo(
    () => ({ ...DEFAULT_TTS_SETTINGS, ...(settings.tts ?? {}) }),
    [settings.tts],
  );
  const [voiceFilter, setVoiceFilter] = useState("");
  const [kokoroProgress, setKokoroProgress] = useState<KokoroInstallProgress | null>(null);
  const [kokoroBusy, setKokoroBusy] = useState(false);

  // NeuTTS Mini 1 state
  const [neuttsProgress, setNeuttsProgress] = useState<NeuTtsInstallProgress | null>(null);
  const [neuttsBusy, setNeuttsBusy] = useState(false);
  const [neuttsProfiles, setNeuttsProfiles] = useState<NeuTtsVoiceProfile[]>([]);
  const [cloneName, setCloneName] = useState("");
  const [cloneLanguage, setCloneLanguage] = useState("en");
  const [cloneTranscript, setCloneTranscript] = useState(
    "Hello, I am recording a short voice sample for Eave so it can read my interview notes clearly and naturally.",
  );
  const [cloneWavPath, setCloneWavPath] = useState<string | null>(null);
  const [cloneWavFileName, setCloneWavFileName] = useState<string | null>(null);
  const [cloneWavBytes, setCloneWavBytes] = useState<Uint8Array | null>(null);
  const [clonePreviewUrl, setClonePreviewUrl] = useState<string | null>(null);
  const [cloneBusy, setCloneBusy] = useState(false);
  const [cloneWarnings, setCloneWarnings] = useState<string[]>([]);
  const [cloneError, setCloneError] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [editingProfileId, setEditingProfileId] = useState<string | null>(null);
  const [editingProfileName, setEditingProfileName] = useState("");

  const recCtxRef = useRef<AudioContext | null>(null);
  const recStreamRef = useRef<MediaStream | null>(null);
  const recProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const recChunksRef = useRef<Float32Array[]>([]);
  const recTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    const off = window.eave?.tts?.onKokoroProgress?.((p) => {
      setKokoroProgress(p);
      if (p.state === "ready" || p.state === "cancelled" || p.state === "error") {
        setKokoroBusy(false);
        onRefreshStatus();
      }
    });
    const offNeu = window.eave?.tts?.onNeuTtsProgress?.((p) => {
      setNeuttsProgress(p);
      if (p.state === "ready" || p.state === "cancelled" || p.state === "error") {
        setNeuttsBusy(false);
        onRefreshStatus();
      }
    });
    return () => {
      off?.();
      offNeu?.();
    };
  }, [onRefreshStatus]);

  useEffect(() => {
    if (ttsStatus?.neuttsProfiles) {
      setNeuttsProfiles(ttsStatus.neuttsProfiles);
    }
  }, [ttsStatus?.neuttsProfiles]);

  useEffect(() => {
    return () => {
      if (clonePreviewUrl && typeof URL !== "undefined") {
        URL.revokeObjectURL(clonePreviewUrl);
      }
      if (recTimerRef.current) clearInterval(recTimerRef.current);
      recStreamRef.current?.getTracks().forEach((t) => t.stop());
      void recCtxRef.current?.close().catch(() => undefined);
    };
  }, [clonePreviewUrl]);

  const provider = ttsCfg.provider;
  const availableVoices = useMemo(() => {
    const fromStatus = ttsStatus?.provider === provider ? ttsStatus.availableVoices : undefined;
    return fromStatus && fromStatus.length > 0
      ? fromStatus
      : getVoicesForProvider(provider, ttsStatus?.systemVoices ?? [], neuttsProfiles);
  }, [ttsStatus, provider, neuttsProfiles]);

  const activeVoiceId = useMemo(() => {
    if (ttsCfg.voice) return ttsCfg.voice;
    if (ttsStatus?.provider === provider && ttsStatus.resolvedVoiceId) {
      return ttsStatus.resolvedVoiceId;
    }
    return getDefaultVoiceForProvider(provider);
  }, [ttsCfg.voice, ttsStatus, provider]);

  const filteredGroups = useMemo(() => {
    const q = voiceFilter.trim().toLowerCase();
    const filtered = !q
      ? availableVoices
      : availableVoices.filter(
          (v) =>
            v.name.toLowerCase().includes(q) ||
            v.label.toLowerCase().includes(q) ||
            v.languageLabel.toLowerCase().includes(q) ||
            (v.accent && v.accent.toLowerCase().includes(q)) ||
            (v.style && v.style.toLowerCase().includes(q)) ||
            v.id.toLowerCase().includes(q),
        );
    return groupVoicesByLanguage(filtered);
  }, [availableVoices, voiceFilter]);

  const pitchSupported = isPitchSupportedForTtsProvider(provider);
  const kokoroStatus = ttsStatus?.kokoroStatus;
  const kokoroReady = kokoroStatus?.state === "ready";
  const kokoroInstalling =
    kokoroBusy ||
    kokoroStatus?.state === "downloading" ||
    kokoroStatus?.state === "verifying";

  const neuttsStatus = ttsStatus?.neuttsStatus;
  const neuttsReady = neuttsStatus?.state === "ready";
  const neuttsInstalling =
    neuttsBusy ||
    neuttsStatus?.state === "downloading" ||
    neuttsStatus?.state === "verifying";

  const cloudMeta = isCloudTtsProvider(provider) ? CLOUD_KEY_METADATA[provider] : null;
  const cloudKeyConfigured =
    isCloudTtsProvider(provider) &&
    Boolean(
      ttsStatus?.cloudKeysConfigured?.[provider] ?? settings.apiKeyStatus[provider]?.configured,
    );

  const ttsTestId = "settings:tts-test";
  const testingVoice =
    ttsPlayback.activeId === ttsTestId &&
    (ttsPlayback.status === "playing" || ttsPlayback.status === "loading");
  const sampleText =
    "Hello! Eave is ready to read your conversation replies and interview feedback aloud naturally.";

  const handleProviderChange = async (nextProvider: TtsProviderId): Promise<void> => {
    ttsController.stop();
    setVoiceFilter("");
    await savePatch({
      tts: {
        provider: nextProvider,
        voice: getDefaultVoiceForProvider(nextProvider),
        model: getDefaultModelForProvider(nextProvider),
      },
    });
    onRefreshStatus();
  };

  const handleInstallKokoro = async (): Promise<void> => {
    if (!window.eave?.tts?.kokoroInstall) return;
    setKokoroBusy(true);
    setKokoroProgress({
      state: "downloading",
      progressPct: 3,
      downloadedBytes: 0,
      totalBytes: (kokoroStatus?.approxDownloadMb ?? 92) * 1024 * 1024,
      message: "Preparing Kokoro-82M neural voices (~92 MB)...",
    });
    try {
      const res = await window.eave.tts.kokoroInstall();
      if (res.ok) {
        feedback.success(
          `Kokoro neural voice pack installed (${res.smokeLatencyMs ? `${Math.round(res.smokeLatencyMs / 100) / 10}s check` : "verified"})`,
          "kokoro:installed",
        );
      } else if (!res.cancelled && res.error) {
        feedback.error(sanitizeErrorText(res.error), "kokoro:install-error");
      }
    } catch (err) {
      feedback.error(
        sanitizeErrorText(err) || "Could not install Kokoro voice pack.",
        "kokoro:install-error",
      );
    } finally {
      setKokoroBusy(false);
      onRefreshStatus();
    }
  };

  const handleVerifyKokoro = async (): Promise<void> => {
    if (!window.eave?.tts?.kokoroVerify) return;
    setKokoroBusy(true);
    try {
      const res = await window.eave.tts.kokoroVerify();
      if (res.ok) {
        feedback.success("Kokoro voice synthesis verified locally", "kokoro:verified");
      } else {
        feedback.error(sanitizeErrorText(res.error || "Verification failed."), "kokoro:verify-error");
      }
    } finally {
      setKokoroBusy(false);
      onRefreshStatus();
    }
  };

  const handleDeleteKokoro = async (): Promise<void> => {
    if (!window.eave?.tts?.kokoroDeleteModel) return;
    ttsController.stop();
    setKokoroProgress(null);
    await window.eave.tts.kokoroDeleteModel();
    onRefreshStatus();
    feedback.info("Kokoro voice pack removed", "kokoro:deleted");
  };

  const refreshNeuTtsProfiles = async (): Promise<void> => {
    try {
      const list = await window.eave?.tts?.neuttsListProfiles?.();
      if (Array.isArray(list)) setNeuttsProfiles(list);
    } catch {
      // Ignore refresh error.
    }
  };

  const handleInstallNeuTts = async (): Promise<void> => {
    if (!window.eave?.tts?.neuttsInstall) return;
    setNeuttsBusy(true);
    setNeuttsProgress({
      state: "downloading",
      progressPct: 3,
      downloadedBytes: 0,
      totalBytes: (neuttsStatus?.approxDownloadMb ?? NEUTTS_APPROX_DOWNLOAD_MB) * 1024 * 1024,
      message: "Preparing NeuTTS Mini 1 (~128 MB)...",
    });
    try {
      const res = await window.eave.tts.neuttsInstall();
      if (res.ok) {
        feedback.success(
          `NeuTTS Mini 1 installed offline (${res.smokeLatencyMs ? `${Math.round(res.smokeLatencyMs / 100) / 10}s check` : "verified"})`,
          "neutts:installed",
        );
      } else if (!res.cancelled && res.error) {
        feedback.error(sanitizeErrorText(res.error), "neutts:install-error");
      }
    } catch (err) {
      feedback.error(
        sanitizeErrorText(err) || "Could not install NeuTTS Mini 1.",
        "neutts:install-error",
      );
    } finally {
      setNeuttsBusy(false);
      onRefreshStatus();
      void refreshNeuTtsProfiles();
    }
  };

  const handleVerifyNeuTts = async (): Promise<void> => {
    if (!window.eave?.tts?.neuttsVerify) return;
    setNeuttsBusy(true);
    try {
      const res = await window.eave.tts.neuttsVerify();
      if (res.ok) {
        feedback.success(
          `NeuTTS Mini 1 verified offline (${res.smokeLatencyMs ? `${res.smokeLatencyMs} ms` : "ok"})`,
          "neutts:verified",
        );
      } else {
        feedback.error(sanitizeErrorText(res.error || "Verification failed."), "neutts:verify-error");
      }
    } finally {
      setNeuttsBusy(false);
      onRefreshStatus();
    }
  };

  const handleDeleteNeuTts = async (): Promise<void> => {
    if (!window.eave?.tts?.neuttsDeleteModel) return;
    ttsController.stop();
    setNeuttsProgress(null);
    await window.eave.tts.neuttsDeleteModel();
    onRefreshStatus();
    feedback.info("NeuTTS Mini 1 download removed", "neutts:deleted");
  };

  const stopSampleRecording = (): void => {
    if (recTimerRef.current) {
      clearInterval(recTimerRef.current);
      recTimerRef.current = null;
    }
    const ctx = recCtxRef.current;
    const sampleRate = ctx?.sampleRate || 16_000;
    try {
      recProcessorRef.current?.disconnect();
    } catch {
      // Ignore disconnect error.
    }
    recProcessorRef.current = null;
    recStreamRef.current?.getTracks().forEach((t) => t.stop());
    recStreamRef.current = null;
    void ctx?.close().catch(() => undefined);
    recCtxRef.current = null;
    setRecording(false);

    const chunks = recChunksRef.current;
    recChunksRef.current = [];
    if (chunks.length === 0) return;
    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const wavBytes = encodeFloat32MonoAsWav(merged, sampleRate);
    setCloneWavBytes(wavBytes);
    setCloneWavPath(null);
    setCloneWavFileName(`recorded-${Math.round(totalLen / sampleRate)}s.wav`);
    setCloneError(null);
    setCloneWarnings([]);
    if (clonePreviewUrl && typeof URL !== "undefined") {
      URL.revokeObjectURL(clonePreviewUrl);
    }
    if (typeof Blob !== "undefined" && typeof URL !== "undefined") {
      const copy = new Uint8Array(wavBytes.byteLength);
      copy.set(wavBytes);
      setClonePreviewUrl(URL.createObjectURL(new Blob([copy], { type: "audio/wav" })));
    }
  };

  const startSampleRecording = async (): Promise<void> => {
    if (recording) {
      stopSampleRecording();
      return;
    }
    setCloneError(null);
    setCloneWarnings([]);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      recChunksRef.current = [];
      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        recChunksRef.current.push(new Float32Array(input));
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      recCtxRef.current = ctx;
      recStreamRef.current = stream;
      recProcessorRef.current = processor;
      setRecording(true);
      setRecordSeconds(0);
      const startedAt = Date.now();
      recTimerRef.current = setInterval(() => {
        const elapsed = (Date.now() - startedAt) / 1000;
        setRecordSeconds(elapsed);
        if (elapsed >= 18) {
          stopSampleRecording();
        }
      }, 200);
    } catch (err) {
      setCloneError(sanitizeErrorText(err) || "Microphone access is required to record a sample.");
    }
  };

  const handlePickSampleWav = async (): Promise<void> => {
    if (!window.eave?.tts?.neuttsPickAudioSample) return;
    const res = await window.eave.tts.neuttsPickAudioSample();
    if (res.cancelled || !res.filePath) return;
    setCloneWavPath(res.filePath);
    setCloneWavFileName(res.fileName || "sample.wav");
    setCloneWavBytes(null);
    setCloneError(null);
    setCloneWarnings([]);
    if (clonePreviewUrl && typeof URL !== "undefined") {
      URL.revokeObjectURL(clonePreviewUrl);
      setClonePreviewUrl(null);
    }
  };

  const handleCloneVoice = async (): Promise<void> => {
    if (!window.eave?.tts?.neuttsCloneVoice) return;
    const name = cloneName.trim();
    const transcript = cloneTranscript.trim();
    if (!name) {
      setCloneError("Give your cloned voice a short name.");
      return;
    }
    if (!transcript) {
      setCloneError("Enter the exact words spoken in the sample.");
      return;
    }
    if (!cloneWavPath && !cloneWavBytes) {
      setCloneError("Record a 5–8 second sample or import a .wav file first.");
      return;
    }
    setCloneBusy(true);
    setCloneError(null);
    setCloneWarnings([]);
    try {
      const res = await window.eave.tts.neuttsCloneVoice({
        name,
        transcript,
        language: cloneLanguage,
        ...(cloneWavPath ? { wavPath: cloneWavPath } : {}),
        ...(cloneWavBytes ? { wavBytes: cloneWavBytes } : {}),
      });
      if (!res.ok || !res.profile) {
        setCloneError(res.error || "Could not create cloned voice.");
        return;
      }
      setCloneWarnings(res.warnings ?? []);
      setCloneName("");
      await refreshNeuTtsProfiles();
      onRefreshStatus();
      await savePatch({ tts: { voice: res.profile.id, neuttsLanguage: res.profile.language } });
      feedback.success(`Cloned voice "${res.profile.name}" ready offline`, "neutts:cloned");
    } catch (err) {
      setCloneError(sanitizeErrorText(err) || "Could not create cloned voice.");
    } finally {
      setCloneBusy(false);
    }
  };

  const handleRenameProfile = async (id: string): Promise<void> => {
    const clean = editingProfileName.trim();
    if (!clean || !window.eave?.tts?.neuttsRenameProfile) return;
    const res = await window.eave.tts.neuttsRenameProfile(id, clean);
    if (res.ok) {
      if (res.profiles) setNeuttsProfiles(res.profiles);
      else await refreshNeuTtsProfiles();
      setEditingProfileId(null);
      setEditingProfileName("");
      onRefreshStatus();
    } else if (res.error) {
      feedback.error(res.error, "neutts:rename-error");
    }
  };

  const handleDeleteProfile = async (profile: NeuTtsVoiceProfile): Promise<void> => {
    if (!window.eave?.tts?.neuttsDeleteProfile) return;
    if (activeVoiceId === profile.id) {
      ttsController.stop();
      await savePatch({ tts: { voice: getDefaultVoiceForProvider("neutts") } });
    }
    const res = await window.eave.tts.neuttsDeleteProfile(profile.id);
    if (res.ok) {
      if (res.profiles) setNeuttsProfiles(res.profiles);
      else await refreshNeuTtsProfiles();
      onRefreshStatus();
      feedback.info(`Deleted cloned voice "${profile.name}"`, "neutts:profile-deleted");
    }
  };

  const handleRestoreDefaults = async (): Promise<void> => {
    ttsController.stop();
    const ok = await savePatch(
      {
        tts: {
          enabled: true,
          voice: getDefaultVoiceForProvider(provider),
          model: getDefaultModelForProvider(provider),
          rate: DEFAULT_TTS_SETTINGS.rate,
          pitch: DEFAULT_TTS_SETTINGS.pitch,
          volume: DEFAULT_TTS_SETTINGS.volume,
          autoRead: DEFAULT_TTS_SETTINGS.autoRead,
          autoReadVoiceReplies: DEFAULT_TTS_SETTINGS.autoReadVoiceReplies,
          autoSubmitOnPause: DEFAULT_TTS_SETTINGS.autoSubmitOnPause,
          pauseSilenceMs: DEFAULT_TTS_SETTINGS.pauseSilenceMs,
          neuttsThreads: DEFAULT_TTS_SETTINGS.neuttsThreads,
          neuttsLanguage: DEFAULT_TTS_SETTINGS.neuttsLanguage,
        },
      },
      { toast: "Voice and read-aloud settings restored to defaults", dedupeKey: "tts:defaults" },
    );
    if (ok) onRefreshStatus();
  };

  return (
    <div className="space-y-6">
      <header className="space-y-1">
        <h2 className="font-heading text-ink-primary">Voice &amp; Read-Aloud</h2>
        <p className="font-body text-ink-secondary leading-relaxed">
          Choose a natural reading voice, preview voices individually, and configure automatic
          pause-based speaking in Conversation and Interview Prep.
        </p>
      </header>

      {/* 1. Voice Engine & Quality */}
      <section className="space-y-3 border-t border-line-subtle pt-4">
        <div className="flex items-center justify-between gap-2">
          <h3 className="font-subheading text-ink-primary">Reading voice engine</h3>
          <span className="font-caption2 text-ink-muted">
            {provider === "neutts"
              ? "Local Neural · Streaming & Cloning"
              : provider === "kokoro"
                ? "Local Neural · Offline"
                : isCloudTtsProvider(provider)
                  ? "Cloud Neural · HD"
                  : ttsStatus?.systemQualityHint === "robotic"
                    ? "OS Basic Synth"
                    : "OS Standard"}
          </span>
        </div>

        <div className="space-y-3">
          <label className="block space-y-1.5">
            <span className="block font-caption1 font-medium text-ink-secondary">
              Speech synthesis provider
            </span>
            <Select
              aria-label="Speech synthesis provider"
              value={provider}
              onChange={(e) => void handleProviderChange(e.target.value as TtsProviderId)}
              options={[
                ["neutts", "NeuTTS Mini 1 (Free · Offline · Streaming & Voice Cloning)"],
                ["kokoro", "Kokoro Local Neural (Free · Offline · 27 human-like US/UK voices)"],
                ["openai", "OpenAI Cloud Neural (Natural HD · requires OpenAI key)"],
                ["gemini", "Google Gemini Cloud Neural (Natural voices · requires Gemini key)"],
                ["groq", "Groq Orpheus English (Fast expressive voices · requires Groq key)"],
                ["system", "System Speech (Built-in OS engine · basic offline fallback)"],
              ]}
            />
          </label>

          {ttsStatus && (
            <Notice
              tone={
                provider === "system" && ttsStatus.systemQualityHint === "robotic"
                  ? "warning"
                  : ttsStatus.ready
                    ? "success"
                    : "warning"
              }
              compact
              title={
                provider === "neutts"
                  ? "NeuTTS Mini 1 Local Voice"
                  : provider === "kokoro"
                    ? "Kokoro-82M Local Neural Voice"
                    : provider === "system"
                      ? ttsStatus.systemBackendLabel
                      : cloudMeta
                        ? `${cloudMeta.label} Cloud Speech`
                        : "Speech engine"
              }
              message={ttsStatus.detail}
              action={
                provider === "system" && ttsStatus.systemQualityHint === "robotic" ? (
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => void handleProviderChange("neutts")}
                  >
                    <Sparkles size={12} strokeWidth={ICON_STROKE} />
                    <span>Try NeuTTS Mini 1 (Free)</span>
                  </Button>
                ) : undefined
              }
            />
          )}

          {settings.llm.provider === "nvidia" && (
            <Notice
              tone="info"
              compact
              title="Text-to-speech runs independently of NVIDIA NIM"
              message="NVIDIA Magpie TTS requires a GPU NIM / Riva server. Select NeuTTS Mini 1 or Kokoro (free offline on CPU), or OpenAI / Gemini / Groq Cloud Speech."
            />
          )}

          {/* NeuTTS Mini 1 setup, voice cloning & advanced CPU settings */}
          {provider === "neutts" && (
            <div className="space-y-3">
              <div
                data-testid="neutts-setup-card"
                className="rounded-xl border border-line-subtle bg-bg-surface p-3.5 space-y-2.5"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2 font-body-strong text-ink-primary">
                      {neuttsReady ? (
                        <CheckCircle2 size={15} className="text-state-success shrink-0" />
                      ) : (
                        <Sparkles size={15} className="text-accent-text shrink-0" />
                      )}
                      <span>NeuTTS Mini 1 Offline Voice Pack</span>
                    </div>
                    <p className="font-caption1 text-ink-secondary">
                      ~{neuttsStatus?.approxDownloadMb ?? NEUTTS_APPROX_DOWNLOAD_MB} MB core
                      download (~47 MB voice cloning encoder downloaded only when cloning) · ~
                      {neuttsStatus?.approxRamGb ?? NEUTTS_APPROX_RAM_GB} GB RAM · streams on CPU
                      with 20 built-in voices. Telemetry is turned off.
                    </p>
                    <p className="font-caption2 text-ink-muted">
                      Voice encoder:{" "}
                      {neuttsStatus?.voiceEncoderInstalled ? "Installed offline" : "Downloads on demand when cloning"}
                    </p>
                  </div>
                  <span className="font-caption2 text-ink-muted shrink-0">
                    {neuttsReady
                      ? `${Math.max(1, Math.round((neuttsStatus?.downloadedBytes ?? 0) / (1024 * 1024)))} MB offline`
                      : neuttsStatus?.state ?? "not-installed"}
                  </span>
                </div>

                {!neuttsReady && (
                  <p className="font-caption2 text-ink-muted">
                    First-time download requires accepting the NeuTTS license on{" "}
                    <span className="text-ink-secondary">huggingface.co/neuphonic/neutts-mini-1</span>{" "}
                    using your signed-in Hugging Face account. No token is saved inside Eave.
                  </p>
                )}

                {neuttsInstalling && (
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between font-caption2 text-ink-secondary">
                      <span className="truncate">{neuttsProgress?.message || "Downloading…"}</span>
                      <span className="tabular-nums shrink-0">{neuttsProgress?.progressPct ?? 0}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-subtle">
                      <div
                        className="h-full bg-accent transition-all duration-200"
                        style={{
                          width: `${Math.max(4, Math.min(100, neuttsProgress?.progressPct ?? 4))}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-2">
                  {!neuttsReady && !neuttsInstalling && (
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={neuttsStatus?.runtimeAvailable === false}
                      onClick={() => void handleInstallNeuTts()}
                    >
                      <Download size={13} strokeWidth={ICON_STROKE} />
                      <span>
                        {neuttsStatus?.state === "corrupted"
                          ? "Reinstall NeuTTS (~128 MB)"
                          : "Install NeuTTS (~128 MB)"}
                      </span>
                    </Button>
                  )}
                  {neuttsInstalling && (
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => window.eave?.tts?.neuttsCancelInstall?.()}
                    >
                      <span>Cancel download</span>
                    </Button>
                  )}
                  {neuttsReady && !neuttsInstalling && (
                    <>
                      <Button variant="secondary" size="xs" onClick={() => void handleVerifyNeuTts()}>
                        <Check size={12} strokeWidth={ICON_STROKE} />
                        <span>Verify offline</span>
                      </Button>
                      <Button variant="ghost" size="xs" onClick={() => void handleDeleteNeuTts()}>
                        <Trash2 size={12} strokeWidth={ICON_STROKE} />
                        <span>Remove download</span>
                      </Button>
                    </>
                  )}
                </div>

                <details className="pt-1 border-t border-line-subtle">
                  <summary className="cursor-pointer font-caption2 font-medium text-ink-secondary hover:text-ink-primary select-none">
                    Advanced
                  </summary>
                  <div className="mt-2.5 space-y-2.5">
                    <LabeledRange
                      label="CPU threads"
                      valueText={`${ttsCfg.neuttsThreads ?? 2} threads`}
                      value={ttsCfg.neuttsThreads ?? 2}
                      min={1}
                      max={4}
                      step={1}
                      hint="2 threads leaves headroom for Live Interview audio. 4 threads may be slower on dual-core CPUs."
                      onChange={(v) => void savePatch({ tts: { neuttsThreads: Math.round(v) } })}
                    />
                  </div>
                </details>
              </div>

              {/* Voice Cloning & Saved Profiles Card */}
              <div
                data-testid="neutts-cloning-card"
                className="rounded-xl border border-line-subtle bg-bg-surface p-3.5 space-y-3"
              >
                <div className="space-y-0.5">
                  <h4 className="font-body-strong text-ink-primary">
                    Voice Cloning &amp; Saved Profiles
                  </h4>
                  <p className="font-caption2 text-ink-muted">
                    Clone a voice locally with a clean 5–8 second sample. Only clone voices you have
                    permission to use. Supported languages: 9 (Swahili is not currently supported).
                  </p>
                </div>

                <div className="grid gap-2.5 sm:grid-cols-2">
                  <label className="block space-y-1">
                    <span className="font-caption2 font-medium text-ink-secondary">Voice name</span>
                    <Input
                      aria-label="Cloned voice name"
                      value={cloneName}
                      onChange={(e) => setCloneName(e.target.value)}
                      placeholder="e.g., My voice"
                      maxLength={80}
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="font-caption2 font-medium text-ink-secondary">Language</span>
                    <Select
                      aria-label="Cloned voice language"
                      value={cloneLanguage}
                      onChange={(e) => setCloneLanguage(e.target.value)}
                      options={NEUTTS_SUPPORTED_LANGUAGES.map((l): [string, string] => [
                        l.code,
                        l.note ? `${l.label} (${l.note})` : l.label,
                      ])}
                    />
                  </label>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    type="button"
                    size="xs"
                    variant={recording ? "primary" : "secondary"}
                    onClick={() => void startSampleRecording()}
                  >
                    {recording ? <Square size={11} className="fill-current" /> : <Play size={11} />}
                    <span>
                      {recording ? `Stop (${recordSeconds.toFixed(1)}s)` : "Record sample (5–8s)"}
                    </span>
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    disabled={recording}
                    onClick={() => void handlePickSampleWav()}
                  >
                    <span>Import .wav</span>
                  </Button>
                  {cloneWavFileName && (
                    <span className="font-caption2 text-ink-secondary truncate max-w-[14rem]">
                      {cloneWavFileName}
                    </span>
                  )}
                </div>

                {clonePreviewUrl && (
                  <audio controls src={clonePreviewUrl} className="w-full h-8" />
                )}

                <label className="block space-y-1">
                  <span className="font-caption2 font-medium text-ink-secondary">
                    Exact transcript spoken in the sample
                  </span>
                  <textarea
                    aria-label="Exact transcript"
                    value={cloneTranscript}
                    onChange={(e) => setCloneTranscript(e.target.value)}
                    rows={2}
                    maxLength={1000}
                    className={`w-full rounded-lg border border-line-subtle bg-bg-app px-3 py-2 font-caption1 text-ink-primary placeholder:text-ink-muted ${FOCUS_RING}`}
                  />
                </label>

                {cloneError && <Notice tone="error" compact message={cloneError} />}
                {cloneWarnings.length > 0 && (
                  <Notice
                    tone="warning"
                    compact
                    title="Sample quality notes"
                    message={cloneWarnings.join(" ")}
                  />
                )}

                <div className="flex items-center justify-end">
                  <Button
                    type="button"
                    size="sm"
                    variant="primary"
                    loading={cloneBusy}
                    disabled={!neuttsReady || recording}
                    onClick={() => void handleCloneVoice()}
                  >
                    <span>Create cloned voice</span>
                  </Button>
                </div>

                {neuttsProfiles.length > 0 && (
                  <div className="border-t border-line-subtle pt-2.5 space-y-1.5">
                    <div className="font-caption2 font-semibold uppercase tracking-wide text-ink-muted">
                      Saved cloned voices
                    </div>
                    <div className="divide-y divide-line-subtle rounded-lg border border-line-subtle bg-bg-app">
                      {neuttsProfiles.map((p) => {
                        const isSelected = activeVoiceId === p.id;
                        const isEditing = editingProfileId === p.id;
                        return (
                          <div
                            key={p.id}
                            className="flex flex-wrap items-center justify-between gap-2 px-3 py-2"
                          >
                            <div className="min-w-0 flex-1">
                              {isEditing ? (
                                <div className="flex items-center gap-1.5">
                                  <Input
                                    aria-label="Rename cloned voice"
                                    value={editingProfileName}
                                    onChange={(e) => setEditingProfileName(e.target.value)}
                                    maxLength={80}
                                    className="!py-1 !text-xs"
                                  />
                                  <Button
                                    size="xs"
                                    variant="primary"
                                    onClick={() => void handleRenameProfile(p.id)}
                                  >
                                    Save
                                  </Button>
                                  <Button
                                    size="xs"
                                    variant="ghost"
                                    onClick={() => setEditingProfileId(null)}
                                  >
                                    Cancel
                                  </Button>
                                </div>
                              ) : (
                                <>
                                  <div className="truncate font-caption1 font-medium text-ink-primary">
                                    {p.name}
                                  </div>
                                  <div className="font-caption2 text-ink-muted">
                                    {p.language.toUpperCase()} · {p.durationSec.toFixed(1)}s sample
                                  </div>
                                </>
                              )}
                            </div>
                            {!isEditing && (
                              <div className="flex items-center gap-1 shrink-0">
                                <Button
                                  size="xs"
                                  variant={isSelected ? "primary" : "secondary"}
                                  onClick={() =>
                                    void savePatch({
                                      tts: { voice: p.id, neuttsLanguage: p.language },
                                    })
                                  }
                                >
                                  <span>{isSelected ? "Active" : "Use"}</span>
                                </Button>
                                <Button
                                  size="xs"
                                  variant="ghost"
                                  disabled={!neuttsReady}
                                  onClick={() =>
                                    void ttsController.previewVoice("neutts", p.id, settings)
                                  }
                                >
                                  <Play size={11} className="fill-current" />
                                </Button>
                                <Button
                                  size="xs"
                                  variant="ghost"
                                  onClick={() => {
                                    setEditingProfileId(p.id);
                                    setEditingProfileName(p.name);
                                  }}
                                >
                                  <span>Rename</span>
                                </Button>
                                <Button
                                  size="xs"
                                  variant="ghost"
                                  onClick={() => void handleDeleteProfile(p)}
                                >
                                  <Trash2 size={12} strokeWidth={ICON_STROKE} />
                                </Button>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Kokoro local neural installation & management card */}
          {provider === "kokoro" && (
            <div
              data-testid="kokoro-setup-card"
              className="rounded-xl border border-line-subtle bg-bg-surface p-3.5 space-y-2.5"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2 font-body-strong text-ink-primary">
                    {kokoroReady ? (
                      <CheckCircle2 size={15} className="text-state-success shrink-0" />
                    ) : (
                      <Sparkles size={15} className="text-accent-text shrink-0" />
                    )}
                    <span>Kokoro-82M Quantized ONNX Voice Pack</span>
                  </div>
                  <p className="font-caption1 text-ink-secondary">
                    ~{kokoroStatus?.approxDownloadMb ?? 92} MB one-time download · ~
                    {kokoroStatus?.approxRamGb ?? 0.4} GB RAM · runs 100% locally with 27 US &amp;
                    UK English neural voices.
                  </p>
                </div>
                <span className="font-caption2 text-ink-muted shrink-0">
                  {kokoroReady
                    ? `${Math.max(1, Math.round((kokoroStatus?.downloadedBytes ?? 0) / (1024 * 1024)))} MB cached`
                    : kokoroStatus?.state ?? "not-installed"}
                </span>
              </div>

              {kokoroInstalling && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between font-caption2 text-ink-secondary">
                    <span className="truncate">{kokoroProgress?.message || "Downloading…"}</span>
                    <span className="tabular-nums shrink-0">{kokoroProgress?.progressPct ?? 0}%</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-subtle">
                    <div
                      className="h-full bg-accent transition-all duration-200"
                      style={{ width: `${Math.max(4, Math.min(100, kokoroProgress?.progressPct ?? 4))}%` }}
                    />
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                {!kokoroReady && !kokoroInstalling && (
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={kokoroStatus?.runtimeAvailable === false}
                    onClick={() => void handleInstallKokoro()}
                  >
                    <Download size={13} strokeWidth={ICON_STROKE} />
                    <span>
                      {kokoroStatus?.state === "corrupted"
                        ? "Reinstall neural voices (~92 MB)"
                        : "Install neural voices (~92 MB)"}
                    </span>
                  </Button>
                )}
                {kokoroInstalling && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => window.eave?.tts?.kokoroCancelInstall?.()}
                  >
                    <span>Cancel download</span>
                  </Button>
                )}
                {kokoroReady && !kokoroInstalling && (
                  <>
                    <Button variant="secondary" size="xs" onClick={() => void handleVerifyKokoro()}>
                      <Check size={12} strokeWidth={ICON_STROKE} />
                      <span>Verify voice pack</span>
                    </Button>
                    <Button variant="ghost" size="xs" onClick={() => void handleDeleteKokoro()}>
                      <Trash2 size={12} strokeWidth={ICON_STROKE} />
                      <span>Remove download</span>
                    </Button>
                  </>
                )}
              </div>
            </div>
          )}

          {/* Cloud model & inline key / consent controls */}
          {cloudMeta && isCloudTtsProvider(provider) && (
            <div className="space-y-3">
              <label className="block space-y-1.5">
                <span className="block font-caption1 font-medium text-ink-secondary">
                  Cloud TTS model
                </span>
                <Select
                  aria-label="Cloud TTS model"
                  value={
                    cloudMeta.models.includes(ttsCfg.model)
                      ? ttsCfg.model
                      : cloudMeta.models[0]
                  }
                  onChange={(e) => void savePatch({ tts: { model: e.target.value } })}
                  options={cloudMeta.models.map((m): [string, string] => [m, m])}
                />
              </label>

              <SecureKeyField
                provider={provider}
                label={cloudMeta.label}
                description={cloudMeta.description}
                keyUrl={cloudMeta.keyUrl}
                keyUrlLabel={cloudMeta.keyUrlLabel}
                status={
                  settings.apiKeyStatus[provider] ?? {
                    configured: false,
                    hint: "",
                  }
                }
                keyStorageEncrypted={settings.keyStorageEncrypted}
                onSaved={(next) => {
                  onSettingsUpdated(next);
                  onRefreshStatus();
                }}
              />

              {ttsStatus && !ttsStatus.externalConsentAllowed && (
                <Notice
                  tone="warning"
                  compact
                  title="External AI processing is off"
                  message={`Allow External AI processing so Eave can send read-aloud text to ${cloudMeta.label} over HTTPS, or switch to Kokoro Local Neural (100% offline).`}
                  action={
                    <Button
                      variant="secondary"
                      size="xs"
                      loading={savingConsent}
                      onClick={() => void onEnableExternalAi()}
                    >
                      Enable External AI
                    </Button>
                  }
                />
              )}
            </div>
          )}
        </div>
      </section>

      {/* 2. Real Voice Selection & Previews */}
      <section
        data-testid="voice-catalog-section"
        className="space-y-3 border-t border-line-subtle pt-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-subheading text-ink-primary">Choose reading voice</h3>
            <p className="font-caption1 text-ink-muted">
              {availableVoices.length > 0
                ? `${availableVoices.length} available voice${availableVoices.length === 1 ? "" : "s"} for ${provider === "neutts" ? "NeuTTS Mini 1" : provider === "kokoro" ? "Kokoro" : provider === "system" ? "your OS" : cloudMeta?.label ?? provider}. Preview any voice before selecting.`
                : "No voices were reported for this engine."}
            </p>
          </div>
          {provider === "neutts" && !neuttsReady && (
            <span className="font-caption2 text-state-warning">
              Install NeuTTS (~128 MB) above to audition voices
            </span>
          )}
          {provider === "kokoro" && !kokoroReady && (
            <span className="font-caption2 text-state-warning">
              Install Kokoro (~92 MB) above to audition voices
            </span>
          )}
        </div>

        {ttsStatus?.voiceFallbackNotice && (
          <Notice
            tone="warning"
            compact
            title="Fallback voice active"
            message={ttsStatus.voiceFallbackNotice}
          />
        )}

        {availableVoices.length > 6 && (
          <div className="relative">
            <Search
              size={14}
              strokeWidth={ICON_STROKE}
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-ink-muted z-10"
            />
            <Input
              aria-label="Filter voices"
              value={voiceFilter}
              onChange={(e) => setVoiceFilter(e.target.value)}
              placeholder="Filter voices by name, language, or accent…"
              className="!pl-9"
            />
          </div>
        )}

        {filteredGroups.length === 0 ? (
          <Notice
            tone="info"
            compact
            message={
              voiceFilter.trim()
                ? `No voices match "${voiceFilter.trim()}".`
                : "No selectable voices are available on this provider."
            }
          />
        ) : (
          <div className="max-h-72 overflow-y-auto rounded-xl border border-line-subtle bg-bg-surface divide-y divide-line-subtle">
            {filteredGroups.map((group) => (
              <div key={group.groupLabel} className="py-1.5">
                <div className="sticky top-0 z-10 bg-bg-subtle/95 backdrop-blur-sm px-3.5 py-1 font-caption2 font-semibold uppercase tracking-wide text-ink-muted border-b border-line-subtle">
                  {group.groupLabel}
                </div>
                <div className="divide-y divide-line-subtle">
                  {group.voices.map((v) => {
                    const isSelected = activeVoiceId === v.id;
                    const previewId = `preview:${provider}:${v.id}`;
                    const isThisPreviewing =
                      ttsPlayback.activeId === previewId &&
                      (ttsPlayback.status === "playing" || ttsPlayback.status === "loading");
                    const isThisLoading =
                      ttsPlayback.activeId === previewId && ttsPlayback.status === "loading";
                    const canPreview =
                      ttsCfg.enabled &&
                      (provider === "neutts"
                        ? neuttsReady
                        : provider === "kokoro"
                          ? kokoroReady
                          : isCloudTtsProvider(provider)
                            ? cloudKeyConfigured
                            : Boolean(ttsStatus?.systemBackendAvailable));

                    return (
                      <div
                        key={v.id}
                        data-testid={`voice-option-${v.id}`}
                        className={`flex items-center justify-between gap-3 px-3.5 py-2 transition-colors ${
                          isSelected ? "bg-accent-tint/55" : "hover:bg-bg-hover"
                        }`}
                      >
                        <button
                          type="button"
                          aria-pressed={isSelected}
                          onClick={() => void savePatch({ tts: { voice: v.id } })}
                          className={`flex min-w-0 flex-1 items-center gap-2.5 text-left ${FOCUS_RING}`}
                        >
                          <span
                            aria-hidden="true"
                            className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${
                              isSelected
                                ? "border-accent bg-accent text-accent-fg"
                                : "border-line-strong bg-bg-app"
                            }`}
                          >
                            {isSelected && <Check size={11} strokeWidth={2.4} />}
                          </span>
                          <span className="min-w-0 flex-1">
                            <span className="block truncate font-body font-medium text-ink-primary">
                              {v.name}
                            </span>
                            <span className="block truncate font-caption2 text-ink-muted">
                              {[v.accent || v.languageLabel, v.gender, v.style]
                                .filter(Boolean)
                                .join(" · ")}
                            </span>
                          </span>
                        </button>

                        <Button
                          type="button"
                          size="xs"
                          variant={isThisPreviewing ? "primary" : "ghost"}
                          data-testid={`voice-preview-${v.id}`}
                          aria-label={isThisPreviewing ? `Stop preview ${v.name}` : `Preview ${v.name}`}
                          disabled={!canPreview}
                          onClick={() =>
                            void ttsController.previewVoice(provider, v.id, settings)
                          }
                        >
                          {isThisLoading ? (
                            <Spinner size={12} />
                          ) : isThisPreviewing ? (
                            <Square size={11} strokeWidth={2} className="fill-current" />
                          ) : (
                            <Play size={11} strokeWidth={2} className="fill-current" />
                          )}
                          <span>{isThisPreviewing ? "Stop" : "Preview"}</span>
                        </Button>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 3. Speech Tuning (Speed, Pitch, Volume) + Test Output + Reset */}
      <section className="space-y-4 border-t border-line-subtle pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-subheading text-ink-primary">Voice delivery &amp; test</h3>
          <Button
            variant="ghost"
            size="xs"
            data-testid="restore-voice-defaults"
            onClick={() => void handleRestoreDefaults()}
          >
            <RotateCcw size={12} strokeWidth={ICON_STROKE} />
            <span>Restore defaults</span>
          </Button>
        </div>

        <div className="space-y-4 rounded-xl border border-line-subtle bg-bg-surface p-3.5">
          <LabeledRange
            label="Speaking speed"
            valueText={`${(ttsCfg.rate || 1.0).toFixed(2)}×`}
            value={ttsCfg.rate || 1.0}
            min={0.75}
            max={1.5}
            step={0.05}
            onChange={(v) => void savePatch({ tts: { rate: v } })}
          />

          <LabeledRange
            label="Voice pitch"
            valueText={`${Math.round((ttsCfg.pitch ?? 1.0) * 100)}%`}
            value={ttsCfg.pitch ?? 1.0}
            min={0.75}
            max={1.25}
            step={0.05}
            disabled={!pitchSupported}
            hint={
              pitchSupported
                ? "Adjusts pitch on your local OS speech engine."
                : "Neural voices keep natural vocal pitch automatically."
            }
            onChange={(v) => void savePatch({ tts: { pitch: v } })}
          />

          <LabeledRange
            label="Playback volume"
            valueText={`${Math.round((ttsCfg.volume ?? 1.0) * 100)}%`}
            value={ttsCfg.volume ?? 1.0}
            min={0.1}
            max={1.0}
            step={0.05}
            onChange={(v) => void savePatch({ tts: { volume: v } })}
          />

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line-subtle pt-3">
            <span className="font-caption1 text-ink-secondary">
              Play a sample sentence using your selected voice and speed.
            </span>
            <Button
              variant={testingVoice ? "secondary" : "primary"}
              size="sm"
              disabled={!ttsCfg.enabled}
              onClick={() => {
                if (testingVoice) {
                  ttsController.stop();
                } else {
                  void ttsController.play(ttsTestId, sampleText, settings, { isPreview: true });
                }
              }}
            >
              <Volume2 size={13} strokeWidth={ICON_STROKE} />
              <span>{testingVoice ? "Stop voice test" : "Test voice"}</span>
            </Button>
          </div>

          {(ttsPlayback.activeId === ttsTestId || ttsPlayback.isPreview) && ttsPlayback.error && (
            <Notice tone="error" compact message={ttsPlayback.error} />
          )}
        </div>
      </section>

      {/* 4. Conversational Flow: Auto-Pause Dictation & Auto Read-Aloud */}
      <section className="space-y-3 border-t border-line-subtle pt-4">
        <h3 className="font-subheading text-ink-primary">Hands-free conversation &amp; read-aloud</h3>

        <div className="space-y-2">
          <SettingRow
            label="Enable read-aloud speaker controls"
            description="Show Play, Pause, Stop, and Replay buttons beside AI answers and interview feedback."
          >
            <Switch
              label="Enable read-aloud speaker controls"
              hideLabel
              checked={ttsCfg.enabled}
              onChange={(v) => {
                if (!v) ttsController.stop();
                void savePatch({ tts: { enabled: v } });
              }}
            />
          </SettingRow>

          <SettingRow
            label="Automatically send after a speaking pause"
            description="Speak naturally in Conversation and Interview Prep; Eave sends after you finish speaking and pauses longer."
          >
            <Switch
              label="Automatically send after a speaking pause"
              hideLabel
              checked={ttsCfg.autoSubmitOnPause !== false}
              onChange={(v) => void savePatch({ tts: { autoSubmitOnPause: v } })}
            />
          </SettingRow>

          {ttsCfg.autoSubmitOnPause !== false && (
            <div className="rounded-lg border border-line-subtle bg-bg-surface px-4 py-3">
              <LabeledRange
                label="Pause before sending"
                valueText={`${((ttsCfg.pauseSilenceMs || 1800) / 1000).toFixed(1)}s`}
                value={ttsCfg.pauseSilenceMs || 1800}
                min={1000}
                max={3500}
                step={100}
                hint="Gives you room for brief thinking pauses mid-sentence before sending automatically (default 1.8s)."
                onChange={(v) => void savePatch({ tts: { pauseSilenceMs: v } })}
              />
            </div>
          )}

          {ttsCfg.enabled && (
            <>
              <SettingRow
                label="Automatically read replies to voice messages"
                description="When you speak a question or interview answer, Eave automatically reads the completed response aloud."
              >
                <Switch
                  label="Automatically read replies to voice messages"
                  hideLabel
                  checked={ttsCfg.autoReadVoiceReplies !== false}
                  onChange={(v) => void savePatch({ tts: { autoReadVoiceReplies: v } })}
                />
              </SettingRow>

              <SettingRow
                label="Also auto-read typed text replies"
                description="Off by default. Enable if you want Eave to speak typed Conversation answers automatically too."
              >
                <Switch
                  label="Also auto-read typed text replies"
                  hideLabel
                  checked={ttsCfg.autoRead}
                  onChange={(v) => void savePatch({ tts: { autoRead: v } })}
                />
              </SettingRow>

              <SettingRow
                label="Stream Live Interview answers aloud"
                description="Off by default. When enabled, reads Live Interview answers sentence-by-sentence as they generate, pausing immediately when you or the interviewer speak."
              >
                <Switch
                  label="Stream Live Interview answers aloud"
                  hideLabel
                  checked={ttsCfg.autoReadLiveInterview === true}
                  onChange={(v) => void savePatch({ tts: { autoReadLiveInterview: v } })}
                />
              </SettingRow>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
