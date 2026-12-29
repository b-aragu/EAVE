import { useCallback, useEffect, useRef, useState } from "react";
import type {
  EyeContactDeviceList,
  EyeContactMode,
  EyeContactPreset,
  EyeContactPreviewFrame,
  EyeContactState,
  EyeContactStateSnapshot,
  EyeContactTrainingProgress,
} from "@shared/eyeContact";
import { Button, Card, Notice, RangeSlider, Select, Switch } from "./ui";
import { Check, Copy, Eye, ICON_STROKE, Play, RefreshCw, RotateCcw, Sparkles, Square } from "./icons";

const STATE_META: Record<
  EyeContactState,
  { label: string; className: string; dot: string; description: string }
> = {
  active: {
    label: "Active · Camera On",
    className: "border-state-success-border bg-state-success-soft text-state-success",
    dot: "bg-state-success",
    description: "Physical webcam is active and streaming corrected video.",
  },
  standby: {
    label: "Standby · Ready",
    className: "border-accent-border bg-accent-tint text-accent-text",
    dot: "bg-accent-text",
    description: "Standby ready. Webcam LED is off until a call opens the virtual camera or Live Interview starts.",
  },
  initializing: {
    label: "Initializing…",
    className: "border-accent-border bg-accent-tint text-accent-text",
    dot: "bg-accent-text",
    description: "Preparing Eye Contact engine and loading face tracking.",
  },
  model_loading: {
    label: "Loading neural model…",
    className: "border-accent-border bg-accent-tint text-accent-text",
    dot: "bg-accent-text",
    description: "Loading optional DeepWarp model in the background. Controls stay responsive.",
  },
  camera_unavailable: {
    label: "Camera unavailable",
    className: "border-state-warning-border bg-state-warning-soft text-state-warning",
    dot: "bg-state-warning",
    description: "Your physical webcam could not be opened or is held by another app.",
  },
  virtcam_unavailable: {
    label: "Virtual camera unavailable",
    className: "border-state-warning-border bg-state-warning-soft text-state-warning",
    dot: "bg-state-warning",
    description: "No virtual camera output device was detected on this system.",
  },
  recovering: {
    label: "Recovering…",
    className: "border-state-warning-border bg-state-warning-soft text-state-warning",
    dot: "bg-state-warning",
    description: "Restarting Eye Contact automatically after an interruption.",
  },
  disconnected: {
    label: "Disconnected",
    className: "border-line bg-bg-elevated text-ink-secondary",
    dot: "bg-ink-muted",
    description: "Stopped. Eave is not accessing your webcam.",
  },
};

const RENAME_LOOPBACK_CMD =
  'echo \'options v4l2loopback devices=1 video_nr=10 card_label="Eave Camera" exclusive_caps=1\' | sudo tee /etc/modprobe.d/v4l2loopback.conf && sudo modprobe -r v4l2loopback && sudo modprobe v4l2loopback';

const SETUP_LOOPBACK_CMD =
  'sudo apt install -y v4l2loopback-dkms v4l2loopback-utils && echo \'options v4l2loopback devices=1 video_nr=10 card_label="Eave Camera" exclusive_caps=1\' | sudo tee /etc/modprobe.d/v4l2loopback.conf && echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf && sudo modprobe v4l2loopback';

const QUALITY_HINT_LABELS: Record<string, string> = {
  no_face: "Move your face into frame",
  too_dark: "Too dark — face a light source",
  too_bright: "Too bright — reduce backlighting",
  glare: "Glare detected — tilt slightly",
  blurry: "Hold steady — image blurry",
  blink: "Keep eyes open briefly",
  eye_too_small: "Move a little closer to your camera",
  out_of_frame: "Keep both eyes inside the frame",
};

const COVERAGE_ITEMS: ReadonlyArray<[keyof NonNullable<EyeContactTrainingProgress["coverage"]>, string]> = [
  ["center", "C"],
  ["left", "L"],
  ["right", "R"],
  ["up", "U"],
  ["down", "D"],
];

function formatQualityGrade(grade?: string): string {
  if (grade === "excellent") return "Excellent";
  if (grade === "good") return "Good";
  if (grade === "fair") return "Fair";
  return "";
}

export function EyeContactSettingsPanel(): JSX.Element {
  const [snapshot, setSnapshot] = useState<EyeContactStateSnapshot | null>(null);
  const [devices, setDevices] = useState<EyeContactDeviceList>({ cameras: [], virtcams: [] });
  const [busy, setBusy] = useState(false);
  const [showSetupDetails, setShowSetupDetails] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  // Smooth local drag values so dragging RangeSliders never floods IPC.
  const [strengthDraft, setStrengthDraft] = useState<number | null>(null);
  const [offsetDraft, setOffsetDraft] = useState<number | null>(null);

  // Live preview & personal training state (control window only)
  const [previewOn, setPreviewOn] = useState(false);
  const [previewCompare, setPreviewCompare] = useState(false);
  const [previewMirror, setPreviewMirror] = useState(true);
  const [previewFrame, setPreviewFrame] = useState<EyeContactPreviewFrame | null>(null);
  const [training, setTraining] = useState<EyeContactTrainingProgress | null>(null);
  const previewActiveRef = useRef(false);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await window.eave.eyeContact.getStatus();
      setSnapshot(next);
      if (next.training) setTraining(next.training);
    } catch {
      // Ignore if unavailable during tests.
    }
  }, []);

  const refreshDevices = useCallback(async () => {
    setBusy(true);
    try {
      const res = await window.eave.eyeContact.listDevices();
      setSnapshot(res.snapshot);
      if (res.devices) setDevices(res.devices);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const offStatus = window.eave.eyeContact.onStatusChanged((next) => {
      setSnapshot(next);
    });
    const offPreview = window.eave.eyeContact.onPreviewFrame?.((frame) => {
      setPreviewFrame(frame);
    });
    const offTraining = window.eave.eyeContact.onTrainingProgress?.((prog) => {
      setTraining(prog);
      if (prog.phase === "completed") {
        setPreviewCompare(true);
      }
    });
    return () => {
      offStatus();
      offPreview?.();
      offTraining?.();
      if (previewActiveRef.current) {
        previewActiveRef.current = false;
        void window.eave.eyeContact.setPreview(false, { stopCapture: true }).catch(() => undefined);
      }
    };
  }, [refreshStatus]);

  const togglePreview = async (nextOn: boolean): Promise<void> => {
    setBusy(true);
    try {
      previewActiveRef.current = nextOn;
      setPreviewOn(nextOn);
      if (!nextOn) setPreviewFrame(null);
      const res = await window.eave.eyeContact.setPreview(nextOn, {
        compare: previewCompare,
        mirror: previewMirror,
        fps: 12,
        stopCapture: !nextOn,
      });
      setSnapshot(res.snapshot);
      if (!res.ok && nextOn) {
        previewActiveRef.current = false;
        setPreviewOn(false);
      }
    } finally {
      setBusy(false);
    }
  };

  const updatePreviewOption = async (opts: { compare?: boolean; mirror?: boolean }): Promise<void> => {
    const nextCompare = opts.compare ?? previewCompare;
    const nextMirror = opts.mirror ?? previewMirror;
    setPreviewCompare(nextCompare);
    setPreviewMirror(nextMirror);
    if (previewOn) {
      await window.eave.eyeContact
        .setPreview(true, { compare: nextCompare, mirror: nextMirror, fps: 12 })
        .catch(() => undefined);
    }
  };

  const status = snapshot?.status ?? null;
  const isTrainingRunning = training?.phase === "collecting" || training?.phase === "training";
  const modelInfo = status?.neural_model_info;
  const runtimeInfo = snapshot?.runtimeInfo;
  const state: EyeContactState = snapshot?.state ?? "disconnected";
  const stateMeta = STATE_META[state];
  const capturing = state === "active" || Boolean(status?.capturing);
  const virtcamLabel = runtimeInfo?.virtcamLabel || status?.virtcam_label || "Eave Camera";
  const totalStage = status?.metrics?.stages?.total_process;

  const badgeLabel =
    state === "active"
      ? status?.wake_reason === "virtcam_consumer"
        ? `Active · ${status.consumer_app || "call"}`
        : status?.wake_reason === "eave_session"
          ? "Active · Live Interview"
          : "Active · Camera On"
      : state === "recovering" && snapshot?.recoveryAttempt
        ? `Recovering (${snapshot.recoveryAttempt}/${snapshot.maxRecoveryAttempts ?? 3})…`
        : stateMeta.label;

  const standbyEnabled = status?.standby_enabled ?? true;
  const autoSyncSession = status?.auto_sync_session ?? true;

  const strengthValue = strengthDraft ?? Math.round((status?.strength ?? 0.85) * 100);
  const offsetValue = offsetDraft ?? Math.round((status?.attention_offset ?? 0) * 100);

  const run = async (fn: () => Promise<{ snapshot: EyeContactStateSnapshot }>): Promise<void> => {
    setBusy(true);
    try {
      const res = await fn();
      setSnapshot(res.snapshot);
    } finally {
      setBusy(false);
    }
  };

  const copyCommand = (id: string, cmd: string): void => {
    void navigator.clipboard?.writeText(cmd).then(() => {
      setCopiedCmd(id);
      setTimeout(() => setCopiedCmd((cur) => (cur === id ? null : cur)), 2000);
    });
  };

  const isLegacyLabel =
    typeof virtcamLabel === "string" && virtcamLabel.toLowerCase().includes("openbroadcast");

  return (
    <div className="space-y-4">
      <div>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-title2 text-ink-primary flex items-center gap-2">
              <Eye size={17} strokeWidth={ICON_STROKE} className="text-accent-text" aria-hidden="true" />
              Eye contact
            </h2>
            <p className="mt-1 font-callout text-ink-secondary">
              Built-in local gaze correction that keeps your eyes aligned with the webcam during video calls and Live Interviews.
            </p>
          </div>
          <span
            className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1 font-caption1 font-medium ${stateMeta.className}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${stateMeta.dot}`} aria-hidden="true" />
            {badgeLabel}
          </span>
        </div>
      </div>

      {snapshot && !snapshot.available && (
        <Notice
          tone="warning"
          compact
          title="Eye Contact engine unavailable"
          message="The bundled Eye Contact module could not be found in this installation. Verify your Eave install or restart the app."
        />
      )}

      {snapshot?.directWebcamAlert && !capturing && (
        <Notice
          tone="info"
          compact
          title={`Built-in webcam in use (${snapshot.directWebcamAlert.app})`}
          message={`Switch your call camera to '${virtcamLabel}' so Eye Contact activates automatically.`}
        />
      )}

      {state === "camera_unavailable" && (
        <Notice
          tone="warning"
          compact
          title="Camera unavailable"
          message={snapshot?.lastError || stateMeta.description}
          action={
            <Button
              variant="secondary"
              size="xs"
              disabled={busy}
              onClick={() => void run(() => window.eave.eyeContact.start())}
            >
              Retry camera
            </Button>
          }
        />
      )}

      {state === "virtcam_unavailable" && (
        <Notice
          tone="warning"
          compact
          title="Virtual camera unavailable"
          message={
            runtimeInfo?.platformNote ||
            snapshot?.lastError ||
            stateMeta.description
          }
          action={
            <Button
              variant="secondary"
              size="xs"
              disabled={busy}
              onClick={() => {
                setShowSetupDetails(true);
                void refreshDevices();
              }}
            >
              Recheck
            </Button>
          }
        />
      )}

      {state === "model_loading" && (
        <Notice
          tone="info"
          compact
          title="Loading DeepWarp neural model…"
          message="PyTorch is initializing on your CPU. Geometric correction remains active until loading finishes."
          action={
            <Button
              variant="secondary"
              size="xs"
              disabled={busy}
              onClick={() => void run(() => window.eave.eyeContact.setPreset("balanced"))}
            >
              Use Balanced
            </Button>
          }
        />
      )}

      {snapshot?.lastError &&
        state !== "camera_unavailable" &&
        state !== "virtcam_unavailable" && (
          <Notice
            tone="error"
            compact
            title={state === "recovering" ? "Recovering Eye Contact" : "Eye Contact issue"}
            message={snapshot.lastError}
            action={
              <Button
                variant="secondary"
                size="xs"
                disabled={busy}
                onClick={() => void run(() => window.eave.eyeContact.restart())}
              >
                Restart engine
              </Button>
            }
          />
        )}

      <Card className="p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="font-body-strong text-ink-primary">Live camera preview</div>
            <div className="font-caption1 text-ink-secondary">
              See exactly how your eyes look on your virtual camera before joining a call. Processed strictly locally.
            </div>
          </div>
          {previewOn && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-state-success-border bg-state-success-soft px-2.5 py-0.5 font-caption2 font-medium text-state-success">
              <span className="h-1.5 w-1.5 rounded-full bg-state-success" aria-hidden="true" />
              Live
            </span>
          )}
        </div>

        <div className="relative overflow-hidden rounded-xl border border-line-subtle bg-[#101218] aspect-video min-h-[240px] flex items-center justify-center">
          {previewOn && previewFrame ? (
            <>
              <img
                src={`data:image/jpeg;base64,${previewFrame.jpeg}`}
                alt="Eye Contact live camera preview"
                className="h-full w-full object-contain select-none"
                draggable={false}
              />
              {previewFrame.compare && (
                <>
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-white/25"
                  />
                  <span className="pointer-events-none absolute left-3 top-3 rounded-full bg-black/60 px-2.5 py-0.5 font-caption2 font-medium text-[#d4d8e2] backdrop-blur-sm">
                    Original
                  </span>
                  <span className="pointer-events-none absolute right-3 top-3 rounded-full bg-black/60 px-2.5 py-0.5 font-caption2 font-medium text-[#a99cff] backdrop-blur-sm">
                    Corrected
                  </span>
                </>
              )}
              {isTrainingRunning && training?.phase === "collecting" && training.target && (
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 transition-all duration-300 ease-out"
                  style={{
                    left: `${Math.max(5, Math.min(95, training.target.x * 100))}%`,
                    top: `${Math.max(6, Math.min(94, training.target.y * 100))}%`,
                  }}
                >
                  <span className="relative flex h-9 w-9 items-center justify-center">
                    <span className="absolute inset-0 rounded-full bg-[#8b7cf6]/35 animate-ping motion-reduce:animate-none" />
                    <span className="absolute h-7 w-7 rounded-full border-2 border-[#a99cff] bg-[#1b1a33]/75 shadow-[0_0_16px_rgba(139,124,246,0.75)]" />
                    <span className="relative h-2.5 w-2.5 rounded-full bg-white" />
                  </span>
                </div>
              )}
              {isTrainingRunning && training?.message && (
                <div className="pointer-events-none absolute inset-x-4 top-3 flex flex-col items-center gap-1.5">
                  <span className="rounded-full border border-accent-border bg-black/75 px-3.5 py-1 font-caption1 font-medium text-white backdrop-blur-sm">
                    {training.message}
                  </span>
                  {training.phase === "collecting" &&
                    training.quality_hint &&
                    training.quality_hint !== "ok" &&
                    QUALITY_HINT_LABELS[training.quality_hint] && (
                      <span className="rounded-full border border-state-warning-border bg-black/80 px-3 py-0.5 font-caption2 font-medium text-[#fbbf24] backdrop-blur-sm">
                        {QUALITY_HINT_LABELS[training.quality_hint]}
                      </span>
                    )}
                </div>
              )}
              {!isTrainingRunning && status?.calibrating && (
                <div className="pointer-events-none absolute inset-x-4 top-3 flex justify-center">
                  <span className="rounded-full border border-accent-border bg-black/75 px-3.5 py-1 font-caption1 font-medium text-white backdrop-blur-sm">
                    Look straight at your webcam lens… ({status.calibration_samples ?? 0} samples)
                  </span>
                </div>
              )}
              {isTrainingRunning && training?.coverage && (
                <div className="pointer-events-none absolute bottom-3 right-3 flex items-center gap-1 rounded-full bg-black/65 px-2 py-1 backdrop-blur-sm">
                  {COVERAGE_ITEMS.map(([key, short]) => {
                    const count = training.coverage?.[key] ?? 0;
                    const filled = count >= 8;
                    const partial = count > 0 && !filled;
                    return (
                      <span
                        key={key}
                        title={`${key}: ${count} pairs`}
                        className={`inline-flex h-5 w-5 items-center justify-center rounded-full font-caption2 font-medium ${
                          filled
                            ? "bg-state-success/25 text-state-success border border-state-success-border"
                            : partial
                              ? "bg-accent-tint text-accent-text border border-accent-border"
                              : "bg-white/10 text-[#a3a8b8] border border-white/10"
                        }`}
                      >
                        {short}
                      </span>
                    );
                  })}
                </div>
              )}
              <div className="pointer-events-none absolute bottom-3 left-3">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-black/60 px-2.5 py-0.5 font-caption2 text-[#e8eaf0] backdrop-blur-sm">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      !previewFrame.gaze.face_detected
                        ? "bg-state-warning"
                        : previewFrame.gaze.blinking
                          ? "bg-ink-muted"
                          : previewFrame.gaze.looking_at_camera
                            ? "bg-state-success"
                            : "bg-accent-text"
                    }`}
                    aria-hidden="true"
                  />
                  {!previewFrame.gaze.face_detected
                    ? "Position your face in frame"
                    : previewFrame.gaze.blinking
                      ? "Blink detected (paused)"
                      : previewFrame.gaze.looking_at_camera
                        ? "Looking at camera"
                        : "Correcting gaze"}
                </span>
              </div>
            </>
          ) : (
            <div className="px-6 text-center space-y-3">
              <Eye
                size={26}
                strokeWidth={ICON_STROKE}
                className="mx-auto text-ink-muted"
                aria-hidden="true"
              />
              <div className="space-y-1">
                <div className="font-body-strong text-[#e8eaf0]">
                  {previewOn ? "Opening webcam…" : "Preview is paused"}
                </div>
                <p className="font-caption1 text-[#a3a8b8] max-w-md mx-auto">
                  Preview uses Eave&apos;s Eye Contact engine directly — your webcam LED turns off again as soon as you stop previewing or leave Settings.
                </p>
              </div>
              {!previewOn && (
                <Button
                  variant="primary"
                  size="sm"
                  disabled={busy || !snapshot?.available}
                  onClick={() => void togglePreview(true)}
                >
                  <Play size={13} strokeWidth={ICON_STROKE} aria-hidden="true" />
                  Preview my camera
                </Button>
              )}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant={previewOn ? "secondary" : "primary"}
              size="sm"
              disabled={busy || !snapshot?.available}
              onClick={() => void togglePreview(!previewOn)}
            >
              {previewOn ? (
                <>
                  <Square size={12} strokeWidth={ICON_STROKE} aria-hidden="true" />
                  Stop preview
                </>
              ) : (
                <>
                  <Play size={12} strokeWidth={ICON_STROKE} aria-hidden="true" />
                  Preview my camera
                </>
              )}
            </Button>
            <Button
              variant={previewCompare ? "primary" : "secondary"}
              size="sm"
              disabled={busy || !snapshot?.available}
              onClick={() => void updatePreviewOption({ compare: !previewCompare })}
            >
              Compare
            </Button>
            <Button
              variant={previewMirror ? "primary" : "secondary"}
              size="sm"
              disabled={busy || !snapshot?.available}
              onClick={() => void updatePreviewOption({ mirror: !previewMirror })}
            >
              Mirror
            </Button>
          </div>
          <Button
            variant={status?.calibrating ? "primary" : "secondary"}
            size="sm"
            disabled={busy || !capturing}
            onClick={() =>
              void run(() =>
                window.eave.eyeContact.calibrate(status?.calibrating ? "stop" : "start"),
              )
            }
          >
            {status?.calibrating ? "Finish calibration" : "Calibrate gaze"}
          </Button>
        </div>
      </Card>

      <Card className="p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="font-body-strong text-ink-primary">
              {capturing ? "Webcam active" : "Eye contact engine"}
            </div>
            <div className="mt-0.5 font-caption1 text-ink-secondary">
              {capturing
                ? `Camera ${status?.camera_index ?? 0}${status?.virtcam_active ? ` → ${virtcamLabel} (${status.virtcam_device})` : ""}${
                    status?.wake_reason === "virtcam_consumer"
                      ? ` · auto-started for ${status.consumer_app || "call"}`
                      : status?.wake_reason === "eave_session"
                        ? " · synced with Live Interview"
                        : " · manual preview"
                  }`
                : stateMeta.description}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={busy || !snapshot?.available}
              onClick={() => void refreshDevices()}
            >
              <RefreshCw size={13} strokeWidth={ICON_STROKE} aria-hidden="true" />
              Devices
            </Button>
            <Button
              variant="secondary"
              size="sm"
              disabled={busy || !snapshot?.available}
              onClick={() => void run(() => window.eave.eyeContact.restart())}
            >
              Restart
            </Button>
            <Button
              variant={capturing ? "destructive" : "primary"}
              size="sm"
              loading={busy && state === "initializing"}
              disabled={busy || !snapshot?.available}
              onClick={() =>
                void run(() =>
                  capturing ? window.eave.eyeContact.stop() : window.eave.eyeContact.start(),
                )
              }
            >
              {capturing ? "Pause camera" : "Start camera"}
            </Button>
          </div>
        </div>

        <div className="border-t border-line-subtle pt-3 flex items-center justify-between gap-3">
          <div>
            <div className="font-body-strong text-ink-primary">Enable eye correction</div>
            <div className="font-caption1 text-ink-secondary">
              Gently shifts your irises toward the camera while keeping eyelids and skin natural.
            </div>
          </div>
          <Switch
            checked={Boolean(status?.enabled ?? true)}
            disabled={busy || !snapshot?.available}
            onChange={(checked) => void run(() => window.eave.eyeContact.setEnabled(checked))}
            label="Enable eye correction"
          />
        </div>

        <div className="border-t border-line-subtle pt-3 flex items-center justify-between gap-3">
          <div>
            <div className="font-body-strong text-ink-primary">Automatic standby for video calls</div>
            <div className="font-caption1 text-ink-secondary">
              Keeps {virtcamLabel} visible in Meet, Zoom, and Teams with your webcam LED off until a call opens it.
            </div>
          </div>
          <Switch
            checked={standbyEnabled}
            disabled={busy || !snapshot?.available}
            onChange={(checked) =>
              void run(() => window.eave.eyeContact.setStandby(checked, autoSyncSession))
            }
            label="Automatic standby for video calls"
          />
        </div>

        <div className="border-t border-line-subtle pt-3 flex items-center justify-between gap-3">
          <div>
            <div className="font-body-strong text-ink-primary">Sync with Eave Live Interview</div>
            <div className="font-caption1 text-ink-secondary">
              Activates when you start listening in Live Interview and sleeps afterward if no call is still using the camera.
            </div>
          </div>
          <Switch
            checked={autoSyncSession}
            disabled={busy || !snapshot?.available}
            onChange={(checked) =>
              void run(() => window.eave.eyeContact.setStandby(standbyEnabled, checked))
            }
            label="Sync with Eave Live Interview"
          />
        </div>
      </Card>

      <Card className="p-4 space-y-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="block mb-1 font-caption1 font-medium text-ink-secondary">
              Performance preset
            </label>
            <Select
              aria-label="Performance preset"
              value={status?.preset ?? "balanced"}
              disabled={busy || !snapshot?.available}
              onChange={(e) =>
                void run(() =>
                  window.eave.eyeContact.setPreset(e.target.value as EyeContactPreset),
                )
              }
              options={[
                ["balanced", "Balanced (Recommended)"],
                ["ultra_low", "Ultra Low CPU"],
                ["neural_quality", "Neural Quality (DeepWarp)"],
              ]}
            />
          </div>
          <div>
            <label className="block mb-1 font-caption1 font-medium text-ink-secondary">
              Correction mode
            </label>
            <Select
              aria-label="Correction mode"
              value={status?.mode ?? "geometric"}
              disabled={busy || !snapshot?.available}
              onChange={(e) =>
                void run(() =>
                  window.eave.eyeContact.setMode(e.target.value as EyeContactMode),
                )
              }
              options={
                status && !status.neural_available
                  ? [["geometric", "Geometric (Fastest)"]]
                  : [
                      ["geometric", "Geometric (Fastest)"],
                      ["neural", "Neural (DeepWarp)"],
                    ]
              }
            />
            <div className="mt-1 font-caption2 text-ink-muted">
              {state === "model_loading"
                ? "Loading neural model in background…"
                : status?.neural_loaded
                  ? "DeepWarp model loaded in memory."
                  : status?.neural_available
                    ? "DeepWarp model ready (loads lazily when selected)."
                    : "Optional CPU PyTorch runtime not installed; using fast geometric mode."}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <RangeSlider
            id="eye-contact-strength"
            label="Strength"
            value={strengthValue}
            min={0}
            max={100}
            step={1}
            disabled={busy || !snapshot?.available}
            showValue
            formatValue={(v) => `${Math.round(v)}%`}
            onChange={(val) => setStrengthDraft(val)}
            onCommit={(val) => {
              setStrengthDraft(null);
              void run(() => window.eave.eyeContact.setParams({ strength: val / 100 }));
            }}
          />
          <RangeSlider
            id="eye-contact-offset"
            label="Vertical offset"
            value={offsetValue}
            min={-50}
            max={50}
            step={1}
            disabled={busy || !snapshot?.available}
            showValue
            formatValue={(v) => `${(v / 100).toFixed(2)}`}
            onChange={(val) => setOffsetDraft(val)}
            onCommit={(val) => {
              setOffsetDraft(null);
              void run(() => window.eave.eyeContact.setParams({ attention_offset: val / 100 }));
            }}
          />
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 border-t border-line-subtle pt-3">
          <div>
            <label className="block mb-1 font-caption1 font-medium text-ink-secondary">
              Physical webcam
            </label>
            <Select
              aria-label="Physical webcam"
              value={String(status?.camera_index ?? 0)}
              disabled={busy || !snapshot?.available || devices.cameras.length === 0}
              onChange={(e) =>
                void run(() => window.eave.eyeContact.setCamera(Number(e.target.value)))
              }
              options={
                devices.cameras.length === 0
                  ? [["0", "Camera 0 (Click Devices to refresh)"]]
                  : devices.cameras.map((cam): [string, string] => [
                      String(cam.index),
                      `${cam.label} (${cam.device})`,
                    ])
              }
            />
          </div>
          <div>
            <label className="block mb-1 font-caption1 font-medium text-ink-secondary">
              Virtual camera output
            </label>
            <div className="flex items-center gap-2">
              <Select
                aria-label="Virtual camera device"
                value={status?.virtcam_device ?? "/dev/video10"}
                disabled={busy || !snapshot?.available}
                onChange={(e) =>
                  void run(() =>
                    window.eave.eyeContact.setVirtcam(
                      Boolean(status?.virtcam_active),
                      e.target.value,
                    ),
                  )
                }
                options={(devices.virtcams.length > 0
                  ? devices.virtcams
                  : [{ index: 10, device: status?.virtcam_device || "/dev/video10", label: virtcamLabel }]
                ).map((vc): [string, string] => [vc.device, `${vc.label} (${vc.device})`])}
              />
              <Button
                variant={status?.virtcam_active ? "primary" : "secondary"}
                size="sm"
                disabled={busy || !snapshot?.available}
                onClick={() =>
                  void run(() =>
                    window.eave.eyeContact.setVirtcam(
                      !status?.virtcam_active,
                      status?.virtcam_device || "/dev/video10",
                    ),
                  )
                }
              >
                {status?.virtcam_active ? "On" : "Off"}
              </Button>
            </div>
          </div>
        </div>
      </Card>

      <Card className="p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="font-body-strong text-ink-primary">Calibration</div>
            <div className="font-caption1 text-ink-secondary">
              {status?.calibrating
                ? "Look straight at your webcam lens, then click Finish."
                : status?.calibrated
                  ? "Custom gaze anchor saved across restarts."
                  : "Using default eye center."}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant={status?.calibrating ? "primary" : "secondary"}
              size="sm"
              disabled={busy || !capturing}
              onClick={() =>
                void run(() =>
                  window.eave.eyeContact.calibrate(status?.calibrating ? "stop" : "start"),
                )
              }
            >
              {status?.calibrating ? "Finish calibration" : "Calibrate gaze"}
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={busy || !snapshot?.available}
              onClick={() => void run(() => window.eave.eyeContact.calibrate("reset"))}
            >
              Reset
            </Button>
          </div>
        </div>

        <div className="border-t border-line-subtle pt-3 grid grid-cols-2 gap-3 sm:grid-cols-5 font-caption1">
          <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
            <div className="text-ink-muted">Camera FPS</div>
            <div className="mt-0.5 font-mono text-ink-primary">
              {status?.metrics?.fps?.camera?.toFixed(1) ?? "—"}
            </div>
          </div>
          <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
            <div className="text-ink-muted">Processed FPS</div>
            <div className="mt-0.5 font-mono text-ink-primary">
              {status?.metrics?.fps?.processed?.toFixed(1) ?? "—"}
            </div>
          </div>
          <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
            <div className="text-ink-muted">VirtCam FPS</div>
            <div className="mt-0.5 font-mono text-ink-primary">
              {status?.metrics?.fps?.virtcam?.toFixed(1) ?? "—"}
            </div>
          </div>
          <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
            <div className="text-ink-muted">Latency avg/P95</div>
            <div className="mt-0.5 font-mono text-ink-primary">
              {totalStage
                ? `${totalStage.avg_ms.toFixed(1)} / ${totalStage.p95_ms.toFixed(1)} ms`
                : "—"}
            </div>
          </div>
          <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
            <div className="text-ink-muted">CPU / RAM</div>
            <div className="mt-0.5 font-mono text-ink-primary">
              {status?.metrics
                ? `${status.metrics.cpu_percent.toFixed(0)}% · ${status.metrics.memory_mb.toFixed(0)} MB`
                : "—"}
            </div>
          </div>
        </div>
      </Card>

      <Card className="p-4 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <div className="font-body-strong text-ink-primary flex items-center gap-1.5">
                <Sparkles size={15} strokeWidth={ICON_STROKE} className="text-accent-text" aria-hidden="true" />
                Personal neural model &amp; training
              </div>
              <span
                className={`rounded-full border px-2 py-0.5 font-caption2 font-medium ${
                  modelInfo?.source === "personalized"
                    ? "border-state-success-border bg-state-success-soft text-state-success"
                    : "border-line bg-bg-subtle text-ink-secondary"
                }`}
              >
                {modelInfo?.source === "personalized"
                  ? `Personalized${
                      modelInfo.quality_grade ? ` · ${formatQualityGrade(modelInfo.quality_grade)}` : ""
                    }${
                      typeof modelInfo.improvement_pct === "number" && modelInfo.improvement_pct > 0
                        ? ` (+${Math.round(modelInfo.improvement_pct)}%)`
                        : ""
                    }${modelInfo.num_pairs ? ` · ${modelInfo.num_pairs} pairs` : ""}`
                  : modelInfo?.source === "bundled"
                    ? "Bundled default · 184 pairs"
                    : "Unavailable"}
              </span>
            </div>
            <p className="font-caption1 text-ink-secondary max-w-xl">
              <strong>Do I need training?</strong> Not for <strong>Balanced (Geometric)</strong> — it works right away with a quick calibration. For <strong>Neural Quality (DeepWarp)</strong>, guided training auto-calibrates your center gaze, filters blurry/dark frames, and fine-tunes from your eyes so irises stay crisp.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {isTrainingRunning ? (
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void run(() => window.eave.eyeContact.trainCancel())}
              >
                Cancel
              </Button>
            ) : modelInfo?.source === "personalized" ? (
              <>
                <Button
                  variant="primary"
                  size="sm"
                  disabled={busy || !snapshot?.available || !status?.neural_available}
                  onClick={() => {
                    previewActiveRef.current = true;
                    setPreviewOn(true);
                    void run(() => window.eave.eyeContact.trainStart({ mode: "append" }));
                  }}
                >
                  <Sparkles size={13} strokeWidth={ICON_STROKE} aria-hidden="true" />
                  Add lighting / samples (~18s)
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={busy || !snapshot?.available || !status?.neural_available}
                  onClick={() => {
                    previewActiveRef.current = true;
                    setPreviewOn(true);
                    void run(() => window.eave.eyeContact.trainStart({ mode: "standard" }));
                  }}
                >
                  Retrain (~30s)
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={busy}
                  onClick={() => void run(() => window.eave.eyeContact.trainResetModel())}
                >
                  <RotateCcw size={13} strokeWidth={ICON_STROKE} aria-hidden="true" />
                  Reset
                </Button>
              </>
            ) : (
              <>
                <Button
                  variant="primary"
                  size="sm"
                  disabled={busy || !snapshot?.available || !status?.neural_available}
                  onClick={() => {
                    previewActiveRef.current = true;
                    setPreviewOn(true);
                    void run(() => window.eave.eyeContact.trainStart({ mode: "standard" }));
                  }}
                >
                  <Sparkles size={13} strokeWidth={ICON_STROKE} aria-hidden="true" />
                  Train personal model (~30s)
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={busy || !snapshot?.available || !status?.neural_available}
                  onClick={() => {
                    previewActiveRef.current = true;
                    setPreviewOn(true);
                    void run(() => window.eave.eyeContact.trainStart({ mode: "quick" }));
                  }}
                >
                  Quick (~18s)
                </Button>
              </>
            )}
          </div>
        </div>

        {modelInfo?.source === "personalized" &&
          !isTrainingRunning &&
          (typeof modelInfo.improvement_pct === "number" ||
            typeof modelInfo.sharpness_ratio === "number" ||
            modelInfo.coverage) && (
            <div className="border-t border-line-subtle pt-3 grid grid-cols-2 gap-3 sm:grid-cols-4 font-caption1">
              <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
                <div className="text-ink-muted">Quality</div>
                <div className="mt-0.5 font-medium text-ink-primary">
                  {modelInfo.quality_grade ? formatQualityGrade(modelInfo.quality_grade) : "Trained"}
                </div>
              </div>
              <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
                <div className="text-ink-muted">Clarity gain</div>
                <div className="mt-0.5 font-mono text-ink-primary">
                  {typeof modelInfo.improvement_pct === "number"
                    ? `+${modelInfo.improvement_pct.toFixed(1)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
                <div className="text-ink-muted">Sharpness</div>
                <div className="mt-0.5 font-mono text-ink-primary">
                  {typeof modelInfo.sharpness_ratio === "number"
                    ? `${Math.round(modelInfo.sharpness_ratio * 100)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded-md bg-bg-subtle border border-line-subtle px-3 py-2">
                <div className="text-ink-muted">Directions</div>
                <div className="mt-0.5 font-mono text-ink-primary">
                  {modelInfo.coverage
                    ? `${COVERAGE_ITEMS.filter(([k]) => (modelInfo.coverage?.[k] ?? 0) > 0).length}/5 covered`
                    : "—"}
                </div>
              </div>
            </div>
          )}

        {training && training.phase !== "idle" && (
          <div className="space-y-1.5 border-t border-line-subtle pt-3">
            <div className="flex items-center justify-between gap-2 font-caption1">
              <span
                className={
                  training.phase === "error"
                    ? "text-state-error"
                    : training.phase === "completed"
                      ? "text-state-success"
                      : "text-ink-primary"
                }
              >
                {training.message}
              </span>
              <span className="font-mono text-ink-muted">{Math.round(training.progress)}%</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-subtle">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  training.phase === "error"
                    ? "bg-state-error"
                    : training.phase === "completed"
                      ? "bg-state-success"
                      : "bg-accent"
                }`}
                style={{ width: `${Math.max(2, Math.min(100, training.progress))}%` }}
              />
            </div>
          </div>
        )}
      </Card>

      <Card className="p-4 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div>
            <div className="font-body-strong text-ink-primary">Virtual camera setup &amp; platform info</div>
            <div className="font-caption1 text-ink-secondary">
              {runtimeInfo?.platformNote ||
                "All video frames are processed strictly on your device and never transmitted."}
            </div>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setShowSetupDetails((v) => !v)}
          >
            {showSetupDetails ? "Hide details" : "Show details"}
          </Button>
        </div>

        {showSetupDetails && (
          <div className="border-t border-line-subtle pt-3 space-y-3 font-caption1 text-ink-secondary">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>Detected virtual camera</span>
              <span className="font-mono text-ink-primary">
                {status?.virtcam_available === false
                  ? "None detected"
                  : `${virtcamLabel} (${status?.virtcam_device ?? "/dev/video10"})`}
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>Local model integrity</span>
              <span className="font-mono text-ink-primary">
                {runtimeInfo?.modelsVerified ? "Verified (SHA-256)" : "Verification pending"}
              </span>
            </div>
            {runtimeInfo?.platformSupport === "native-loopback" && status?.virtcam_available === false && (
              <div className="space-y-1.5 rounded-lg border border-line-subtle bg-bg-subtle p-3">
                <div className="font-medium text-ink-primary">
                  Optional: Load v4l2loopback on Linux (requires sudo)
                </div>
                <div className="flex items-center justify-between gap-2">
                  <code className="overflow-x-auto text-[11px] text-ink-secondary">
                    {SETUP_LOOPBACK_CMD}
                  </code>
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => copyCommand("setup", SETUP_LOOPBACK_CMD)}
                  >
                    {copiedCmd === "setup" ? <Check size={12} /> : <Copy size={12} />}
                    {copiedCmd === "setup" ? "Copied" : "Copy"}
                  </Button>
                </div>
              </div>
            )}
            {runtimeInfo?.platformSupport === "native-loopback" && isLegacyLabel && (
              <div className="space-y-1.5 rounded-lg border border-line-subtle bg-bg-subtle p-3">
                <div className="font-medium text-ink-primary">
                  Optional: Rename virtual camera label from &ldquo;OpenBroadcast&rdquo; to &ldquo;Eave Camera&rdquo;
                </div>
                <p className="font-caption2 text-ink-muted">
                  Eave works automatically with the existing label. Run this manually only if you want Meet and Zoom to list &ldquo;Eave Camera&rdquo;.
                </p>
                <div className="flex items-center justify-between gap-2">
                  <code className="overflow-x-auto text-[11px] text-ink-secondary">
                    {RENAME_LOOPBACK_CMD}
                  </code>
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() => copyCommand("rename", RENAME_LOOPBACK_CMD)}
                  >
                    {copiedCmd === "rename" ? <Check size={12} /> : <Copy size={12} />}
                    {copiedCmd === "rename" ? "Copied" : "Copy"}
                  </Button>
                </div>
              </div>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}
