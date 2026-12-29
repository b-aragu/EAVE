/** Shared types, defaults, and state machine for Eave Eye Contact. */

export type EyeContactPreset = "ultra_low" | "balanced" | "neural_quality";
export type EyeContactMode = "geometric" | "neural";
export type EyeContactServiceMode = "stopped" | "standby" | "active";
export type EyeContactWakeReason =
  | "manual"
  | "virtcam_consumer"
  | "eave_session"
  | "preview"
  | null;

export type EyeContactTrainingMode = "quick" | "standard" | "append";
export type EyeContactQualityGrade = "excellent" | "good" | "fair";

export interface EyeContactTrainingCoverage {
  center: number;
  left: number;
  right: number;
  up: number;
  down: number;
}

export interface EyeContactModelInfo {
  source: "personalized" | "bundled" | "missing";
  num_pairs?: number;
  val_loss?: number;
  baseline_loss?: number;
  improvement_pct?: number;
  sharpness_ratio?: number;
  quality_grade?: EyeContactQualityGrade;
  coverage?: EyeContactTrainingCoverage;
  epochs?: number;
  warm_started?: boolean;
  trained_at?: number;
}

export interface EyeContactPreviewOptions {
  compare?: boolean;
  mirror?: boolean;
  fps?: number;
  stopCapture?: boolean;
}

export interface EyeContactPreviewFrame {
  jpeg: string;
  compare: boolean;
  mirror: boolean;
  width: number;
  height: number;
  gaze: {
    face_detected: boolean;
    blinking: boolean;
    looking_at_camera: boolean;
    yaw: number;
    pitch: number;
  };
}

export interface EyeContactTrainingProgress {
  phase: "idle" | "collecting" | "training" | "completed" | "cancelled" | "error";
  step?: string;
  step_index?: number;
  total_steps?: number;
  target?: { x: number; y: number };
  remaining_s?: number;
  pairs?: number;
  coverage?: EyeContactTrainingCoverage;
  quality_hint?: string;
  epoch?: number;
  total_epochs?: number;
  progress: number;
  message: string;
  val_loss?: number;
  baseline_loss?: number;
  improvement_pct?: number;
  sharpness_ratio?: number;
  quality_grade?: EyeContactQualityGrade;
  calibration_offset?: EyeContactCalibrationOffset;
}
export type EyeContactConnectionState =
  | "disconnected"
  | "starting"
  | "connected"
  | "error";

/** Authoritative 8-state user-facing Eye Contact state machine. */
export type EyeContactState =
  | "disconnected"
  | "initializing"
  | "standby"
  | "active"
  | "model_loading"
  | "camera_unavailable"
  | "virtcam_unavailable"
  | "recovering";

export interface EyeContactCalibrationOffset {
  yaw: number;
  pitch: number;
}

export interface EyeContactSettings {
  enabled: boolean;
  standbyEnabled: boolean;
  autoSyncLiveInterview: boolean;
  cameraIndex: number;
  virtcamDevice: string;
  preset: EyeContactPreset;
  mode: EyeContactMode;
  strength: number;
  amplification: number;
  attentionOffset: number;
  adaptiveNeural: boolean;
  neuralInterval: number;
  calibrationOffset: EyeContactCalibrationOffset;
}

export const DEFAULT_EYE_CONTACT_SETTINGS: EyeContactSettings = {
  enabled: true,
  standbyEnabled: true,
  autoSyncLiveInterview: true,
  cameraIndex: 0,
  virtcamDevice: "/dev/video10",
  preset: "balanced",
  mode: "geometric",
  strength: 0.85,
  amplification: 1.0,
  attentionOffset: 0.0,
  adaptiveNeural: true,
  neuralInterval: 2,
  calibrationOffset: { yaw: 0, pitch: 0 },
};

export interface EyeContactRuntimeInfo {
  engineSource: "bundled" | "workspace" | "override" | "missing";
  pythonReady: boolean;
  modelsVerified: boolean;
  missingModels: string[];
  platformSupport: "native-loopback" | "external-virtcam" | "unsupported";
  platformNote: string;
  virtcamLabel: string | null;
}

export interface EyeContactDirectWebcamAlert {
  app: string;
  device: string;
  virtcamDevice: string;
}

export interface EyeContactDevice {
  index: number;
  device: string;
  label: string;
}

export interface EyeContactDeviceList {
  cameras: EyeContactDevice[];
  virtcams: EyeContactDevice[];
}

export interface EyeContactStageMetric {
  avg_ms: number;
  p95_ms: number;
  max_ms: number;
  count: number;
}

export interface EyeContactMetrics {
  fps: {
    camera: number;
    processed: number;
    display: number;
    virtcam: number;
  };
  stages: Record<string, EyeContactStageMetric>;
  dropped_frames: number;
  neural_fallbacks: number;
  cpu_percent: number;
  memory_mb: number;
}

export interface EyeContactStatus {
  version?: string;
  enabled: boolean;
  preset: EyeContactPreset;
  mode: EyeContactMode;
  neural_available: boolean;
  neural_loaded?: boolean;
  neural_model_info?: EyeContactModelInfo;
  segmenter_available: boolean;
  segmenter_loaded?: boolean;
  model_loading?: boolean;
  model_load_error?: string | null;
  virtcam_active: boolean;
  virtcam_available?: boolean;
  virtcam_device: string;
  virtcam_label?: string | null;
  calibrating: boolean;
  calibration_samples?: number;
  calibrated: boolean;
  calibration_offset?: EyeContactCalibrationOffset;
  preview_active?: boolean;
  training_active?: boolean;
  strength: number;
  amplification: number;
  attention_offset: number;
  adaptive_neural: boolean;
  neural_interval: number;
  budget_throttled?: boolean;
  camera_state?: "idle" | "connected" | "disconnected" | "error";
  camera_index?: number;
  capturing?: boolean;
  service_mode?: EyeContactServiceMode;
  standby_enabled?: boolean;
  auto_sync_session?: boolean;
  wake_reason?: EyeContactWakeReason;
  consumer_app?: string | null;
  direct_webcam_app?: string | null;
  models_verified?: boolean;
  missing_models?: string[];
  hardware?: {
    cpu_count: number;
    device: string;
  };
  metrics: EyeContactMetrics;
}

export interface EyeContactStateSnapshot {
  state: EyeContactState;
  connectionState: EyeContactConnectionState;
  available: boolean;
  engineVersion?: string;
  lastError: string | null;
  lastErrorCode: string | null;
  modelLoading?: boolean;
  previewActive?: boolean;
  training?: EyeContactTrainingProgress | null;
  recoveryAttempt?: number;
  maxRecoveryAttempts?: number;
  runtimeInfo?: EyeContactRuntimeInfo;
  directWebcamAlert?: EyeContactDirectWebcamAlert | null;
  status: EyeContactStatus | null;
}

export interface EyeContactParamsPatch {
  strength?: number;
  amplification?: number;
  attention_offset?: number;
  adaptive_neural?: boolean;
  neural_interval?: number;
}

export interface EyeContactOperationResult {
  ok: boolean;
  code?: string;
  error?: string;
  snapshot: EyeContactStateSnapshot;
  devices?: EyeContactDeviceList;
  calibrated?: boolean;
  calibrationOffset?: EyeContactCalibrationOffset;
  modelLoading?: boolean;
}

const CAMERA_ERROR_CODES = new Set([
  "CAMERA_OPEN_FAILED",
  "CAMERA_UNAVAILABLE",
  "CAMERA_IN_USE",
  "CAMERA_DISCONNECTED",
]);

const VIRTCAM_ERROR_CODES = new Set([
  "VIRTCAM_UNAVAILABLE",
  "VIRTCAM_FAILED",
]);

/**
 * Pure deterministic state derivation for Eave's 8-state Eye Contact machine.
 */
export function deriveEyeContactState(input: {
  connectionState: EyeContactConnectionState;
  recovering: boolean;
  modelLoading: boolean;
  lastErrorCode: string | null;
  status: EyeContactStatus | null;
}): EyeContactState {
  if (input.recovering) return "recovering";
  if (input.connectionState === "starting") return "initializing";
  if (input.modelLoading || input.status?.model_loading) return "model_loading";
  if (input.lastErrorCode && CAMERA_ERROR_CODES.has(input.lastErrorCode)) {
    return "camera_unavailable";
  }
  if (input.status?.camera_state === "disconnected" || input.status?.camera_state === "error") {
    return "camera_unavailable";
  }
  if (input.lastErrorCode && VIRTCAM_ERROR_CODES.has(input.lastErrorCode)) {
    return "virtcam_unavailable";
  }
  if (input.connectionState === "connected") {
    if (input.status?.capturing) return "active";
    if (input.status?.standby_enabled && input.status.virtcam_available === false) {
      return "virtcam_unavailable";
    }
    if (input.status?.service_mode === "standby") return "standby";
    if (input.status?.virtcam_available === false && input.status.virtcam_active === false) {
      return "virtcam_unavailable";
    }
    return "disconnected";
  }
  return "disconnected";
}

export function normalizeEyeContactSettings(
  raw: unknown,
  base: EyeContactSettings = DEFAULT_EYE_CONTACT_SETTINGS,
): EyeContactSettings {
  const src = raw && typeof raw === "object" && !Array.isArray(raw)
    ? (raw as Record<string, unknown>)
    : {};
  const clamp = (val: unknown, min: number, max: number, fallback: number): number => {
    if (typeof val !== "number" || !Number.isFinite(val)) return fallback;
    return Math.max(min, Math.min(max, val));
  };
  const presetRaw = src.preset;
  const preset: EyeContactPreset =
    presetRaw === "ultra_low" || presetRaw === "balanced" || presetRaw === "neural_quality"
      ? presetRaw
      : base.preset;
  const modeRaw = src.mode;
  const mode: EyeContactMode =
    modeRaw === "geometric" || modeRaw === "neural" ? modeRaw : base.mode;
  const devRaw = typeof src.virtcamDevice === "string" ? src.virtcamDevice.trim() : "";
  const virtcamDevice = devRaw && devRaw.length <= 128 && !/[\r\n\0]/.test(devRaw)
    ? devRaw
    : base.virtcamDevice;
  const calRaw = src.calibrationOffset && typeof src.calibrationOffset === "object" && !Array.isArray(src.calibrationOffset)
    ? (src.calibrationOffset as Record<string, unknown>)
    : null;
  return {
    enabled: typeof src.enabled === "boolean" ? src.enabled : base.enabled,
    standbyEnabled: typeof src.standbyEnabled === "boolean" ? src.standbyEnabled : base.standbyEnabled,
    autoSyncLiveInterview:
      typeof src.autoSyncLiveInterview === "boolean"
        ? src.autoSyncLiveInterview
        : base.autoSyncLiveInterview,
    cameraIndex: Math.trunc(clamp(src.cameraIndex, 0, 64, base.cameraIndex)),
    virtcamDevice,
    preset,
    mode,
    strength: clamp(src.strength, 0, 1, base.strength),
    amplification: clamp(src.amplification, 1, 5, base.amplification),
    attentionOffset: clamp(src.attentionOffset, -0.5, 0.5, base.attentionOffset),
    adaptiveNeural: typeof src.adaptiveNeural === "boolean" ? src.adaptiveNeural : base.adaptiveNeural,
    neuralInterval: Math.trunc(clamp(src.neuralInterval, 1, 8, base.neuralInterval)),
    calibrationOffset: {
      yaw: clamp(calRaw?.yaw, -0.5, 0.5, base.calibrationOffset.yaw),
      pitch: clamp(calRaw?.pitch, -0.5, 0.5, base.calibrationOffset.pitch),
    },
  };
}
