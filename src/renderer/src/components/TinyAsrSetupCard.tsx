import { useCallback, useEffect, useMemo, useState } from "react";
import type {
  TinyAsrInstallProgress,
  TinyAsrStatus,
} from "@shared/tinyAsrModels";
import type { RendererSettings } from "@shared/types";
import { feedback } from "../lib/feedbackService";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ICON_STROKE,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
} from "./icons";
import { Button, Input, Notice, Select, Spinner } from "./ui";

interface Props {
  settings: RendererSettings;
  onSettingsUpdated?: (next: RendererSettings) => void;
  onStatusChange?: (status: TinyAsrStatus) => void;
  compact?: boolean;
}

function formatMb(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB";
  return `${Math.max(1, Math.round(bytes / (1024 * 1024)))} MB`;
}

export function TinyAsrSetupCard({
  settings,
  onSettingsUpdated,
  onStatusChange,
  compact = false,
}: Props): JSX.Element {
  const [status, setStatus] = useState<TinyAsrStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [installingLang, setInstallingLang] = useState<string | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [deletingFile, setDeletingFile] = useState<string | null>(null);
  const [progress, setProgress] = useState<TinyAsrInstallProgress | null>(null);
  const [filter, setFilter] = useState("");
  const [error, setError] = useState<string | null>(null);

  const refreshStatus = useCallback(
    async (forceManifest = false): Promise<void> => {
      if (!window.eave?.tinyasr?.getStatus) {
        setLoading(false);
        return;
      }
      try {
        if (forceManifest) {
          setRefreshing(true);
          const next = await window.eave.tinyasr.refreshManifest(true);
          setStatus(next);
          onStatusChange?.(next);
        } else {
          const next = await window.eave.tinyasr.getStatus();
          setStatus(next);
          onStatusChange?.(next);
        }
      } catch {
        // Ignore transient status fetch failure.
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [onStatusChange],
  );

  useEffect(() => {
    void refreshStatus(false);
  }, [refreshStatus]);

  useEffect(() => {
    const off = window.eave?.tinyasr?.onProgress?.((p) => {
      setProgress(p);
      if (p.state === "ready" || p.state === "cancelled" || p.state === "error") {
        setInstallingLang(null);
        void refreshStatus(false);
      }
    });
    return () => {
      off?.();
    };
  }, [refreshStatus]);

  const filteredLanguages = useMemo(() => {
    const rows = status?.languages ?? [];
    const q = filter.trim().toLowerCase();
    const visible = q
      ? rows.filter(
          (r) =>
            r.label.toLowerCase().includes(q) ||
            r.baseCode.toLowerCase().includes(q) ||
            r.sharedLanguages.some((s) => s.toLowerCase().includes(q)),
        )
      : compact
        ? rows.slice(0, 6)
        : rows;
    return visible;
  }, [status?.languages, filter, compact]);

  const handleInstall = async (langCode: string): Promise<void> => {
    if (!window.eave?.tinyasr?.install || installingLang) return;
    setError(null);
    setInstallingLang(langCode);
    setProgress({
      state: "downloading",
      progressPct: 3,
      downloadedBytes: 0,
      totalBytes: 0,
      message: `Preparing TinyASR ${langCode} model pack...`,
    });
    try {
      const res = await window.eave.tinyasr.install(langCode);
      setStatus(res.status);
      onStatusChange?.(res.status);
      if (res.ok) {
        feedback.success(`TinyASR ${langCode} pack ready offline`, "tinyasr:installed");
      } else if (!res.cancelled && res.error) {
        setError(res.error);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not download TinyASR pack.");
    } finally {
      setInstallingLang(null);
    }
  };

  const handleVerify = async (): Promise<void> => {
    if (!window.eave?.tinyasr?.verify || verifying) return;
    setError(null);
    setVerifying(true);
    try {
      const res = await window.eave.tinyasr.verify();
      setStatus(res.status);
      onStatusChange?.(res.status);
      if (res.ok) {
        feedback.success(
          `TinyASR verified offline (${res.smokeLatencyMs ? `${res.smokeLatencyMs} ms` : "ok"})`,
          "tinyasr:verified",
        );
      } else if (res.error) {
        setError(res.error);
      }
    } finally {
      setVerifying(false);
    }
  };

  const handleDeletePack = async (fileName: string): Promise<void> => {
    if (!window.eave?.tinyasr?.deletePack || deletingFile) return;
    setDeletingFile(fileName);
    setError(null);
    try {
      const res = await window.eave.tinyasr.deletePack(fileName);
      setStatus(res.status);
      onStatusChange?.(res.status);
      feedback.info(`Removed ${fileName}`, "tinyasr:deleted");
    } finally {
      setDeletingFile(null);
    }
  };

  const handleVariantChange = async (baseCode: string, variantCode: string): Promise<void> => {
    try {
      const next = await window.eave.settings.set({
        stt: {
          tinyasrVariants: {
            ...(settings.stt.tinyasrVariants ?? {}),
            [baseCode]: variantCode,
          },
        },
      });
      onSettingsUpdated?.(next);
    } catch {
      // Non-blocking variant update.
    }
  };

  const isReady = status?.state === "ready";
  const runtimeMissing = status !== null && !status.runtimeAvailable;

  return (
    <div
      data-testid="tinyasr-setup-card"
      className="rounded-xl border border-line-subtle bg-bg-surface p-3.5 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-0.5 min-w-0 flex-1">
          <div className="flex items-center gap-2 font-body-strong text-ink-primary">
            {loading ? (
              <Spinner size={14} />
            ) : isReady ? (
              <CheckCircle2 size={15} className="text-state-success shrink-0" />
            ) : (
              <AlertTriangle size={15} className="text-state-warning shrink-0" />
            )}
            <span>TinyASR On-Device Speech Recognition</span>
            {status && (
              <span className="rounded bg-bg-elevated px-1.5 py-0.5 font-caption2 font-mono text-ink-muted">
                v{status.runtimeVersion}
              </span>
            )}
          </div>
          <p className="font-caption1 text-ink-secondary">
            {status?.detail || "Checking TinyASR runtime and installed language packs…"}
          </p>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <Button
            size="xs"
            variant="ghost"
            disabled={refreshing || Boolean(installingLang)}
            onClick={() => void refreshStatus(true)}
          >
            <RefreshCw size={12} strokeWidth={ICON_STROKE} className={refreshing ? "animate-spin" : ""} />
            <span>Refresh</span>
          </Button>
          {isReady && (
            <Button
              size="xs"
              variant="secondary"
              loading={verifying}
              disabled={Boolean(installingLang)}
              onClick={() => void handleVerify()}
            >
              <ShieldCheck size={12} strokeWidth={ICON_STROKE} />
              <span>Verify offline</span>
            </Button>
          )}
        </div>
      </div>

      {runtimeMissing && (
        <Notice
          tone="warning"
          compact
          title="Native sidecar not built yet"
          message="Run `npm run build:tinyasr` in the repository to compile the lightweight Rust TinyASR binary, or pick Local Whisper / a cloud provider."
        />
      )}

      {status && status.lastDetectedLanguage && (
        <div className="flex flex-wrap items-center gap-2 font-caption2 text-ink-muted">
          <span>
            Last detected language:{" "}
            <strong className="text-ink-primary">{status.lastDetectedLanguage}</strong>
          </span>
          <span>·</span>
          <span>
            Helpers:{" "}
            {status.helpersInstalled.vad ? "VAD ✓" : "VAD —"} ·{" "}
            {status.helpersInstalled.lid ? "LID ✓" : "LID —"} ·{" "}
            {status.helpersInstalled.para ? "Paragraphs ✓" : "Paragraphs —"}
          </span>
        </div>
      )}

      {installingLang && progress && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 font-caption2 text-ink-secondary">
            <span className="truncate">{progress.message}</span>
            <span className="tabular-nums shrink-0">{progress.progressPct}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-bg-subtle">
            <div
              className="h-full bg-accent transition-all duration-200"
              style={{ width: `${Math.max(4, Math.min(100, progress.progressPct))}%` }}
            />
          </div>
          <div className="flex justify-end">
            <Button
              size="xs"
              variant="ghost"
              onClick={() => window.eave?.tinyasr?.cancelInstall?.()}
            >
              Cancel download
            </Button>
          </div>
        </div>
      )}

      {error && <Notice tone="error" compact message={error} />}

      {!compact && (
        <div className="relative">
          <Search
            size={14}
            strokeWidth={ICON_STROKE}
            className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-ink-muted z-10"
          />
          <Input
            aria-label="Filter TinyASR languages"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter languages (e.g. English, French, Spanish)…"
            className="!pl-9"
          />
        </div>
      )}

      <div className="max-h-60 overflow-y-auto rounded-lg border border-line-subtle bg-bg-app divide-y divide-line-subtle">
        {filteredLanguages.map((row) => {
          const isThisInstalling = installingLang === row.selectedCode;
          return (
            <div
              key={row.baseCode}
              data-testid={`tinyasr-lang-${row.baseCode}`}
              className="flex flex-wrap items-center justify-between gap-2 px-3 py-2"
            >
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="flex items-center gap-2">
                  <span className="font-caption1 font-medium text-ink-primary">{row.label}</span>
                  <span className="font-caption2 text-ink-muted font-mono">{row.selectedCode}</span>
                  {row.installed && (
                    <span className="rounded-full bg-state-success-soft px-2 py-0.5 font-caption2 text-state-success">
                      {row.updateAvailable ? "Update ready" : "Installed"}
                    </span>
                  )}
                </div>
                <div className="font-caption2 text-ink-muted">
                  Pack: {row.packFileName} (v{row.packVersion}) ·{" "}
                  {row.installed ? formatMb(row.installedBytes) : `~${row.approxMb} MB`}
                  {row.sharedLanguages.length > 1
                    ? ` · includes ${row.sharedLanguages.join(", ")}`
                    : ""}
                </div>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                {row.variants.length > 1 && (
                  <Select
                    aria-label={`${row.label} variant`}
                    value={row.selectedCode}
                    onChange={(e) => void handleVariantChange(row.baseCode, e.target.value)}
                    options={row.variants.map((v): [string, string] => [v.code, v.label])}
                  />
                )}
                {!row.installed || row.updateAvailable ? (
                  <Button
                    size="xs"
                    variant={row.baseCode === "en" ? "primary" : "secondary"}
                    disabled={runtimeMissing || Boolean(installingLang)}
                    loading={isThisInstalling}
                    onClick={() => void handleInstall(row.selectedCode)}
                  >
                    <Download size={12} strokeWidth={ICON_STROKE} />
                    <span>{row.updateAvailable ? "Update" : `Install`}</span>
                  </Button>
                ) : (
                  <Button
                    size="xs"
                    variant="ghost"
                    disabled={Boolean(deletingFile)}
                    onClick={() => void handleDeletePack(row.packFileName)}
                  >
                    <Trash2 size={12} strokeWidth={ICON_STROKE} />
                  </Button>
                )}
              </div>
            </div>
          );
        })}
        {filteredLanguages.length === 0 && (
          <div className="px-3 py-4 text-center font-caption1 text-ink-muted">
            No matching languages in the official TinyASR v{status?.runtimeVersion ?? 10} catalog.
          </div>
        )}
      </div>

      <p className="font-caption2 text-ink-muted">
        Downloads fetch only the selected language pack plus lightweight helpers (Silero VAD,
        TinyLID, TinyPar) from Hugging Face. Swahili is not currently included in the official
        TinyASR v10 manifest.
      </p>
    </div>
  );
}
