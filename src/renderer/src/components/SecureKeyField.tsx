import { useEffect, useId, useState } from "react";
import { getApiKeyPrefixHint, sanitizeErrorText, validateApiKey } from "@shared/feedback";
import type { ApiKeyProvider, RendererSettings } from "@shared/types";
import { feedback } from "../lib/feedbackService";
import {
  AlertCircle,
  CheckCircle2,
  ExternalLink,
  Eye,
  EyeOff,
  ICON_STROKE,
  Loader2,
  ShieldCheck,
} from "./icons";
import { Button, Dialog, FOCUS_RING, FieldMessage, Input } from "./ui";

export interface SecureKeyVerifyResult {
  ok: boolean;
  message: string;
  latencyMs?: number;
}

export function SecureKeyField({
  provider,
  label,
  description,
  keyUrl,
  keyUrlLabel,
  status,
  keyStorageEncrypted,
  freeTierBadge,
  verifyLabel = "Verify key",
  verifyDisabledReason,
  onVerify,
  onSaved,
}: {
  provider: ApiKeyProvider;
  label: string;
  description: string;
  keyUrl?: string;
  keyUrlLabel?: string;
  status: { configured: boolean; hint: string };
  keyStorageEncrypted?: boolean;
  freeTierBadge?: string;
  verifyLabel?: string;
  verifyDisabledReason?: string;
  onVerify?: (updatedSettings?: RendererSettings) => Promise<SecureKeyVerifyResult>;
  onSaved: (s: RendererSettings) => void;
}): JSX.Element {
  const errId = useId();
  const [draft, setDraft] = useState("");
  const [showDraft, setShowDraft] = useState(false);
  const [editing, setEditing] = useState(!status.configured);
  const [saving, setSaving] = useState(false);
  const [fieldError, setFieldError] = useState<string | null>(null);
  const [confirmDisconnectOpen, setConfirmDisconnectOpen] = useState(false);
  const [verification, setVerification] = useState<{
    status: "idle" | "verifying" | "verified" | "failed";
    message?: string;
    latencyMs?: number;
  }>({ status: "idle" });

  useEffect(() => {
    setEditing(!status.configured);
    setDraft("");
    setShowDraft(false);
    setFieldError(null);
    setVerification({ status: "idle" });
  }, [provider, status.configured]);

  const canAutoVerify = Boolean(onVerify && !verifyDisabledReason);
  const draftTrimmed = draft.trim();
  const liveFormatError = draftTrimmed.length >= 4 ? validateApiKey(provider, draftTrimmed) : null;
  const draftFormatValid = draftTrimmed.length >= 12 && liveFormatError === null;

  const runVerification = async (updatedSettings?: RendererSettings): Promise<void> => {
    if (!onVerify || verifyDisabledReason) return;
    setVerification({ status: "verifying" });
    try {
      const res = await onVerify(updatedSettings);
      if (res.ok) {
        setVerification({
          status: "verified",
          message: res.message,
          latencyMs: res.latencyMs,
        });
      } else {
        setVerification({
          status: "failed",
          message: res.message,
          latencyMs: res.latencyMs,
        });
      }
    } catch (err) {
      setVerification({
        status: "failed",
        message:
          sanitizeErrorText(err) ||
          `Could not verify ${label} API key. Check your key and network connection.`,
      });
    }
  };

  const save = async (): Promise<void> => {
    const validationError = validateApiKey(provider, draft);
    if (validationError) {
      setFieldError(validationError);
      return;
    }
    setFieldError(null);
    setSaving(true);
    try {
      const next = await window.eave.settings.setApiKey(provider, draft.trim());
      onSaved(next);
      setDraft("");
      setShowDraft(false);
      setEditing(false);
      feedback.resolveBannersByPrefix("ai:");
      if (canAutoVerify) {
        await runVerification(next);
      } else {
        feedback.success(`${label} API key saved`, `key:saved:${provider}`);
      }
    } catch (err) {
      setFieldError(
        sanitizeErrorText(err) ||
          "Eave couldn't save this API key to storage. Check disk permissions and try again.",
      );
    } finally {
      setSaving(false);
    }
  };

  const disconnect = async (): Promise<void> => {
    setSaving(true);
    try {
      const next = await window.eave.settings.setApiKey(provider, "");
      onSaved(next);
      setDraft("");
      setShowDraft(false);
      setFieldError(null);
      setVerification({ status: "idle" });
      setEditing(true);
      setConfirmDisconnectOpen(false);
      feedback.info(`${label} disconnected`, `key:removed:${provider}`);
    } catch (err) {
      setConfirmDisconnectOpen(false);
      feedback.error(
        sanitizeErrorText(err) || `Couldn't remove ${label} API key. Try again.`,
        "settings:save-failed",
      );
    } finally {
      setSaving(false);
    }
  };

  const statusPill = (() => {
    if (verification.status === "verifying") {
      return (
        <span
          data-testid={`api-key-status-${provider}`}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-accent-tint px-2.5 py-0.5 font-caption2 font-medium text-accent-text"
        >
          <Loader2 size={11} className="animate-spin" aria-hidden="true" />
          <span>Checking…</span>
        </span>
      );
    }
    if (verification.status === "verified") {
      return (
        <span
          data-testid={`api-key-status-${provider}`}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-state-success-soft px-2.5 py-0.5 font-caption2 font-medium text-state-success"
        >
          <CheckCircle2 size={11} strokeWidth={ICON_STROKE} aria-hidden="true" />
          <span>
            Verified{typeof verification.latencyMs === "number" ? ` · ${verification.latencyMs} ms` : ""}
          </span>
        </span>
      );
    }
    if (verification.status === "failed") {
      return (
        <span
          data-testid={`api-key-status-${provider}`}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-state-error-soft px-2.5 py-0.5 font-caption2 font-medium text-state-error"
        >
          <AlertCircle size={11} strokeWidth={ICON_STROKE} aria-hidden="true" />
          <span>Key rejected</span>
        </span>
      );
    }
    if (status.configured) {
      return (
        <span
          data-testid={`api-key-status-${provider}`}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-bg-elevated px-2.5 py-0.5 font-caption2 font-medium font-mono text-ink-secondary"
        >
          <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-state-success" aria-hidden="true" />
          <span>Saved {status.hint}</span>
        </span>
      );
    }
    return (
      <span
        data-testid={`api-key-status-${provider}`}
        className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-bg-elevated px-2.5 py-0.5 font-caption2 font-medium text-ink-muted"
      >
        <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-ink-muted" aria-hidden="true" />
        <span>Not set</span>
      </span>
    );
  })();

  return (
    <div className="rounded-xl border border-line bg-bg-surface p-4 shadow-surface">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-body-strong font-medium text-ink-primary">{label} API key</span>
            {freeTierBadge && (
              <span className="rounded-full bg-bg-elevated px-2 py-0.5 font-caption2 font-medium text-ink-secondary">
                {freeTierBadge}
              </span>
            )}
            {keyUrl && keyUrlLabel && (
              <button
                type="button"
                onClick={() => window.eave.app.openExternal(keyUrl)}
                className={`inline-flex items-center gap-1 rounded-full border border-accent-border bg-accent-tint/60 px-2.5 py-0.5 font-caption2 font-medium text-accent-text transition-colors hover:bg-accent-tint ${FOCUS_RING}`}
              >
                <span>Get key · {keyUrlLabel}</span>
                <ExternalLink size={10.5} strokeWidth={ICON_STROKE} aria-hidden="true" />
              </button>
            )}
          </div>
          <div className="mt-1 font-caption2 text-ink-muted">{description}</div>
        </div>
        {statusPill}
      </div>

      {editing ? (
        <div>
          <div className="flex flex-wrap gap-2 sm:flex-nowrap">
            <div className="relative min-w-[200px] flex-1">
              <Input
                name={`api-key-${provider}`}
                type={showDraft ? "text" : "password"}
                autoComplete="off"
                spellCheck={false}
                error={Boolean(fieldError || (liveFormatError && draftTrimmed.length >= 4))}
                aria-label={`${label} API key`}
                aria-describedby={fieldError || liveFormatError ? errId : undefined}
                className="pr-10 font-mono text-[12.5px]"
                value={draft}
                placeholder={getApiKeyPrefixHint(provider)}
                onChange={(e) => {
                  const next = e.target.value;
                  setDraft(next);
                  if (fieldError) {
                    setFieldError(validateApiKey(provider, next));
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void save();
                }}
              />
              <button
                type="button"
                onClick={() => setShowDraft((v) => !v)}
                className={`absolute right-1.5 top-1/2 grid h-7 w-7 -translate-y-1/2 place-items-center rounded-md text-ink-muted transition-colors hover:bg-bg-hover hover:text-ink-primary ${FOCUS_RING}`}
                aria-label={showDraft ? "Hide API key" : "Show API key"}
                title={showDraft ? "Hide API key" : "Show API key"}
              >
                {showDraft ? (
                  <EyeOff size={14} strokeWidth={ICON_STROKE} />
                ) : (
                  <Eye size={14} strokeWidth={ICON_STROKE} />
                )}
              </button>
            </div>
            <Button
              variant="primary"
              size="lg"
              loading={saving || verification.status === "verifying"}
              disabled={!draftTrimmed}
              onClick={() => void save()}
            >
              {canAutoVerify ? "Save & verify" : "Save key"}
            </Button>
            {status.configured && (
              <Button
                variant="ghost"
                size="lg"
                onClick={() => {
                  setDraft("");
                  setShowDraft(false);
                  setFieldError(null);
                  setEditing(false);
                }}
              >
                Cancel
              </Button>
            )}
          </div>
          {fieldError ? (
            <FieldMessage id={errId} tone="error" message={fieldError} />
          ) : liveFormatError ? (
            <FieldMessage id={errId} tone="warning" message={liveFormatError} />
          ) : draftFormatValid ? (
            <p className="mt-1.5 inline-flex items-center gap-1 font-caption2 text-state-success">
              <ShieldCheck size={12} strokeWidth={ICON_STROKE} aria-hidden="true" />
              <span>
                Key format looks valid{canAutoVerify ? " — Eave will test it live on save." : "."}
              </span>
            </p>
          ) : null}
        </div>
      ) : (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-caption2 text-ink-muted">
              {verifyDisabledReason
                ? verifyDisabledReason
                : verification.status === "verified"
                  ? "Ready for live transcription & responses."
                  : keyStorageEncrypted === false
                    ? "Stored locally on this device."
                    : "Encrypted with your OS keychain."}
            </span>
            <div className="flex items-center gap-1.5">
              {onVerify && (
                <Button
                  variant="secondary"
                  size="sm"
                  loading={verification.status === "verifying"}
                  disabled={Boolean(verifyDisabledReason) || saving}
                  onClick={() => void runVerification()}
                >
                  {verifyLabel}
                </Button>
              )}
              <Button variant="secondary" size="sm" onClick={() => setEditing(true)}>
                Replace
              </Button>
              <Button
                variant="ghost"
                size="sm"
                disabled={saving}
                onClick={() => setConfirmDisconnectOpen(true)}
                className="text-state-error hover:bg-state-error-soft hover:text-state-error"
              >
                Disconnect
              </Button>
            </div>
          </div>

          {verification.status === "verified" && verification.message && (
            <div
              data-testid={`api-key-verify-result-${provider}`}
              className="flex items-start gap-2 rounded-lg border border-state-success/25 bg-state-success-soft px-3 py-2 font-caption2 text-state-success"
            >
              <CheckCircle2 size={13} strokeWidth={ICON_STROKE} className="mt-0.5 shrink-0" aria-hidden="true" />
              <span className="leading-snug">{verification.message}</span>
            </div>
          )}

          {verification.status === "failed" && verification.message && (
            <div
              data-testid={`api-key-verify-result-${provider}`}
              className="flex items-start gap-2 rounded-lg border border-state-error-border bg-state-error-soft px-3 py-2 font-caption2 text-state-error"
            >
              <AlertCircle size={13} strokeWidth={ICON_STROKE} className="mt-0.5 shrink-0" aria-hidden="true" />
              <span className="leading-snug">{verification.message}</span>
            </div>
          )}
        </div>
      )}

      <Dialog
        open={confirmDisconnectOpen}
        onClose={() => setConfirmDisconnectOpen(false)}
        title={`Disconnect ${label}?`}
        description={
          keyStorageEncrypted === false
            ? `This removes your saved ${label} API key from local settings storage. Eave will not be able to use ${label} until you enter a key again.`
            : `This removes your saved ${label} API key from encrypted local storage. Eave will not be able to use ${label} until you enter a key again.`
        }
        footer={
          <>
            <Button
              data-dialog-safe="true"
              variant="ghost"
              size="sm"
              onClick={() => setConfirmDisconnectOpen(false)}
            >
              Cancel
            </Button>
            <Button
              variant="destructive"
              size="sm"
              loading={saving}
              onClick={() => void disconnect()}
            >
              Disconnect
            </Button>
          </>
        }
      />
    </div>
  );
}
