/**
 * Shared TinyASR manifest resolver, language catalog builder, TinyLID confidence policy,
 * streaming event reducer, and IPC contract types.
 *
 * Official manifest: https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models.json
 * Official engine:   https://github.com/dkaraush/tinyasr (Apache-2.0, version 10)
 *
 * NOTE: Swahili (`sw`) is NOT present in the official TinyASR v10 manifest and is intentionally
 * NOT advertised here.
 */

export const TINYASR_MANIFEST_URL =
  "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models.json";
export const TINYASR_LIBRARY_VERSION = 10;
export const TINYASR_HELPER_CODES = ["silero-vad", "tinylid", "tinypar"] as const;
export type TinyAsrHelperCode = (typeof TINYASR_HELPER_CODES)[number];

export interface TinyAsrManifestEntry {
  languages: string[];
  model: string;
  version: number;
}

/**
 * Bundled fallback snapshot of the official TinyASR v10 `models.json` (used only when offline
 * and no cached manifest exists yet on disk). Never includes Swahili.
 */
export const TINYASR_FALLBACK_MANIFEST: readonly TinyAsrManifestEntry[] = [
  { languages: ["tinylid"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tinylid.bin.gz", version: 10 },
  { languages: ["tinypar"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tinypar.tpar.gz", version: 10 },
  { languages: ["silero-vad"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz", version: 10 },
  { languages: ["en", "ru", "uk"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz", version: 10 },
  { languages: ["es", "it", "pt"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz", version: 10 },
  { languages: ["fr", "de"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/fr-de.tzf.gz", version: 10 },
  { languages: ["pl", "cs", "sk"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/pl-cs-sk.tzf.gz", version: 10 },
  { languages: ["nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/nl-sv-no-da-is-af.tzf.gz", version: 10 },
  { languages: ["ro", "sq"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ro-sq.tzf.gz", version: 10 },
  { languages: ["hu", "fi", "et"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/hu-fi-et.tzf.gz", version: 10 },
  { languages: ["el"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/el.tzf.gz", version: 10 },
  { languages: ["bg", "sr", "sr-Latn", "hr", "bs", "sl", "mk"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/bg-sr-hr-bs-sl-mk.tzf.gz", version: 10 },
  { languages: ["be"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/be.tzf.gz", version: 10 },
  { languages: ["lt", "lv"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/lt-lv.tzf.gz", version: 10 },
  { languages: ["hi", "hi-Deva", "mr", "mr-Deva", "ur"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/hi-mr-ur.tzf.gz", version: 10 },
  { languages: ["bn"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/bn.tzf.gz", version: 10 },
  { languages: ["gu", "pa", "si", "or", "as"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/gu-bn-pa-si-or-as.tzf.gz", version: 10 },
  { languages: ["ta", "te", "kn", "ml"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ta-te-kn-ml.tzf.gz", version: 10 },
  { languages: ["zh-Hans", "zh-Hant"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/zh.tzf.gz", version: 10 },
  { languages: ["ja", "ja-Hira", "ja-Kana"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ja.tzf.gz", version: 10 },
  { languages: ["yue"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/yue.tzf.gz", version: 10 },
  { languages: ["ko"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ko.tzf.gz", version: 10 },
  { languages: ["ar", "ar-EG", "ar-Levantine", "ar-Gulf", "ar-IQ", "ar-MA", "ar-DZ", "ar-TN", "ar-LY", "ar-SD", "ar-YE", "ar-MR"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ar.tzf.gz", version: 10 },
  { languages: ["fa"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/fa.tzf.gz", version: 10 },
  { languages: ["am"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/am.tzf.gz", version: 10 },
  { languages: ["ku-Kurmanji", "ku-Sorani"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ku.tzf.gz", version: 10 },
  { languages: ["he"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/he.tzf.gz", version: 10 },
  { languages: ["id", "ms"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/id-ms.tzf.gz", version: 10 },
  { languages: ["vi"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/vi.tzf.gz", version: 10 },
  { languages: ["th", "lo"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/th-lo.tzf.gz", version: 10 },
  { languages: ["my"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/my.tzf.gz", version: 10 },
  { languages: ["km"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-km.tzf.gz", version: 10 },
  { languages: ["tr", "az"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tr-az.tzf.gz", version: 10 },
  { languages: ["uz-Latn", "uz-Latin-Russian", "uz-Cyrl"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/uz.tzf.gz", version: 10 },
  { languages: ["kk", "ky"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/kk-ky.tzf.gz", version: 10 },
  { languages: ["tg"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tg.tzf.gz", version: 10 },
  { languages: ["tk"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tk.tzf.gz", version: 10 },
  { languages: ["mn"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/mn.tzf.gz", version: 10 },
  { languages: ["tt", "ba"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tt-ba.tzf.gz", version: 10 },
  { languages: ["ka", "hy"], model: "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/ka-hy.tzf.gz", version: 10 },
];

const HELPER_SET = new Set<string>(TINYASR_HELPER_CODES);

/** Human-readable base language names for common TinyASR codes (fallback: Intl.DisplayNames). */
const LANGUAGE_DISPLAY_NAMES: Record<string, string> = {
  en: "English",
  ru: "Russian",
  uk: "Ukrainian",
  es: "Spanish",
  it: "Italian",
  pt: "Portuguese",
  fr: "French",
  de: "German",
  pl: "Polish",
  cs: "Czech",
  sk: "Slovak",
  nl: "Dutch",
  sv: "Swedish",
  no: "Norwegian",
  da: "Danish",
  is: "Icelandic",
  af: "Afrikaans",
  ro: "Romanian",
  sq: "Albanian",
  hu: "Hungarian",
  fi: "Finnish",
  et: "Estonian",
  el: "Greek",
  bg: "Bulgarian",
  sr: "Serbian",
  hr: "Croatian",
  bs: "Bosnian",
  sl: "Slovenian",
  mk: "Macedonian",
  be: "Belarusian",
  lt: "Lithuanian",
  lv: "Latvian",
  hi: "Hindi",
  mr: "Marathi",
  ur: "Urdu",
  bn: "Bengali",
  gu: "Gujarati",
  pa: "Punjabi",
  si: "Sinhala",
  or: "Odia",
  as: "Assamese",
  ta: "Tamil",
  te: "Telugu",
  kn: "Kannada",
  ml: "Malayalam",
  zh: "Chinese",
  ja: "Japanese",
  yue: "Cantonese",
  ko: "Korean",
  ar: "Arabic",
  fa: "Persian",
  am: "Amharic",
  ku: "Kurdish",
  he: "Hebrew",
  id: "Indonesian",
  ms: "Malay",
  vi: "Vietnamese",
  th: "Thai",
  lo: "Lao",
  my: "Burmese",
  km: "Khmer",
  tr: "Turkish",
  az: "Azerbaijani",
  uz: "Uzbek",
  kk: "Kazakh",
  ky: "Kyrgyz",
  tg: "Tajik",
  tk: "Turkmen",
  mn: "Mongolian",
  tt: "Tatar",
  ba: "Bashkir",
  ka: "Georgian",
  hy: "Armenian",
};

const VARIANT_LABELS: Record<string, string> = {
  "uz-Latin-Russian": "Latin, Russian",
  "zh-Hans": "Simplified",
  "zh-Hant": "Traditional",
  "sr-Latn": "Latin",
  "no-Bokmål": "Bokmål",
  "no-Nynorsk": "Nynorsk",
  "hi-Deva": "Devanagari",
  "mr-Deva": "Devanagari",
  "ja-Hira": "Hiragana",
  "ja-Kana": "Katakana",
  "ku-Kurmanji": "Kurmanji",
  "ku-Sorani": "Sorani",
  "uz-Latn": "Latin",
  "uz-Cyrl": "Cyrillic",
  "ar-EG": "Egypt",
  "ar-Levantine": "Levantine",
  "ar-Gulf": "Gulf",
  "ar-IQ": "Iraq",
  "ar-MA": "Morocco",
  "ar-DZ": "Algeria",
  "ar-TN": "Tunisia",
  "ar-LY": "Libya",
  "ar-SD": "Sudan",
  "ar-YE": "Yemen",
  "ar-MR": "Mauritania",
};

/** Normalize TinyASR language code for comparison (lowercase, `_` treated as `-`). */
export function normalizeTinyAsrCode(code: string): string {
  return code.trim().toLowerCase().replace(/_/g, "-");
}

/** Extract the base language tag (substring before first `-` or `_`). */
export function getTinyAsrBaseCode(code: string): string {
  const norm = normalizeTinyAsrCode(code);
  const idx = norm.indexOf("-");
  return idx === -1 ? norm : norm.slice(0, idx);
}

/** Extract the unpacked filename from a TinyASR `.gz` download URL. */
export function getTinyAsrUnpackedFileName(modelUrl: string): string {
  try {
    const pathname = new URL(modelUrl).pathname;
    const base = pathname.split("/").pop() || "model.tzf";
    return base.endsWith(".gz") ? base.slice(0, -3) : base;
  } catch {
    const parts = modelUrl.split("/");
    const base = parts[parts.length - 1] || "model.tzf";
    return base.endsWith(".gz") ? base.slice(0, -3) : base;
  }
}

export function getTinyAsrLanguageLabel(code: string): string {
  const base = getTinyAsrBaseCode(code);
  if (LANGUAGE_DISPLAY_NAMES[base]) return LANGUAGE_DISPLAY_NAMES[base];
  try {
    const dn = new Intl.DisplayNames(["en"], { type: "language" });
    return dn.of(base) || base.toUpperCase();
  } catch {
    return base.toUpperCase();
  }
}

export function getTinyAsrVariantLabel(code: string): string {
  if (VARIANT_LABELS[code]) return VARIANT_LABELS[code];
  const idx = code.search(/[-_]/);
  return idx === -1 ? "Default" : code.slice(idx + 1);
}

/**
 * Resolves the official `models.json` manifest using the exact rule from INTEGRATION.md:
 *   - For EACH language/helper code, pick the entry with the highest `version <= libVersion`.
 *   - Completely ignore entries with `version > libVersion`.
 *   - On equal `version`, the first entry in file order wins.
 *   - Comparison is case-insensitive with `_` equal to `-`.
 *
 * Returns a map from normalized code -> { canonicalCode, entry }.
 */
export function resolveTinyAsrManifest(
  entries: readonly TinyAsrManifestEntry[],
  libVersion: number = TINYASR_LIBRARY_VERSION,
): Map<string, { canonicalCode: string; entry: TinyAsrManifestEntry }> {
  const best = new Map<string, { canonicalCode: string; entry: TinyAsrManifestEntry }>();
  for (const entry of entries) {
    if (
      !entry ||
      typeof entry.version !== "number" ||
      !Number.isFinite(entry.version) ||
      entry.version > libVersion ||
      typeof entry.model !== "string" ||
      !entry.model.trim() ||
      !Array.isArray(entry.languages)
    ) {
      continue;
    }
    for (const rawCode of entry.languages) {
      if (typeof rawCode !== "string" || !rawCode.trim()) continue;
      const norm = normalizeTinyAsrCode(rawCode);
      const current = best.get(norm);
      if (!current || entry.version > current.entry.version) {
        best.set(norm, { canonicalCode: rawCode.trim(), entry });
      }
    }
  }
  return best;
}

export interface TinyAsrInstalledPack {
  fileName: string;
  url: string;
  version: number;
  bytes: number;
  installedAt: number;
  sha256?: string;
}

export interface TinyAsrLanguageRow {
  baseCode: string;
  label: string;
  selectedCode: string;
  variants: Array<{ code: string; label: string }>;
  packFileName: string;
  packUrl: string;
  packVersion: number;
  sharedLanguages: string[];
  approxMb: number;
  installed: boolean;
  updateAvailable: boolean;
  installedBytes: number;
  installedVersion: number | null;
}

const PRIORITY_BASES = ["en", "es", "fr", "de", "pt", "it", "ar", "hi", "zh", "ja", "ko", "ru"];

/**
 * Groups resolved manifest entries into one UI row per base language (skipping helper models),
 * tracking shared pack installation state so downloading `en` also marks `ru` and `uk` installed.
 */
export function buildTinyAsrLanguageCatalog(
  resolved: Map<string, { canonicalCode: string; entry: TinyAsrManifestEntry }>,
  installedPacks: Record<string, TinyAsrInstalledPack> = {},
  savedVariants: Record<string, string> = {},
): TinyAsrLanguageRow[] {
  const byBase = new Map<
    string,
    {
      variants: Array<{ code: string; label: string; entry: TinyAsrManifestEntry }>;
    }
  >();

  for (const [normCode, { canonicalCode, entry }] of resolved.entries()) {
    if (HELPER_SET.has(normCode)) continue;
    const baseCode = getTinyAsrBaseCode(canonicalCode);
    const group = byBase.get(baseCode) ?? { variants: [] };
    if (!group.variants.some((v) => normalizeTinyAsrCode(v.code) === normCode)) {
      group.variants.push({
        code: canonicalCode,
        label: getTinyAsrVariantLabel(canonicalCode),
        entry,
      });
    }
    byBase.set(baseCode, group);
  }

  const rows: TinyAsrLanguageRow[] = [];
  for (const [baseCode, group] of byBase.entries()) {
    const saved = savedVariants[baseCode];
    const selectedVariant =
      (saved
        ? group.variants.find((v) => normalizeTinyAsrCode(v.code) === normalizeTinyAsrCode(saved))
        : undefined) ?? group.variants[0];
    if (!selectedVariant) continue;
    const entry = selectedVariant.entry;
    const packFileName = getTinyAsrUnpackedFileName(entry.model);
    const inst = installedPacks[packFileName];
    const installed = Boolean(inst && inst.version <= TINYASR_LIBRARY_VERSION);
    const updateAvailable = Boolean(inst && inst.url !== entry.model);
    const approxMb = packFileName.endsWith(".tzf") ? 34 : 2;
    rows.push({
      baseCode,
      label: getTinyAsrLanguageLabel(baseCode),
      selectedCode: selectedVariant.code,
      variants: group.variants.map((v) => ({ code: v.code, label: v.label })),
      packFileName,
      packUrl: entry.model,
      packVersion: entry.version,
      sharedLanguages: [...entry.languages],
      approxMb,
      installed,
      updateAvailable,
      installedBytes: inst?.bytes ?? 0,
      installedVersion: inst?.version ?? null,
    });
  }

  const prioRank = (base: string): number => {
    const idx = PRIORITY_BASES.indexOf(base);
    return idx === -1 ? PRIORITY_BASES.length : idx;
  };
  rows.sort((a, b) => {
    if (a.installed !== b.installed) return a.installed ? -1 : 1;
    const ra = prioRank(a.baseCode);
    const rb = prioRank(b.baseCode);
    if (ra !== rb) return ra - rb;
    return a.label.localeCompare(b.label);
  });
  return rows;
}

/**
 * TinyLID confidence switching rule from INTEGRATION.md:
 *   - 1s speech  -> min prob 0.85
 *   - 2s speech  -> min prob 0.75
 *   - 5s+ speech -> min prob 0.60
 *   - final end  -> accept >= 0.40 (persist as fallback only when confident)
 */
export function evaluateTinyLidDecision(
  speechSec: number,
  probability: number,
  isFinal: boolean,
): { accept: boolean; persistAsFallback: boolean; minThreshold: number } {
  const safeProb = Number.isFinite(probability) ? probability : 0;
  const safeSec = Number.isFinite(speechSec) ? Math.max(0, speechSec) : 0;

  let minThreshold: number;
  if (safeSec >= 5) minThreshold = 0.6;
  else if (safeSec >= 2) minThreshold = 0.75;
  else if (safeSec >= 1) minThreshold = 0.85;
  else minThreshold = 0.9;

  if (safeProb >= minThreshold) {
    return { accept: true, persistAsFallback: true, minThreshold };
  }
  if (isFinal && safeProb >= 0.4) {
    return { accept: true, persistAsFallback: false, minThreshold: 0.4 };
  }
  return { accept: false, persistAsFallback: false, minThreshold };
}

export interface TinyAsrWord {
  text: string;
  start: number;
  end: number;
  join?: boolean;
}

export type TinyAsrEvent =
  | { type: "commit"; words: TinyAsrWord[] }
  | { type: "partial"; open: TinyAsrWord[]; tail: TinyAsrWord[] }
  | { type: "replace"; words: TinyAsrWord[] }
  | { type: "eou"; at: number; p: number };

export interface TinyAsrTranscriptState {
  committedWords: TinyAsrWord[];
  partialOpen: TinyAsrWord[];
  partialTail: TinyAsrWord[];
  lastEouProb: number;
  lastEouAt: number | null;
}

export function createInitialTinyAsrTranscriptState(): TinyAsrTranscriptState {
  return {
    committedWords: [],
    partialOpen: [],
    partialTail: [],
    lastEouProb: 0,
    lastEouAt: null,
  };
}

/** Formats TinyASR word lists into text, omitting space before words marked `join: true`. */
export function formatTinyAsrWords(words: readonly TinyAsrWord[]): string {
  let out = "";
  for (const w of words) {
    const t = w.text ?? "";
    if (!t) continue;
    if (out.length > 0 && !w.join) {
      out += " ";
    }
    out += t;
  }
  return out.trim();
}

/**
 * Pure event reducer matching TinyASR's INTEGRATION.md contract:
 *   - `commit`: append final words; clear previous partial tail.
 *   - `partial`: replace uncommitted `open` + `tail` (never appended).
 *   - `replace`: replace all committed words with final formatted transcript.
 *   - `eou`: record end-of-utterance probability.
 */
export function applyTinyAsrEvents(
  state: TinyAsrTranscriptState,
  events: readonly TinyAsrEvent[],
): TinyAsrTranscriptState {
  const next: TinyAsrTranscriptState = {
    committedWords: [...state.committedWords],
    partialOpen: [...state.partialOpen],
    partialTail: [...state.partialTail],
    lastEouProb: state.lastEouProb,
    lastEouAt: state.lastEouAt,
  };

  for (const ev of events) {
    if (ev.type === "commit") {
      if (Array.isArray(ev.words) && ev.words.length > 0) {
        next.committedWords.push(...ev.words);
      }
      next.partialOpen = [];
      next.partialTail = [];
    } else if (ev.type === "partial") {
      next.partialOpen = Array.isArray(ev.open) ? [...ev.open] : [];
      next.partialTail = Array.isArray(ev.tail) ? [...ev.tail] : [];
    } else if (ev.type === "replace") {
      next.committedWords = Array.isArray(ev.words) ? [...ev.words] : [];
      next.partialOpen = [];
      next.partialTail = [];
    } else if (ev.type === "eou") {
      next.lastEouAt = typeof ev.at === "number" ? ev.at : next.lastEouAt;
      next.lastEouProb = typeof ev.p === "number" ? ev.p : next.lastEouProb;
    }
  }
  return next;
}

export function getTinyAsrDisplayText(state: TinyAsrTranscriptState): {
  committedText: string;
  partialText: string;
  fullText: string;
} {
  const committedText = formatTinyAsrWords(state.committedWords);
  const partialWords = [...state.partialOpen, ...state.partialTail];
  const partialText = formatTinyAsrWords(partialWords);
  const combined = formatTinyAsrWords([...state.committedWords, ...partialWords]);
  return {
    committedText,
    partialText,
    fullText: combined,
  };
}

export type TinyAsrRuntimeState =
  | "ready"
  | "not-installed"
  | "downloading"
  | "verifying"
  | "runtime-missing"
  | "corrupted"
  | "error";

export interface TinyAsrStatus {
  state: TinyAsrRuntimeState;
  runtimeAvailable: boolean;
  runtimeVersion: number;
  runtimeDetail: string;
  modelsDir: string;
  manifestUpdatedAt: number | null;
  manifestSource: "remote" | "cache" | "fallback";
  helpersInstalled: {
    vad: boolean;
    lid: boolean;
    para: boolean;
  };
  installedPacks: TinyAsrInstalledPack[];
  installedLanguages: string[];
  languages: TinyAsrLanguageRow[];
  activeLanguage: string | null;
  lastDetectedLanguage: string | null;
  threads: number;
  modelLoaded: boolean;
  detail: string;
  lastError?: string;
}

export interface TinyAsrInstallProgress {
  state: "downloading" | "extracting" | "verifying" | "ready" | "cancelled" | "error";
  progressPct: number;
  downloadedBytes: number;
  totalBytes: number;
  currentFile?: string;
  message: string;
}

export interface TinyAsrOperationResult {
  ok: boolean;
  status: TinyAsrStatus;
  cancelled?: boolean;
  error?: string;
  smokeLatencyMs?: number;
}

export interface TinyAsrTranscribeRequest {
  requestId?: string;
  audio: Uint8Array;
  language: string;
  fallbackLanguage?: string;
  candidates?: string[];
  beam?: number;
  contextPhrases?: string[];
  sessionGeneration?: number;
}

export interface TinyAsrTranscribeResult {
  ok: boolean;
  text: string;
  words?: TinyAsrWord[];
  detectedLanguage?: string;
  languageProbability?: number;
  persistedFallbackLanguage?: string;
  latencyMs?: number;
  providerModel?: string;
  cancelled?: boolean;
  error?: string;
  errorCode?: "runtime-missing" | "not-installed" | "invalid-audio" | "cancelled" | "unknown";
}

export interface TinyAsrSessionStartRequest {
  sessionId: string;
  language: string;
  lowCpu?: boolean;
  beam?: number;
  contextPhrases?: string[];
}

export interface TinyAsrSessionPushResult {
  ok: boolean;
  sessionId: string;
  events: TinyAsrEvent[];
  language?: string;
  error?: string;
}
