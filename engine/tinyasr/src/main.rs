//! Eave TinyASR — Zero-Dependency Managed Headless NDJSON-over-stdio Sidecar (v10).
//!
//! Supervised by Eave's Electron main process (`src/main/stt/localTinyAsrManager.ts`).
//! No open TCP ports, no Python runtime, no external crates beyond `tinyasr` itself.
//!
//! CLI:
//!   --threads <1..4>  CPU threads for inference (default: 2)
//!   --low-cpu         Enable low-CPU pacing in live streaming sessions
//!
//! Protocol:
//!   stdin:  One JSON object per line: {"id":"...","cmd":"...", ...}
//!   stdout: One JSON object per line:
//!     - {"event":"ready","version":10,...}
//!     - {"id":"...","ok":true|false,...}

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use tinyasr::lid::Model as LidModel;
use tinyasr::{DEFAULT_BEAM, Event, Models, Options, SAMPLE_RATE, Session, Transcription, Word};

const ENGINE_VERSION: &str = "1.0.0";
const MAX_THREADS: usize = 4;

// ---------- Minimal Zero-Dependency JSON Parser & Writer ----------

#[derive(Clone, Debug)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<Json, String> {
        let mut p = JsonParser { bytes: input.as_bytes(), pos: 0 };
        p.ws();
        let val = p.val()?;
        p.ws();
        if p.pos != p.bytes.len() {
            return Err("trailing characters in JSON".into());
        }
        Ok(val)
    }

    fn ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), String> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at {}", b as char, self.pos))
        }
    }

    fn val(&mut self) -> Result<Json, String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.obj(),
            Some(b'[') => self.arr(),
            Some(b'"') => self.string().map(Json::Str),
            Some(b't') => {
                self.lit(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.lit(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.lit(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number().map(Json::Num),
            other => Err(format!("unexpected byte {:?} at {}", other, self.pos)),
        }
    }

    fn lit(&mut self, kw: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(kw) {
            self.pos += kw.len();
            Ok(())
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn obj(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            self.expect(b':')?;
            let v = self.val()?;
            map.insert(k, v);
            self.ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
        Ok(Json::Obj(map))
    }

    fn arr(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.val()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
        Ok(Json::Arr(out))
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let cp = self.hex4()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if self.bytes[self.pos..].starts_with(b"\\u") {
                                self.pos += 2;
                                let low = self.hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let full = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                    if let Some(ch) = char::from_u32(full) {
                                        out.push(ch);
                                    }
                                }
                            }
                        } else if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("invalid escape \\{}", esc as char)),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                let start = self.pos - 1;
                while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid utf-8 in string")?;
                out.push_str(s);
            }
        }
        Err("unterminated string".into())
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\u escape".into());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid \\u escape")?;
        self.pos += 4;
        u32::from_str_radix(s, 16).map_err(|_| "invalid hex in \\u escape".into())
    }

    fn number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad number")?;
        s.parse::<f64>().map_err(|_| format!("invalid number '{s}'"))
    }
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_arr(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_esc(item));
    }
    out.push(']');
    out
}

fn fmt_words_json(words: &[Word]) -> String {
    let mut out = String::from("[");
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"text\":{},\"start\":{:.3},\"end\":{:.3},\"join\":{}}}",
            json_esc(&w.text),
            w.start,
            w.end,
            if w.join { "true" } else { "false" }
        ));
    }
    out.push(']');
    out
}

fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        if w.text.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out.trim().to_string()
}

fn fmt_events_json(events: &[Event]) -> String {
    let mut out = String::from("[");
    for (i, ev) in events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match ev {
            Event::Commit(words) => {
                out.push_str(&format!("{{\"type\":\"commit\",\"words\":{}}}", fmt_words_json(words)));
            }
            Event::Replace(words) => {
                out.push_str(&format!("{{\"type\":\"replace\",\"words\":{}}}", fmt_words_json(words)));
            }
            Event::Partial { open, tail } => {
                out.push_str(&format!(
                    "{{\"type\":\"partial\",\"open\":{},\"tail\":{}}}",
                    fmt_words_json(open),
                    fmt_words_json(tail)
                ));
            }
            Event::Eou { at, p } => {
                out.push_str(&format!("{{\"type\":\"eou\",\"at\":{:.3},\"p\":{:.4}}}", at, p));
            }
        }
    }
    out.push(']');
    out
}

// ---------- Minimal Zero-Dependency Base64 Decoder ----------

fn b64_val(b: u8) -> Option<u32> {
    match b {
        b'A'..=b'Z' => Some((b - b'A') as u32),
        b'a'..=b'z' => Some((b - b'a' + 26) as u32),
        b'0'..=b'9' => Some((b - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_f32_b64(b64: &str) -> Result<Vec<f32>, String> {
    let mut bytes = Vec::with_capacity((b64.len() / 4) * 3);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in b64.bytes() {
        if b == b'=' || b.is_ascii_whitespace() {
            continue;
        }
        let v = b64_val(b).ok_or_else(|| "invalid base64 character".to_string())?;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    if bytes.len() % 4 != 0 {
        return Err("PCM float32 byte length must be a multiple of 4".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if s.is_finite() {
            out.push(s.clamp(-1.0, 1.0));
        } else {
            out.push(0.0);
        }
    }
    Ok(out)
}

fn emit(line: &str) {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let _ = handle.write_all(line.as_bytes());
    let _ = handle.write_all(b"\n");
    let _ = handle.flush();
}

fn clamp_threads(v: f64) -> usize {
    if !v.is_finite() {
        return 2;
    }
    (v.round() as isize).clamp(1, MAX_THREADS as isize) as usize
}

// ---------- Sidecar State ----------

struct LoadedBundle {
    models: Arc<Models>,
    asr_path: String,
    vad_path: String,
    has_para: bool,
    langs: Vec<String>,
}

struct ActiveSession {
    // Safety note: `Session<'m>` borrows `&'m Models`. Storing `Arc<Models>` alongside
    // via a Box/leak-free pattern? Actually, `tinyasr` keeps `Session<'m>` strictly
    // lifetime-bound to `Models`. Since we drop ALL sessions before replacing/dropping
    // `LoadedBundle`, we can simply hold `models_ref` safely? Even cleaner: avoid `unsafe`
    // completely by keeping one global `Session` per call? No, streaming requires persistence!
    // Wait: Rust forbids self-referential structs without unsafe OR `Arc` inside `tinyasr`.
    // Here we keep `sessions` strictly inside `ActiveBundle`? Still lifetime-bound.
    // Instead, we use `Box::leak` only if replacing models, OR simpler: leak nothing and
    // run a dedicated `Session` scoped inside a worker thread per session communicating via
    // `std::sync::mpsc` channels! ZERO `unsafe`, clean drop, concurrent mic + system!
    tx: std::sync::mpsc::Sender<SessionCmd>,
    rx: std::sync::mpsc::Receiver<SessionReply>,
    language: String,
}

enum SessionCmd {
    Push(Vec<f32>),
    Finish,
    Cancel,
}

enum SessionReply {
    Events(Vec<Event>),
    Err(String),
}

struct Engine {
    threads: usize,
    low_cpu: bool,
    bundle: Option<LoadedBundle>,
    lid: Option<LidModel>,
    lid_path: Option<String>,
    lid_has_vad: bool,
    sessions: BTreeMap<String, ActiveSession>,
}

impl Engine {
    fn new(threads: usize, low_cpu: bool) -> Self {
        Self {
            threads: threads.clamp(1, MAX_THREADS),
            low_cpu,
            bundle: None,
            lid: None,
            lid_path: None,
            lid_has_vad: false,
            sessions: BTreeMap::new(),
        }
    }

    fn info_json(&self) -> String {
        let (loaded_path, langs, has_vad, has_para) = match &self.bundle {
            Some(b) => (json_esc(&b.asr_path), json_str_arr(&b.langs), true, b.has_para),
            None => ("null".into(), "[]".into(), false, false),
        };
        format!(
            "{{\"version\":{},\"engineVersion\":{},\"sampleRate\":{},\"loadedModelPath\":{},\"loadedLangs\":{},\"hasVad\":{},\"hasLid\":{},\"hasPara\":{},\"threads\":{},\"lowCpu\":{},\"activeSessions\":{}}}",
            tinyasr::version(),
            json_esc(ENGINE_VERSION),
            SAMPLE_RATE,
            loaded_path,
            langs,
            if has_vad { "true" } else { "false" },
            if self.lid.is_some() { "true" } else { "false" },
            if has_para { "true" } else { "false" },
            self.threads,
            if self.low_cpu { "true" } else { "false" },
            self.sessions.len()
        )
    }

    fn cancel_all_sessions(&mut self) {
        for (_, s) in std::mem::take(&mut self.sessions) {
            let _ = s.tx.send(SessionCmd::Cancel);
        }
    }

    fn handle(&mut self, id_json: &str, cmd: &str, req: &Json) -> (String, bool) {
        match cmd {
            "get_info" => (format!("{{\"id\":{id_json},\"ok\":true,\"info\":{}}}", self.info_json()), false),
            "load_model" => {
                let res = self.cmd_load_model(req);
                match res {
                    Ok(load_ms) => (
                        format!("{{\"id\":{id_json},\"ok\":true,\"loadMs\":{load_ms},\"info\":{}}}", self.info_json()),
                        false,
                    ),
                    Err((code, msg)) => (
                        format!("{{\"id\":{id_json},\"ok\":false,\"code\":{},\"error\":{}}}", json_esc(code), json_esc(&msg)),
                        false,
                    ),
                }
            }
            "unload_model" => {
                self.cancel_all_sessions();
                self.bundle = None;
                self.lid = None;
                self.lid_path = None;
                self.lid_has_vad = false;
                (format!("{{\"id\":{id_json},\"ok\":true,\"info\":{}}}", self.info_json()), false)
            }
            "set_threads" => {
                if let Some(t) = req.get("threads").and_then(|v| v.as_f64()) {
                    self.threads = clamp_threads(t);
                }
                if let Some(lc) = req.get("lowCpu").and_then(|v| v.as_bool()) {
                    self.low_cpu = lc;
                }
                if let Some(lid) = self.lid.as_mut() {
                    lid.set_threads(self.threads);
                }
                // Note: Models::set_threads takes &mut Models; applies cleanly on next model load if shared.
                (format!("{{\"id\":{id_json},\"ok\":true,\"info\":{}}}", self.info_json()), false)
            }
            "detect_language" => match self.cmd_detect_language(req) {
                Ok(payload) => (format!("{{\"id\":{id_json},\"ok\":true,{payload}}}"), false),
                Err((code, msg)) => (
                    format!("{{\"id\":{id_json},\"ok\":false,\"code\":{},\"error\":{}}}", json_esc(code), json_esc(&msg)),
                    false,
                ),
            },
            "transcribe_file" => match self.cmd_transcribe_file(req) {
                Ok(payload) => (format!("{{\"id\":{id_json},\"ok\":true,{payload}}}"), false),
                Err((code, msg)) => (
                    format!("{{\"id\":{id_json},\"ok\":false,\"code\":{},\"error\":{}}}", json_esc(code), json_esc(&msg)),
                    false,
                ),
            },
            "session_start" => match self.cmd_session_start(req) {
                Ok(lang) => (
                    format!("{{\"id\":{id_json},\"ok\":true,\"language\":{}}}", json_esc(&lang)),
                    false,
                ),
                Err((code, msg)) => (
                    format!("{{\"id\":{id_json},\"ok\":false,\"code\":{},\"error\":{}}}", json_esc(code), json_esc(&msg)),
                    false,
                ),
            },
            "session_push" => match self.cmd_session_push(req) {
                Ok((lang, events)) => (
                    format!(
                        "{{\"id\":{id_json},\"ok\":true,\"language\":{},\"events\":{}}}",
                        json_esc(&lang),
                        fmt_events_json(&events)
                    ),
                    false,
                ),
                Err((code, msg)) => (
                    format!("{{\"id\":{id_json},\"ok\":false,\"code\":{},\"error\":{}}}", json_esc(code), json_esc(&msg)),
                    false,
                ),
            },
            "session_finish" => match self.cmd_session_finish(req) {
                Ok((lang, events)) => (
                    format!(
                        "{{\"id\":{id_json},\"ok\":true,\"language\":{},\"events\":{}}}",
                        json_esc(&lang),
                        fmt_events_json(&events)
                    ),
                    false,
                ),
                Err((code, msg)) => (
                    format!("{{\"id\":{id_json},\"ok\":false,\"code\":{},\"error\":{}}}", json_esc(code), json_esc(&msg)),
                    false,
                ),
            },
            "session_cancel" => {
                if let Some(sid) = req.get("sessionId").and_then(|v| v.as_str()) {
                    if let Some(s) = self.sessions.remove(sid) {
                        let _ = s.tx.send(SessionCmd::Cancel);
                    }
                }
                (format!("{{\"id\":{id_json},\"ok\":true}}"), false)
            }
            "shutdown" => {
                self.cancel_all_sessions();
                self.bundle = None;
                self.lid = None;
                (format!("{{\"id\":{id_json},\"ok\":true}}"), true)
            }
            _ => (
                format!(
                    "{{\"id\":{id_json},\"ok\":false,\"code\":\"UNKNOWN_CMD\",\"error\":{}}}",
                    json_esc(&format!("Unknown command: {cmd}"))
                ),
                false,
            ),
        }
    }

    fn cmd_load_model(&mut self, req: &Json) -> Result<u64, (&'static str, String)> {
        let asr_path = req
            .get("asrPath")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(("INVALID_PARAMS", "asrPath is required".to_string()))?;
        let vad_path = req
            .get("vadPath")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(("INVALID_PARAMS", "vadPath is required".to_string()))?;
        let para_path = req
            .get("paraPath")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let lid_path = req
            .get("lidPath")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(t) = req.get("threads").and_then(|v| v.as_f64()) {
            self.threads = clamp_threads(t);
        }

        let t0 = Instant::now();
        // Skip reloading identical ASR+VAD bundle if already loaded.
        let need_asr_reload = match &self.bundle {
            Some(b) => b.asr_path != asr_path || b.vad_path != vad_path,
            None => true,
        };
        if need_asr_reload {
            self.cancel_all_sessions();
            let mut models = Models::load_file(Path::new(asr_path), Path::new(vad_path))
                .map_err(|e| ("LOAD_FAILED", e.to_string()))?;
            let mut has_para = false;
            if let Some(pp) = para_path {
                if Path::new(pp).is_file() {
                    if models.set_para_file(Some(Path::new(pp))).is_ok() {
                        has_para = true;
                    }
                }
            }
            models.set_threads(self.threads);
            let langs: Vec<String> = models.langs().into_iter().map(str::to_string).collect();
            self.bundle = Some(LoadedBundle {
                models: Arc::new(models),
                asr_path: asr_path.to_string(),
                vad_path: vad_path.to_string(),
                has_para,
                langs,
            });
        }

        if let Some(lp) = lid_path {
            let need_lid_reload = self.lid_path.as_deref() != Some(lp) || self.lid.is_none();
            if need_lid_reload && Path::new(lp).is_file() {
                let mut lid = LidModel::from_file(Path::new(lp))
                    .map_err(|e| ("LID_LOAD_FAILED", e.to_string()))?;
                lid.set_threads(self.threads);
                let mut has_vad = false;
                if let Ok(vad_bytes) = std::fs::read(vad_path) {
                    if lid.set_vad(&vad_bytes).is_ok() {
                        has_vad = true;
                    }
                }
                self.lid = Some(lid);
                self.lid_path = Some(lp.to_string());
                self.lid_has_vad = has_vad;
            }
        }

        Ok(t0.elapsed().as_millis() as u64)
    }

    fn cmd_detect_language(&self, req: &Json) -> Result<String, (&'static str, String)> {
        let lid = self
            .lid
            .as_ref()
            .ok_or(("LID_NOT_LOADED", "TinyLID model is not loaded.".to_string()))?;
        let b64 = req
            .get("pcmF32B64")
            .and_then(|v| v.as_str())
            .ok_or(("INVALID_PARAMS", "pcmF32B64 is required".to_string()))?;
        let pcm = decode_f32_b64(b64).map_err(|e| ("INVALID_AUDIO", e))?;
        if pcm.is_empty() {
            return Ok("\"detected\":false,\"speechSec\":0".into());
        }

        let candidates: Vec<String> = req
            .get("candidates")
            .and_then(|v| v.as_arr())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let cand_refs: Vec<&str> = candidates.iter().map(String::as_str).collect();

        let speech_sec = if self.lid_has_vad {
            lid.speech(&pcm)
                .map(|s| s.len() as f32 / SAMPLE_RATE as f32)
                .unwrap_or(0.0)
        } else {
            pcm.len() as f32 / SAMPLE_RATE as f32
        };

        let t0 = Instant::now();
        let detected = lid.detect(&pcm, &cand_refs);
        let dur_ms = t0.elapsed().as_millis() as u64;
        match detected {
            Some((lang, prob)) => Ok(format!(
                "\"detected\":true,\"language\":{},\"probability\":{:.4},\"speechSec\":{:.3},\"durationMs\":{}",
                json_esc(&lang),
                prob,
                speech_sec,
                dur_ms
            )),
            None => Ok(format!(
                "\"detected\":false,\"speechSec\":{:.3},\"durationMs\":{}",
                speech_sec, dur_ms
            )),
        }
    }

    fn cmd_transcribe_file(&self, req: &Json) -> Result<String, (&'static str, String)> {
        let bundle = self
            .bundle
            .as_ref()
            .ok_or(("MODEL_NOT_LOADED", "No TinyASR model loaded.".to_string()))?;
        let language = req
            .get("language")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(("INVALID_PARAMS", "language is required".to_string()))?;
        let b64 = req
            .get("pcmF32B64")
            .and_then(|v| v.as_str())
            .ok_or(("INVALID_PARAMS", "pcmF32B64 is required".to_string()))?;
        let pcm = decode_f32_b64(b64).map_err(|e| ("INVALID_AUDIO", e))?;
        if pcm.is_empty() {
            return Ok(format!(
                "\"text\":\"\",\"words\":[],\"language\":{},\"durationMs\":0",
                json_esc(language)
            ));
        }

        let beam = req
            .get("beam")
            .and_then(|v| v.as_f64())
            .map(|n| (n.round() as usize).clamp(1, 8))
            .unwrap_or(DEFAULT_BEAM);

        let t0 = Instant::now();
        let mut tr =
            Transcription::new(&bundle.models, language, beam).map_err(|e| ("TRANSCRIBE_ERR", e))?;
        if let Some(phrases) = req.get("contextPhrases").and_then(|v| v.as_arr()) {
            let list: Vec<&str> = phrases
                .iter()
                .filter_map(|x| x.as_str())
                .filter(|s| !s.trim().is_empty())
                .collect();
            if !list.is_empty() {
                tr.set_context_phrases(&list, 0.0);
            }
        }
        tr.push(&pcm);
        tr.finish();
        let mut all_words: Vec<Word> = Vec::new();
        for piece in tr {
            all_words.extend(piece);
        }
        let text = join_words(&all_words);
        let dur_ms = t0.elapsed().as_millis() as u64;
        Ok(format!(
            "\"text\":{},\"words\":{},\"language\":{},\"durationMs\":{}",
            json_esc(&text),
            fmt_words_json(&all_words),
            json_esc(language),
            dur_ms
        ))
    }

    fn cmd_session_start(&mut self, req: &Json) -> Result<String, (&'static str, String)> {
        let bundle = self
            .bundle
            .as_ref()
            .ok_or(("MODEL_NOT_LOADED", "No TinyASR model loaded.".to_string()))?;
        let session_id = req
            .get("sessionId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(("INVALID_PARAMS", "sessionId is required".to_string()))?
            .to_string();
        let language = req
            .get("language")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(("INVALID_PARAMS", "language is required".to_string()))?
            .to_string();
        let low_cpu = req
            .get("lowCpu")
            .and_then(|v| v.as_bool())
            .unwrap_or(self.low_cpu);
        let beam = req
            .get("beam")
            .and_then(|v| v.as_f64())
            .map(|n| (n.round() as usize).clamp(1, 8))
            .unwrap_or(DEFAULT_BEAM);
        let context_phrases: Vec<String> = req
            .get("contextPhrases")
            .and_then(|v| v.as_arr())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .filter(|s| !s.trim().is_empty())
                    .collect()
            })
            .unwrap_or_default();

        // Replace existing session with same ID if any.
        if let Some(old) = self.sessions.remove(&session_id) {
            let _ = old.tx.send(SessionCmd::Cancel);
        }

        let models = Arc::clone(&bundle.models);
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<SessionCmd>();
        let (rep_tx, rep_rx) = std::sync::mpsc::channel::<SessionReply>();
        let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<String, String>>();
        let lang_for_thread = language.clone();

        std::thread::spawn(move || {
            let opts = Options {
                clock: None,
                decode_rtf: 0.1,
                beam,
                low_cpu,
            };
            let mut session = match Session::new(&models, &lang_for_thread, opts) {
                Ok(s) => s,
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };
            if !context_phrases.is_empty() {
                let refs: Vec<&str> = context_phrases.iter().map(String::as_str).collect();
                session.set_context_phrases(&refs, 0.0);
            }
            let resolved_lang = session.lang().to_string();
            let _ = init_tx.send(Ok(resolved_lang));

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    SessionCmd::Push(pcm) => {
                        let evs = session.push(&pcm);
                        if rep_tx.send(SessionReply::Events(evs)).is_err() {
                            break;
                        }
                    }
                    SessionCmd::Finish => {
                        let evs = session.finish();
                        let _ = rep_tx.send(SessionReply::Events(evs));
                        break;
                    }
                    SessionCmd::Cancel => break,
                }
            }
        });

        let resolved_lang = init_rx
            .recv()
            .map_err(|_| ("SESSION_ERR", "Session worker exited during init".to_string()))?
            .map_err(|e| ("SESSION_ERR", e))?;

        self.sessions.insert(
            session_id,
            ActiveSession {
                tx: cmd_tx,
                rx: rep_rx,
                language: resolved_lang.clone(),
            },
        );
        Ok(resolved_lang)
    }

    fn cmd_session_push(&mut self, req: &Json) -> Result<(String, Vec<Event>), (&'static str, String)> {
        let session_id = req
            .get("sessionId")
            .and_then(|v| v.as_str())
            .ok_or(("INVALID_PARAMS", "sessionId is required".to_string()))?;
        let b64 = req
            .get("pcmF32B64")
            .and_then(|v| v.as_str())
            .ok_or(("INVALID_PARAMS", "pcmF32B64 is required".to_string()))?;
        let pcm = decode_f32_b64(b64).map_err(|e| ("INVALID_AUDIO", e))?;

        let sess = self
            .sessions
            .get(session_id)
            .ok_or(("NO_SESSION", format!("Unknown session: {session_id}")))?;
        sess.tx
            .send(SessionCmd::Push(pcm))
            .map_err(|_| ("SESSION_ERR", "Session worker stopped".to_string()))?;
        match sess.rx.recv() {
            Ok(SessionReply::Events(ev)) => Ok((sess.language.clone(), ev)),
            Ok(SessionReply::Err(e)) => Err(("SESSION_ERR", e)),
            Err(_) => {
                self.sessions.remove(session_id);
                Err(("SESSION_ERR", "Session worker disconnected".to_string()))
            }
        }
    }

    fn cmd_session_finish(&mut self, req: &Json) -> Result<(String, Vec<Event>), (&'static str, String)> {
        let session_id = req
            .get("sessionId")
            .and_then(|v| v.as_str())
            .ok_or(("INVALID_PARAMS", "sessionId is required".to_string()))?;
        let sess = self
            .sessions
            .remove(session_id)
            .ok_or(("NO_SESSION", format!("Unknown session: {session_id}")))?;
        sess.tx
            .send(SessionCmd::Finish)
            .map_err(|_| ("SESSION_ERR", "Session worker stopped".to_string()))?;
        match sess.rx.recv() {
            Ok(SessionReply::Events(ev)) => Ok((sess.language, ev)),
            Ok(SessionReply::Err(e)) => Err(("SESSION_ERR", e)),
            Err(_) => Err(("SESSION_ERR", "Session worker disconnected".to_string())),
        }
    }
}

fn main() {
    let mut threads: usize = 2;
    let mut low_cpu = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => {
                if let Some(val) = args.next() {
                    if let Ok(n) = val.parse::<f64>() {
                        threads = clamp_threads(n);
                    }
                }
            }
            "--low-cpu" => low_cpu = true,
            _ => {}
        }
    }

    let mut engine = Engine::new(threads, low_cpu);
    emit(&format!("{{\"event\":\"ready\",\"info\":{}}}", engine.info_json()));

    let stdin = io::stdin();
    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match JsonParser::parse(trimmed) {
            Ok(v) => v,
            Err(e) => {
                emit(&format!(
                    "{{\"id\":null,\"ok\":false,\"code\":\"INVALID_JSON\",\"error\":{}}}",
                    json_esc(&e)
                ));
                continue;
            }
        };
        let id_json = match req.get("id") {
            Some(Json::Str(s)) => json_esc(s),
            Some(Json::Num(n)) => format!("{}", *n as i64),
            _ => "null".into(),
        };
        let cmd = req.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
        let (reply, should_exit) = engine.handle(&id_json, cmd, &req);
        emit(&reply);
        if should_exit {
            break;
        }
    }
}
