//! Size-rotated log files under `~/.config/colab-forge/logs/` with an in-memory
//! ring buffer and automatic secret redaction.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_BYTES: u64 = 5 * 1024 * 1024;
const KEEP: u32 = 3;
const DEFAULT_RING_CAPACITY: usize = 500;
const MASK: &str = "[redacted]";
const MAX_LINE: usize = 64 * 1024;
const CUT: &str = " [line cut]";

struct State {
    file: Option<File>,
    size: u64,
    ring: VecDeque<String>,
}

pub struct RotatingLog {
    path: PathBuf,
    max_bytes: u64,
    ring_capacity: usize,
    state: Mutex<State>,
    secrets: Arc<Mutex<Vec<String>>>,
}

impl RotatingLog {
    pub fn new(path: PathBuf, secrets: Arc<Mutex<Vec<String>>>) -> Arc<Self> {
        Self::with_limits(path, DEFAULT_MAX_BYTES, DEFAULT_RING_CAPACITY, secrets)
    }

    pub fn with_limits(
        path: PathBuf,
        max_bytes: u64,
        ring_capacity: usize,
        secrets: Arc<Mutex<Vec<String>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            path,
            max_bytes: max_bytes.max(128),
            ring_capacity: ring_capacity.max(1),
            state: Mutex::new(State {
                file: None,
                size: 0,
                ring: VecDeque::with_capacity(ring_capacity.min(1024)),
            }),
            secrets,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return up to the last `limit` formatted lines held in the in-memory ring buffer.
    #[allow(dead_code)]
    pub fn recent_lines(&self, limit: usize) -> Vec<String> {
        let st = self.state.lock().unwrap();
        let skip = st.ring.len().saturating_sub(limit);
        st.ring.iter().skip(skip).cloned().collect()
    }

    fn open(&self, st: &mut State) {
        if st.file.is_some() {
            return;
        }
        if is_symlink(&self.path) {
            return;
        }
        if let Some(dir) = self.path.parent() {
            if is_symlink(dir) {
                return;
            }
            if fs::create_dir_all(dir).is_err() {
                return;
            }
            let Ok(dir_meta) = fs::symlink_metadata(dir) else {
                return;
            };
            if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
                return;
            }
        }
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let Ok(file) = opts.open(&self.path) else {
            return;
        };
        let Ok(meta) = file.metadata() else {
            return;
        };
        if !meta.is_file() {
            return;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if file
                .set_permissions(fs::Permissions::from_mode(0o600))
                .is_err()
            {
                return;
            }
        }
        st.size = meta.len();
        st.file = Some(file);
    }

    fn rotate(&self, st: &mut State) {
        st.file = None;
        if is_symlink(&self.path) || self.path.parent().is_some_and(is_symlink) {
            st.size = 0;
            return;
        }
        for i in (1..KEEP).rev() {
            let src = numbered(&self.path, i);
            let dst = numbered(&self.path, i + 1);
            if !is_symlink(&src) && !is_symlink(&dst) {
                let _ = fs::rename(src, dst);
            }
        }
        let first = numbered(&self.path, 1);
        if !is_symlink(&first) {
            let _ = fs::rename(&self.path, first);
        }
        st.size = 0;
    }

    /// Append one redacted, timestamped line to both the ring buffer and rotating file.
    pub fn line(&self, tag: &str, text: &str) {
        let mut clean = redact(
            text.trim_end_matches(['\r', '\n']),
            &self.secrets.lock().unwrap(),
        );
        if clean.len() > MAX_LINE {
            let keep = cut(&clean, MAX_LINE).len();
            clean.truncate(keep);
            clean.push_str(CUT);
        }
        let formatted = format!("{} [{tag}] {clean}", timestamp());
        let out = format!("{formatted}\n");
        let mut st = self.state.lock().unwrap();
        if st.ring.len() >= self.ring_capacity {
            st.ring.pop_front();
        }
        st.ring.push_back(formatted);

        self.open(&mut st);
        if st.size + out.len() as u64 > self.max_bytes {
            self.rotate(&mut st);
            self.open(&mut st);
        }
        if let Some(file) = st.file.as_mut() {
            if file.write_all(out.as_bytes()).is_ok() {
                st.size += out.len() as u64;
            }
        }
    }

    /// Copy a child's stdout/stderr pipe into the rotating log on a background thread.
    pub fn pump(self: &Arc<Self>, tag: &'static str, pipe: impl Read + Send + 'static) {
        let me = Arc::clone(self);
        let _ = std::thread::Builder::new()
            .name(format!("log-{tag}"))
            .spawn(move || {
                let mut reader = BufReader::new(pipe);
                let mut buf = Vec::new();
                loop {
                    match read_line_capped(&mut reader, &mut buf, MAX_LINE) {
                        Ok(None) | Err(_) => break,
                        Ok(Some(false)) => me.line(tag, &String::from_utf8_lossy(&buf)),
                        Ok(Some(true)) => {
                            let text = String::from_utf8_lossy(&buf);
                            me.line(tag, &format!("{}{CUT}", cut(&text, MAX_LINE)));
                        }
                    }
                }
            });
    }
}

fn read_line_capped(
    reader: &mut impl BufRead,
    buf: &mut Vec<u8>,
    max: usize,
) -> std::io::Result<Option<bool>> {
    buf.clear();
    let mut read_any = false;
    let mut longer = false;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok(read_any.then_some(longer));
        }
        read_any = true;
        let (take, done) = match chunk.iter().position(|&b| b == b'\n') {
            Some(i) => (i + 1, true),
            None => (chunk.len(), false),
        };
        let room = max.saturating_sub(buf.len());
        if take - usize::from(done) > room {
            longer = true;
        }
        buf.extend_from_slice(&chunk[..take.min(room)]);
        reader.consume(take);
        if done {
            return Ok(Some(longer));
        }
    }
}

fn cut(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    let head = &s[..end];
    let mut floor = end.saturating_sub(512);
    while !head.is_char_boundary(floor) {
        floor += 1;
    }
    match head[floor..].rfind(char::is_whitespace) {
        Some(i) => &head[..floor + i],
        None => &head[..floor],
    }
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_symlink())
        .unwrap_or(false)
}

fn numbered(path: &Path, i: u32) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(format!(".{i}"));
    PathBuf::from(s)
}

fn timestamp() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format_utc(d.as_secs(), d.subsec_millis())
}

fn format_utc(secs: u64, millis: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

pub fn redact(line: &str, secrets: &[String]) -> String {
    let mut s = line.to_string();
    for sec in secrets {
        if sec.len() >= 8 {
            s = s.replace(sec.as_str(), MASK);
        }
    }
    for key in [
        "hugging_face_hub_token",
        "hf_token",
        "wandb_api_key",
        "token",
        "api-key",
        "api_key",
        "apikey",
        "access-key",
        "access_key",
    ] {
        s = mask_after(&s, key, Sep::Assign);
    }
    s = mask_after(&s, "bearer", Sep::Space);
    s = mask_after(&s, "basic", Sep::BasicAuth);
    s = mask_authorization(&s);
    s = mask_hf_tokens(&s);
    mask_sk_tokens(&s)
}

#[derive(Clone, Copy)]
enum Sep {
    Assign,
    Space,
    BasicAuth,
}

fn separator(tail: &str, sep: Sep) -> Option<usize> {
    let b = tail.as_bytes();
    let mut i = 0;
    let blanks = |i: &mut usize| {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t') {
            *i += 1;
        }
    };
    match sep {
        Sep::Assign => {
            if i < b.len() && matches!(b[i], b'"' | b'\'') {
                i += 1;
            }
            blanks(&mut i);
            match b.get(i) {
                Some(b'=') => {
                    i += 1;
                    blanks(&mut i);
                }
                Some(b':') => {
                    i += 1;
                    blanks(&mut i);
                }
                _ => return None,
            }
        }
        Sep::Space | Sep::BasicAuth => {
            blanks(&mut i);
            if i == 0 {
                return None;
            }
        }
    }
    if i < b.len() && matches!(b[i], b'"' | b'\'') {
        i += 1;
    }
    Some(i)
}

fn after_authorization(before: &str) -> bool {
    let t = before.trim_end_matches([' ', '\t', '"', '\'']);
    let Some(t) = t.strip_suffix([':', '=']) else {
        return false;
    };
    t.trim_end_matches([' ', '\t', '"', '\''])
        .to_ascii_lowercase()
        .ends_with("authorization")
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn mask_authorization(s: &str) -> String {
    const KEY: &str = "authorization";
    let lower = s.to_ascii_lowercase();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut at = 0;

    while let Some(rel) = lower[at..].find(KEY) {
        let key_start = at + rel;
        let after_key = key_start + KEY.len();
        if key_start > 0 && (is_ident_byte(bytes[key_start - 1]) || bytes[key_start - 1] == b'-') {
            out.push_str(&s[at..after_key]);
            at = after_key;
            continue;
        }

        let mut i = after_key;
        if i < bytes.len() && matches!(bytes[i], b'"' | b'\'') {
            i += 1;
        }
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if bytes.get(i) != Some(&b':') {
            out.push_str(&s[at..after_key]);
            at = after_key;
            continue;
        }
        i += 1;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        let quote = if i < bytes.len() && matches!(bytes[i], b'"' | b'\'') {
            let q = bytes[i];
            i += 1;
            Some(q)
        } else {
            None
        };

        out.push_str(&s[at..i]);
        let tail = &s[i..];
        let end = match quote {
            Some(q) => tail.find(q as char).unwrap_or(tail.len()),
            None => tail
                .find(|c: char| matches!(c, ',' | ';' | '}' | ')' | '"' | '\'' | '\r' | '\n'))
                .unwrap_or(tail.len()),
        };
        let val = &tail[..end];
        let val_lower = val.to_ascii_lowercase();
        let already_masked = val.is_empty()
            || val == MASK
            || val_lower.starts_with(&format!("bearer {MASK}"))
            || val_lower.starts_with(&format!("basic {MASK}"));
        if already_masked {
            out.push_str(val);
        } else {
            out.push_str(MASK);
        }
        at = i + end;
    }

    out.push_str(&s[at..]);
    out
}

fn mask_hf_tokens(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"hf_") && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let body_start = i + 3;
            let mut end = body_start;
            while end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
                end += 1;
            }
            if end - body_start >= 12 {
                out.push_str(MASK);
                i = end;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn mask_sk_tokens(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"sk-") && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let after_sk = i + 3;
            let body_start = if bytes[after_sk..].starts_with(b"proj-") {
                after_sk + 5
            } else {
                after_sk
            };
            let mut end = body_start;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'_' | b'-'))
            {
                end += 1;
            }
            if end - body_start >= 16 || end - after_sk >= 16 {
                out.push_str(MASK);
                i = end;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn mask_after(s: &str, key: &str, sep: Sep) -> String {
    let lower = s.to_ascii_lowercase();
    let mut out = String::with_capacity(s.len());
    let mut at = 0;
    while let Some(i) = lower[at..].find(key) {
        let after_key = at + i + key.len();
        let gap = match sep {
            Sep::BasicAuth if !after_authorization(&s[..at + i]) => None,
            _ => separator(&s[after_key..], sep),
        };
        let Some(gap) = gap else {
            out.push_str(&s[at..after_key]);
            at = after_key;
            continue;
        };
        let start = after_key + gap;
        out.push_str(&s[at..start]);
        let tail = &s[start..];
        let end = tail
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '&' | ',' | ';' | '}' | ')')
            })
            .unwrap_or(tail.len());
        if end > 0 && !tail[..end].starts_with(MASK) {
            out.push_str(MASK);
        } else {
            out.push_str(&tail[..end]);
        }
        at = start + end;
    }
    out.push_str(&s[at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("colab-forge-logs-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn ring_buffer_keeps_only_most_recent_lines() {
        let dir = temp_dir("ring");
        let log = RotatingLog::with_limits(
            dir.join("daemon.log"),
            1024 * 1024,
            3,
            Arc::new(Mutex::new(Vec::new())),
        );
        for i in 1..=5 {
            log.line("daemon", &format!("line {i}"));
        }
        let recent = log.recent_lines(10);
        assert_eq!(recent.len(), 3);
        assert!(recent[0].ends_with("[daemon] line 3"));
        assert!(recent[1].ends_with("[daemon] line 4"));
        assert!(recent[2].ends_with("[daemon] line 5"));

        let last_two = log.recent_lines(2);
        assert_eq!(last_two.len(), 2);
        assert!(last_two[0].ends_with("[daemon] line 4"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rotates_files_when_size_limit_exceeded() {
        let dir = temp_dir("rotate");
        let path = dir.join("daemon.log");
        let log = RotatingLog::with_limits(
            path.clone(),
            160,
            20,
            Arc::new(Mutex::new(Vec::new())),
        );
        for i in 0..8 {
            log.line("daemon", &format!("event-{i}-{}", "x".repeat(40)));
        }
        assert!(path.exists(), "active log file should exist");
        assert!(numbered(&path, 1).exists(), "daemon.log.1 should exist");
        assert!(numbered(&path, 2).exists(), "daemon.log.2 should exist");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn redacts_tokens_and_keys() {
        let secrets = vec!["supersecretvalue".to_string()];
        assert_eq!(
            redact("Authorization: Bearer abc123", &secrets),
            "Authorization: Bearer [redacted]"
        );
        assert_eq!(redact("HF_TOKEN=hf_123456", &[]), "HF_TOKEN=[redacted]");
        assert_eq!(
            redact("leaked supersecretvalue here", &secrets),
            "leaked [redacted] here"
        );
        assert_eq!(format_utc(0, 0), "1970-01-01T00:00:00.000Z");
    }

    #[test]
    fn redacts_all_secret_patterns() {
        // Standalone Hugging Face token: hf_[A-Za-z0-9]{12,}
        assert_eq!(
            redact("downloading with hf_AbCdEf0123456789xyz ok", &[]),
            "downloading with [redacted] ok"
        );
        // Short hf_ prefix below 12 chars is not falsely redacted
        assert_eq!(redact("ref hf_short123 ok", &[]), "ref hf_short123 ok");

        // OpenAI-style sk- and sk-proj- keys: sk-(?:proj-)?[A-Za-z0-9_-]{16,}
        assert_eq!(
            redact("key sk-1234567890abcdef1234 used", &[]),
            "key [redacted] used"
        );
        assert_eq!(
            redact("key sk-proj-AbCdEf0123456789_-xy used", &[]),
            "key [redacted] used"
        );
        // Non-boundary or too-short strings are left untouched
        assert_eq!(
            redact("task-1234567890abcdef1234 done", &[]),
            "task-1234567890abcdef1234 done"
        );
        assert_eq!(redact("sk-short123", &[]), "sk-short123");

        // Bearer <token>
        assert_eq!(
            redact("sent Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig header", &[]),
            "sent Bearer [redacted] header"
        );

        // Authorization: ... headers (Bearer, Basic, Token, raw, JSON)
        assert_eq!(
            redact("Authorization: Basic dXNlcjpwYXNz", &[]),
            "Authorization: Basic [redacted]"
        );
        assert_eq!(
            redact("Authorization: Token my_secret_token_999", &[]),
            "Authorization: [redacted]"
        );
        assert_eq!(
            redact("Authorization: raw-secret-value, X-Req: 42", &[]),
            "Authorization: [redacted], X-Req: 42"
        );
        assert_eq!(
            redact(r#"{"Authorization": "Custom secret-123", "ok": true}"#, &[]),
            r#"{"Authorization": "[redacted]", "ok": true}"#
        );

        // Env var assignments
        assert_eq!(
            redact("HF_TOKEN=hf_1234567890abcdef", &[]),
            "HF_TOKEN=[redacted]"
        );
        assert_eq!(
            redact("HF_TOKEN = hf_1234567890abcdef", &[]),
            "HF_TOKEN = [redacted]"
        );
        assert_eq!(
            redact("HUGGING_FACE_HUB_TOKEN=hf_1234567890abcdef", &[]),
            "HUGGING_FACE_HUB_TOKEN=[redacted]"
        );
        assert_eq!(
            redact(
                "WANDB_API_KEY=0123456789abcdef0123456789abcdef01234567",
                &[]
            ),
            "WANDB_API_KEY=[redacted]"
        );
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_log_path() {
        let dir = temp_dir("symlink");
        let victim = dir.join("victim");
        fs::write(&victim, "untouched").unwrap();
        std::os::unix::fs::symlink(&victim, dir.join("daemon.log")).unwrap();
        let log = RotatingLog::new(dir.join("daemon.log"), Arc::new(Mutex::new(Vec::new())));
        log.line("daemon", "hello");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "untouched");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_log_directory() {
        let dir = temp_dir("symlink-dir");
        let target_dir = dir.join("target");
        fs::create_dir_all(&target_dir).unwrap();
        let link_dir = dir.join("logs");
        std::os::unix::fs::symlink(&target_dir, &link_dir).unwrap();
        let log = RotatingLog::new(
            link_dir.join("daemon.log"),
            Arc::new(Mutex::new(Vec::new())),
        );
        log.line("daemon", "should not write through symlink dir");
        assert!(!target_dir.join("daemon.log").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
