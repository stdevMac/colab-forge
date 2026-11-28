//! Size-rotated log files under `~/.config/colab-forge/logs/` with an in-memory
//! ring buffer, non-blocking buffered background writer, and automatic secret redaction.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_BYTES: u64 = 5 * 1024 * 1024;
const KEEP: u32 = 3;
const DEFAULT_RING_CAPACITY: usize = 200;
const MAX_RING_LINE: usize = 4 * 1024;
const MASK: &str = "[redacted]";
const MAX_LINE: usize = 64 * 1024;
const CUT: &str = " [line cut]";
const CHANNEL_CAPACITY: usize = 1024;
const MIN_SECRET_LEN: usize = 6;

enum LogMsg {
    Line(String),
    Flush(mpsc::SyncSender<()>),
}

struct WriterState {
    path: PathBuf,
    max_bytes: u64,
    writer: Option<BufWriter<File>>,
    size: u64,
}

impl WriterState {
    fn open(&mut self) {
        if self.writer.is_some() {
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
        self.size = meta.len();
        self.writer = Some(BufWriter::new(file));
    }

    fn flush(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }

    fn rotate(&mut self) {
        self.flush();
        self.writer = None;
        if is_symlink(&self.path) || self.path.parent().is_some_and(is_symlink) {
            self.size = 0;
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
        self.size = 0;
    }

    fn write_line(&mut self, out: &str) {
        self.open();
        if self.size + out.len() as u64 > self.max_bytes {
            self.rotate();
            self.open();
        }
        if let Some(w) = self.writer.as_mut() {
            if w.write_all(out.as_bytes()).is_ok() {
                self.size += out.len() as u64;
            }
        }
    }
}

pub struct RotatingLog {
    path: PathBuf,
    ring_capacity: usize,
    ring: Mutex<VecDeque<String>>,
    tx: Mutex<Option<SyncSender<LogMsg>>>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
    dropped: AtomicU64,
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
        let max_bytes = max_bytes.max(128);
        let ring_capacity = ring_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<LogMsg>(CHANNEL_CAPACITY);
        let writer_path = path.clone();

        let handle = std::thread::Builder::new()
            .name("log-writer".into())
            .spawn(move || {
                let mut st = WriterState {
                    path: writer_path,
                    max_bytes,
                    writer: None,
                    size: 0,
                };
                while let Ok(msg) = rx.recv() {
                    match msg {
                        LogMsg::Line(out) => {
                            st.write_line(&out);
                            // Drain any burst already queued before flushing once.
                            loop {
                                match rx.try_recv() {
                                    Ok(LogMsg::Line(next)) => st.write_line(&next),
                                    Ok(LogMsg::Flush(ack)) => {
                                        st.flush();
                                        let _ = ack.send(());
                                    }
                                    Err(TryRecvError::Empty) => {
                                        st.flush();
                                        break;
                                    }
                                    Err(TryRecvError::Disconnected) => {
                                        st.flush();
                                        return;
                                    }
                                }
                            }
                        }
                        LogMsg::Flush(ack) => {
                            st.flush();
                            let _ = ack.send(());
                        }
                    }
                }
                st.flush();
            })
            .ok();

        Arc::new(Self {
            path,
            ring_capacity,
            ring: Mutex::new(VecDeque::with_capacity(ring_capacity.min(256))),
            tx: Mutex::new(Some(tx)),
            writer_handle: Mutex::new(handle),
            dropped: AtomicU64::new(0),
            secrets,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return up to the last `limit` formatted lines held in the in-memory ring buffer.
    pub fn recent_lines(&self, limit: usize) -> Vec<String> {
        let ring = self.ring.lock().unwrap();
        let skip = ring.len().saturating_sub(limit);
        ring.iter().skip(skip).cloned().collect()
    }

    /// Replace the active literal secrets list used for log redaction.
    pub fn replace_secrets(&self, values: Vec<String>) {
        *self.secrets.lock().unwrap() = values;
    }

    /// Wait for the background writer thread to flush all previously queued lines to disk.
    pub fn flush(&self) {
        let sender = self.tx.lock().unwrap().clone();
        if let Some(tx) = sender {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if tx.send(LogMsg::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv_timeout(Duration::from_secs(2));
            }
        }
    }

    /// Append one redacted, timestamped line to both the ring buffer and background
    /// file writer without blocking the caller on disk I/O.
    pub fn line(&self, tag: &str, text: &str) {
        let secrets_snapshot = self.secrets.lock().unwrap().clone();
        let mut clean = redact(text.trim_end_matches(['\r', '\n']), &secrets_snapshot);
        if clean.len() > MAX_LINE {
            let keep = cut(&clean, MAX_LINE).len();
            clean.truncate(keep);
            clean.push_str(CUT);
        }
        let formatted = format!("{} [{tag}] {clean}", timestamp());
        let out = format!("{formatted}\n");

        {
            let ring_entry = if formatted.len() > MAX_RING_LINE {
                format!("{}{CUT}", cut(&formatted, MAX_RING_LINE))
            } else {
                formatted
            };
            let mut ring = self.ring.lock().unwrap();
            if ring.len() >= self.ring_capacity {
                ring.pop_front();
            }
            ring.push_back(ring_entry);
        }

        let tx_guard = self.tx.lock().unwrap();
        if let Some(tx) = tx_guard.as_ref() {
            if let Err(TrySendError::Full(_)) = tx.try_send(LogMsg::Line(out)) {
                self.dropped.fetch_add(1, Ordering::Relaxed);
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

impl Drop for RotatingLog {
    fn drop(&mut self) {
        if let Ok(mut tx) = self.tx.lock() {
            tx.take();
        }
        if let Ok(mut handle) = self.writer_handle.lock() {
            if let Some(h) = handle.take() {
                let _ = h.join();
            }
        }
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

/// Redact literal secret values (`>= 6` chars) and common token/password/API-key/header
/// shapes in a single allocation-minimized pass.
pub fn redact(line: &str, secrets: &[String]) -> String {
    let mut cow: Cow<'_, str> = Cow::Borrowed(line);

    if !secrets.is_empty() {
        let mut matched: Vec<&str> = secrets
            .iter()
            .map(|s| s.trim())
            .filter(|s| s.len() >= MIN_SECRET_LEN && cow.contains(*s))
            .collect();
        if !matched.is_empty() {
            matched.sort_unstable_by(|a, b| b.len().cmp(&a.len()));
            let mut owned = cow.into_owned();
            for sec in matched {
                if owned.contains(sec) {
                    owned = owned.replace(sec, MASK);
                }
            }
            cow = Cow::Owned(owned);
        }
    }

    match redact_patterns(cow.as_ref()) {
        Cow::Borrowed(_) => cow.into_owned(),
        Cow::Owned(redacted) => redacted,
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn eq_ascii_ci(a: &[u8], lower_lit: &[u8]) -> bool {
    a.len() == lower_lit.len()
        && a.iter()
            .zip(lower_lit.iter())
            .all(|(&x, &y)| x.to_ascii_lowercase() == y)
}

fn starts_with_ascii_ci(haystack: &[u8], lower_prefix: &[u8]) -> bool {
    haystack.len() >= lower_prefix.len() && eq_ascii_ci(&haystack[..lower_prefix.len()], lower_prefix)
}

/// Returns true if `raw_key` (e.g. `HF_TOKEN`, `--password`, `MY_SECRET`, `api-key`, `hfToken`)
/// names a secret/token/password/key assignment.
fn is_sensitive_key(raw_key: &[u8]) -> bool {
    let mut start = 0;
    while start < raw_key.len() && raw_key[start] == b'-' {
        start += 1;
    }
    let key = &raw_key[start..];
    if key.is_empty() {
        return false;
    }

    const SUFFIXES: &[&[u8]] = &[
        b"token",
        b"secret",
        b"password",
        b"passwd",
        b"apikey",
        b"api_key",
        b"api-key",
        b"accesskey",
        b"access_key",
        b"access-key",
        b"authkey",
        b"auth_key",
        b"auth-key",
        b"privatekey",
        b"private_key",
        b"private-key",
    ];

    for suffix in SUFFIXES {
        if key.len() < suffix.len() {
            continue;
        }
        let tail_start = key.len() - suffix.len();
        if !eq_ascii_ci(&key[tail_start..], suffix) {
            continue;
        }
        if tail_start == 0 {
            return true;
        }
        let prev = key[tail_start - 1];
        if prev == b'_' || prev == b'-' || key[tail_start].is_ascii_uppercase() {
            return true;
        }
    }
    false
}

fn find_token_end(tail: &str) -> usize {
    tail.find(|c: char| {
        c.is_whitespace() || matches!(c, '"' | '\'' | '&' | ',' | ';' | '}' | ')')
    })
    .unwrap_or(tail.len())
}

fn redact_patterns(s: &str) -> Cow<'_, str> {
    let bytes = s.as_bytes();
    // Fast-path: lines without any trigger byte skip scanning completely.
    if !bytes
        .iter()
        .any(|&b| matches!(b, b'=' | b':' | b'_' | b'-' | b'b' | b'B'))
    {
        return Cow::Borrowed(s);
    }

    let mut out: Option<String> = None;
    let mut copied_up_to = 0usize;
    let mut i = 0usize;

    let emit_mask = |out: &mut Option<String>,
                     copied_up_to: &mut usize,
                     s: &str,
                     val_start: usize,
                     val_end: usize| {
        let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
        buf.push_str(&s[*copied_up_to..val_start]);
        buf.push_str(MASK);
        *copied_up_to = val_end;
    };

    while i < bytes.len() {
        let b = bytes[i];

        // 1. Standalone Hugging Face token: hf_[A-Za-z0-9]{12,}
        if b == b'h'
            && bytes[i..].starts_with(b"hf_")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
        {
            let body_start = i + 3;
            let mut end = body_start;
            while end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
                end += 1;
            }
            if end - body_start >= 12 {
                emit_mask(&mut out, &mut copied_up_to, s, i, end);
                i = end;
                continue;
            }
        }

        // 2. OpenAI-style key: sk-(?:proj-)?[A-Za-z0-9_-]{16,}
        if b == b's'
            && bytes[i..].starts_with(b"sk-")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
        {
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
                emit_mask(&mut out, &mut copied_up_to, s, i, end);
                i = end;
                continue;
            }
        }

        // 3. Standalone `Bearer <token>`
        if matches!(b, b'b' | b'B')
            && starts_with_ascii_ci(&bytes[i..], b"bearer")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
        {
            let after_word = i + 6;
            let mut j = after_word;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            if j > after_word {
                if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
                    j += 1;
                }
                let tail = &s[j..];
                let end = find_token_end(tail);
                if end > 0 && !tail[..end].starts_with(MASK) {
                    emit_mask(&mut out, &mut copied_up_to, s, j, j + end);
                    i = j + end;
                    continue;
                }
            }
        }

        // 4. Space-separated CLI flags: `--token <val>`, `--password <val>`, `--secret <val>`, etc.
        if b == b'-'
            && bytes[i..].starts_with(b"--")
            && (i == 0 || (!is_ident_byte(bytes[i - 1]) && bytes[i - 1] != b'-'))
        {
            let mut flag_end = i + 2;
            while flag_end < bytes.len()
                && (is_ident_byte(bytes[flag_end]) || bytes[flag_end] == b'-')
            {
                flag_end += 1;
            }
            if flag_end > i + 2 && is_sensitive_key(&bytes[i..flag_end]) {
                let mut j = flag_end;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                if j > flag_end && j < bytes.len() && bytes[j] != b'-' {
                    let quote = if matches!(bytes[j], b'"' | b'\'') {
                        let q = bytes[j];
                        j += 1;
                        Some(q)
                    } else {
                        None
                    };
                    let tail = &s[j..];
                    let end = match quote {
                        Some(q) => tail
                            .find(|c: char| c == q as char || matches!(c, '\r' | '\n'))
                            .unwrap_or_else(|| find_token_end(tail)),
                        None => find_token_end(tail),
                    };
                    if end > 0 && !tail[..end].starts_with(MASK) {
                        emit_mask(&mut out, &mut copied_up_to, s, j, j + end);
                        i = j + end;
                        continue;
                    }
                }
            }
        }

        // 5. Assignments (`=`, `:`) and `Authorization:` headers
        if b == b'=' || b == b':' {
            let mut key_end = i;
            while key_end > 0 && matches!(bytes[key_end - 1], b' ' | b'\t') {
                key_end -= 1;
            }
            if key_end > 0 && matches!(bytes[key_end - 1], b'"' | b'\'') {
                key_end -= 1;
            }
            let mut key_start = key_end;
            while key_start > 0
                && (is_ident_byte(bytes[key_start - 1]) || bytes[key_start - 1] == b'-')
            {
                key_start -= 1;
            }
            let key = &bytes[key_start..key_end];

            // 5a. `Authorization:` header (preserving `Bearer ` / `Basic ` scheme label)
            if b == b':' && eq_ascii_ci(key, b"authorization") {
                let mut j = i + 1;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                let quote = if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
                    let q = bytes[j];
                    j += 1;
                    Some(q)
                } else {
                    None
                };
                let tail = &s[j..];
                let end = match quote {
                    Some(q) => tail.find(q as char).unwrap_or(tail.len()),
                    None => tail
                        .find(|c: char| {
                            matches!(c, ',' | ';' | '}' | ')' | '"' | '\'' | '\r' | '\n')
                        })
                        .unwrap_or(tail.len()),
                };
                let val = &tail[..end];
                let val_bytes = val.as_bytes();
                let scheme_len = if starts_with_ascii_ci(val_bytes, b"bearer") {
                    Some(6)
                } else if starts_with_ascii_ci(val_bytes, b"basic") {
                    Some(5)
                } else {
                    None
                };

                if let Some(slen) = scheme_len {
                    let mut tok_off = slen;
                    while tok_off < val_bytes.len()
                        && matches!(val_bytes[tok_off], b' ' | b'\t')
                    {
                        tok_off += 1;
                    }
                    if tok_off > slen {
                        let tok_tail = &val[tok_off..];
                        let tok_end = find_token_end(tok_tail);
                        if tok_end > 0 && !tok_tail[..tok_end].starts_with(MASK) {
                            emit_mask(
                                &mut out,
                                &mut copied_up_to,
                                s,
                                j + tok_off,
                                j + tok_off + tok_end,
                            );
                        }
                        i = j + end;
                        continue;
                    }
                }

                if !val.is_empty() && val != MASK {
                    emit_mask(&mut out, &mut copied_up_to, s, j, j + end);
                }
                i = j + end;
                continue;
            }

            // 5b. Generic sensitive key assignment: `*_TOKEN=`, `*_SECRET=`, `*_API_KEY=`,
            // `password=`, `secret=`, `--token=`, `--password=`, JSON `"api_key": "..."`, etc.
            if is_sensitive_key(key) {
                let mut j = i + 1;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                let quote = if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
                    let q = bytes[j];
                    j += 1;
                    Some(q)
                } else {
                    None
                };
                let tail = &s[j..];
                let end = match quote {
                    Some(q) => tail
                        .find(|c: char| c == q as char || matches!(c, '\r' | '\n'))
                        .unwrap_or_else(|| find_token_end(tail)),
                    None => find_token_end(tail),
                };
                if end > 0 && !tail[..end].starts_with(MASK) {
                    emit_mask(&mut out, &mut copied_up_to, s, j, j + end);
                    i = j + end;
                    continue;
                }
            }
        }

        i += 1;
    }

    match out {
        None => Cow::Borrowed(s),
        Some(mut buf) => {
            buf.push_str(&s[copied_up_to..]);
            Cow::Owned(buf)
        }
    }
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
    fn ring_buffer_keeps_only_most_recent_lines_and_caps_line_length() {
        assert_eq!(DEFAULT_RING_CAPACITY, 200);
        assert_eq!(MAX_RING_LINE, 4 * 1024);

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

        // Oversized line is capped in ring buffer to <= MAX_RING_LINE + CUT.len()
        log.line("daemon", &"a".repeat(12_000));
        let capped = log.recent_lines(1);
        assert!(capped[0].len() <= MAX_RING_LINE + CUT.len());
        assert!(capped[0].ends_with(CUT));

        log.flush();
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
        log.flush();
        assert!(path.exists(), "active log file should exist");
        assert!(numbered(&path, 1).exists(), "daemon.log.1 should exist");
        assert!(numbered(&path, 2).exists(), "daemon.log.2 should exist");
        drop(log);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn redacts_tokens_and_keys() {
        let secrets = vec!["supersecretvalue".to_string(), "sec6ch".to_string(), "short".to_string()];
        assert_eq!(
            redact("Authorization: Bearer abc123", &secrets),
            "Authorization: Bearer [redacted]"
        );
        assert_eq!(redact("HF_TOKEN=hf_123456", &[]), "HF_TOKEN=[redacted]");
        assert_eq!(
            redact("leaked supersecretvalue and sec6ch but short stays", &secrets),
            "leaked [redacted] and [redacted] but short stays"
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

        // Env var assignments (specific + generic *_TOKEN, *_SECRET, *_API_KEY, password, secret)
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
        assert_eq!(
            redact("MY_CUSTOM_TOKEN=tok123 MY_APP_SECRET=sec456 OPENAI_API_KEY=key789", &[]),
            "MY_CUSTOM_TOKEN=[redacted] MY_APP_SECRET=[redacted] OPENAI_API_KEY=[redacted]"
        );
        assert_eq!(
            redact("password=hunter2 secret=topsecret passwd=\"my pass\"", &[]),
            "password=[redacted] secret=[redacted] passwd=\"[redacted]\""
        );

        // CLI flags (--token=, --password=, space-separated --token)
        assert_eq!(
            redact("cmd --token=abc123 --password=hunter2 --hf-token secret99", &[]),
            "cmd --token=[redacted] --password=[redacted] --hf-token [redacted]"
        );

        // Normal lines untouched (no false positives on URLs, counts, etc.)
        assert_eq!(
            redact("GET http://127.0.0.1:7860/api/health 200 max_tokens=512", &[]),
            "GET http://127.0.0.1:7860/api/health 200 max_tokens=512"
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
        log.flush();
        assert_eq!(fs::read_to_string(&victim).unwrap(), "untouched");
        drop(log);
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
        log.flush();
        assert!(!target_dir.join("daemon.log").exists());
        drop(log);
        let _ = fs::remove_dir_all(&dir);
    }
}
