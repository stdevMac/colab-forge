//! Live tray status polling against `GET http://127.0.0.1:<port>/api/tray-summary`,
//! plus loopback helpers for `POST /api/sessions/stop-all` and `GET /api/doctor`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::supervisor::Status as DaemonStatus;

pub const POLL_EVERY: Duration = Duration::from_secs(5);
const TRAY_FETCH_READ_TIMEOUT: Duration = Duration::from_secs(8);

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SessionSummary {
    pub name: String,
    pub recipe_id: String,
    pub kind: String,
    pub gpu: String,
    pub status: String,
    #[serde(default)]
    pub last_activity_at: String,
    #[serde(default)]
    pub idle_timeout_sec: f64,
    #[serde(default)]
    pub idle_deadline_at: Option<String>,
    #[serde(default)]
    pub in_flight_requests: Option<u32>,
    #[serde(default)]
    pub estimated_cu_spent: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TraySummary {
    /// `"idle" | "active" | "error"`
    pub status: String,
    pub balance_cu: f64,
    pub burn_rate_cu_hr: f64,
    pub active_sessions_count: usize,
    pub active_jobs_count: usize,
    #[serde(default, rename = "orphansCount")]
    pub orphans_count: Option<u32>,
    #[serde(default, rename = "usageError")]
    pub usage_error: Option<String>,
    #[serde(default)]
    pub sessions: Vec<SessionSummary>,
    #[serde(default)]
    pub checked_at: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct StopAllResponse {
    #[serde(default)]
    pub stopped: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayVisual {
    Starting,
    Idle,
    Active,
    Attention,
}

/// Perform a loopback HTTP/1.0 request (no chunked transfer encoding).
fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    read_timeout: Duration,
) -> Option<String> {
    if port == 0 {
        return None;
    }
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    let _ = stream.set_read_timeout(Some(read_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!(
            "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
        )
    };
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    let _ = stream.take(512 * 1024).read_to_end(&mut buf);
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn split_http_ok_body(raw: &str) -> Option<&str> {
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .or_else(|| raw.split_once("\n\n"))?;
    let status = head.lines().next()?;
    if status.starts_with("HTTP/1.1 200") || status.starts_with("HTTP/1.0 200") {
        Some(body.trim())
    } else {
        None
    }
}

pub fn parse_tray_summary_response(raw: &str) -> Option<TraySummary> {
    let body = split_http_ok_body(raw)?;
    serde_json::from_str(body).ok()
}

pub fn parse_stop_all_response(raw: &str) -> Option<StopAllResponse> {
    let body = split_http_ok_body(raw)?;
    serde_json::from_str(body).ok()
}

/// Poll `GET http://127.0.0.1:<port>/api/tray-summary`.
pub fn fetch_tray_summary(port: u16) -> Option<TraySummary> {
    let raw = http_request(
        port,
        "GET",
        "/api/tray-summary",
        None,
        TRAY_FETCH_READ_TIMEOUT,
    )?;
    parse_tray_summary_response(&raw)
}

/// Invoke `POST http://127.0.0.1:<port>/api/sessions/stop-all`.
pub fn stop_all_gpus(port: u16) -> Result<StopAllResponse, String> {
    let raw = http_request(
        port,
        "POST",
        "/api/sessions/stop-all",
        Some("{}"),
        Duration::from_secs(30),
    )
    .ok_or_else(|| "Could not reach local colab-forge daemon.".to_string())?;
    parse_stop_all_response(&raw)
        .ok_or_else(|| "Unexpected response from /api/sessions/stop-all.".to_string())
}

/// Format the live tray menu header line from daemon state + latest `TraySummary`.
pub fn format_status_line(
    daemon_status: &DaemonStatus,
    summary: Option<&TraySummary>,
    now_unix_secs: i64,
) -> String {
    match daemon_status {
        DaemonStatus::Starting => "Starting colab-forge…".to_string(),
        DaemonStatus::Stopped => "Offline · Daemon stopped".to_string(),
        DaemonStatus::Attention(reason) => format!("Attention · {reason}"),
        DaemonStatus::Running => match summary {
            Some(s) => format_summary_line(s, now_unix_secs),
            None => "Online · Checking Colab status…".to_string(),
        },
    }
}

/// Choose the tray icon variant for the current daemon + summary state.
pub fn select_visual(daemon_status: &DaemonStatus, summary: Option<&TraySummary>) -> TrayVisual {
    match daemon_status {
        DaemonStatus::Starting | DaemonStatus::Stopped => TrayVisual::Starting,
        DaemonStatus::Attention(_) => TrayVisual::Attention,
        DaemonStatus::Running => match summary {
            Some(s) if s.status == "error" || s.orphans_count.unwrap_or(0) > 0 => {
                TrayVisual::Attention
            }
            Some(s)
                if s.status == "active"
                    || s.active_sessions_count > 0
                    || s.active_jobs_count > 0 =>
            {
                TrayVisual::Active
            }
            _ => TrayVisual::Idle,
        },
    }
}

/// Whether the "Stop All GPUs" tray item should be enabled.
pub fn should_enable_stop_all(
    daemon_status: &DaemonStatus,
    summary: Option<&TraySummary>,
) -> bool {
    if *daemon_status != DaemonStatus::Running {
        return false;
    }
    match summary {
        Some(s) => {
            s.status == "active"
                || s.status == "error"
                || s.active_sessions_count > 0
                || s.active_jobs_count > 0
                || s.orphans_count.unwrap_or(0) > 0
        }
        None => true,
    }
}

/// Label for the "Stop All GPUs" tray menu item, highlighting any orphaned GPUs.
pub fn format_stop_all_label(summary: Option<&TraySummary>) -> String {
    let orphans = summary.and_then(|s| s.orphans_count).unwrap_or(0);
    if orphans > 0 {
        let unit = if orphans == 1 { "orphan" } else { "orphans" };
        format!("Stop All GPUs (⚠ {orphans} {unit})")
    } else {
        "Stop All GPUs".to_string()
    }
}

fn format_orphans_badge(count: u32) -> String {
    let unit = if count == 1 { "GPU" } else { "GPUs" };
    format!("⚠ {count} orphaned Colab {unit}")
}

fn truncate_inline(text: &str, max_chars: usize) -> String {
    let first_line = text.lines().next().unwrap_or("").trim();
    if first_line.chars().count() <= max_chars {
        return first_line.to_string();
    }
    let mut out: String = first_line.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Format a `TraySummary` into a concise human-readable tray menu status line.
///
/// Examples:
/// - `Idle · 999.8 CU (0.00/hr)`
/// - `Active · 1 GPU · 2.33 CU/hr · 8m left`
/// - `Active · 2 GPUs · 4.66 CU/hr · 5m left`
/// - `Active · 1 job · 2.33 CU/hr`
/// - `⚠ 2 orphaned Colab GPUs · 999.8 CU (4.66/hr)`
/// - `Error · Colab usage unavailable`
pub fn format_summary_line(summary: &TraySummary, now_unix_secs: i64) -> String {
    let orphans = summary.orphans_count.unwrap_or(0);

    if summary.status == "error" {
        let mut parts = Vec::new();
        if summary.active_sessions_count > 0 {
            let gpu_word = if summary.active_sessions_count == 1 {
                "GPU"
            } else {
                "GPUs"
            };
            parts.push(format!(
                "Error · {} {gpu_word} active · Usage check failed",
                summary.active_sessions_count
            ));
        } else if let Some(err) = summary
            .usage_error
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(format!("Error · {}", truncate_inline(err, 64)));
        } else {
            parts.push("Error · Colab usage unavailable".to_string());
        }
        if orphans > 0 {
            parts.push(format_orphans_badge(orphans));
        }
        return parts.join(" · ");
    }

    if summary.status == "active"
        || summary.active_sessions_count > 0
        || summary.active_jobs_count > 0
    {
        let mut parts = vec!["Active".to_string()];
        if summary.active_sessions_count > 0 {
            let unit = if summary.active_sessions_count == 1 {
                "GPU"
            } else {
                "GPUs"
            };
            parts.push(format!("{} {unit}", summary.active_sessions_count));
        } else if summary.active_jobs_count > 0 {
            let unit = if summary.active_jobs_count == 1 {
                "job"
            } else {
                "jobs"
            };
            parts.push(format!("{} {unit}", summary.active_jobs_count));
        }

        parts.push(format!("{:.2} CU/hr", summary.burn_rate_cu_hr));

        let any_busy = summary.sessions.iter().any(|s| {
            matches!(s.status.as_str(), "ready" | "provisioning" | "bootstrapping")
                && s.in_flight_requests.unwrap_or(0) > 0
        });
        if let Some(remaining_secs) = shortest_idle_remaining_secs(&summary.sessions, now_unix_secs)
        {
            parts.push(format_countdown(remaining_secs));
        } else if any_busy {
            parts.push("busy".to_string());
        }
        if orphans > 0 {
            parts.push(format_orphans_badge(orphans));
        }
        return parts.join(" · ");
    }

    if orphans > 0 {
        return format!(
            "{} · {:.1} CU ({:.2}/hr)",
            format_orphans_badge(orphans),
            summary.balance_cu,
            summary.burn_rate_cu_hr
        );
    }

    format!(
        "Idle · {:.1} CU ({:.2}/hr)",
        summary.balance_cu, summary.burn_rate_cu_hr
    )
}

pub fn format_tooltip(status_line: &str) -> String {
    format!("Colab Forge — {status_line}")
}

pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn shortest_idle_remaining_secs(sessions: &[SessionSummary], now_unix_secs: i64) -> Option<i64> {
    sessions
        .iter()
        .filter(|s| {
            matches!(s.status.as_str(), "ready" | "provisioning" | "bootstrapping")
                && s.in_flight_requests.unwrap_or(0) == 0
        })
        .filter_map(|s| {
            let expires_at = s
                .idle_deadline_at
                .as_deref()
                .and_then(parse_iso8601_utc)
                .or_else(|| {
                    if s.idle_timeout_sec > 0.0 {
                        let last_activity = parse_iso8601_utc(&s.last_activity_at)?;
                        Some(last_activity + s.idle_timeout_sec.round() as i64)
                    } else {
                        None
                    }
                })?;
            Some((expires_at - now_unix_secs).max(0))
        })
        .min()
}

pub fn format_countdown(remaining_secs: i64) -> String {
    if remaining_secs <= 0 {
        return "<1m left".to_string();
    }
    if remaining_secs < 60 {
        return "<1m left".to_string();
    }
    let total_mins = (remaining_secs + 30) / 60;
    if total_mins < 60 {
        format!("{total_mins}m left")
    } else {
        let hours = total_mins / 60;
        let mins = total_mins % 60;
        if mins == 0 {
            format!("{hours}h left")
        } else {
            format!("{hours}h {mins}m left")
        }
    }
}

/// Parse an ISO-8601 UTC timestamp like `2026-11-26T12:34:56.789Z` into Unix seconds.
pub fn parse_iso8601_utc(input: &str) -> Option<i64> {
    let trimmed = input.trim();
    let trimmed = trimmed.strip_suffix('Z').or_else(|| trimmed.strip_suffix('z'))?;
    let (date_part, time_part) = trimmed.split_once('T')?;
    let mut date_it = date_part.split('-');
    let year: i64 = date_it.next()?.parse().ok()?;
    let month: u32 = date_it.next()?.parse().ok()?;
    let day: u32 = date_it.next()?.parse().ok()?;
    if date_it.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    let time_no_frac = time_part.split('.').next()?;
    let mut time_it = time_no_frac.split(':');
    let hour: i64 = time_it.next()?.parse().ok()?;
    let minute: i64 = time_it.next()?.parse().ok()?;
    let second: i64 = time_it.next()?.parse().ok()?;
    if time_it.next().is_some()
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let days = days_from_civil(year, month, day);
    Some(days * 86_400 + hour * 3600 + minute * 60 + second)
}

/// Howard Hinnant's civil-to-days algorithm (inverse of `logs::civil_from_days`).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_ok(body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}"
        )
    }

    #[test]
    fn parses_and_formats_idle_tray_summary() {
        let raw = http_ok(
            r#"{"status":"idle","balanceCu":999.82,"burnRateCuHr":0,"activeSessionsCount":0,"activeJobsCount":0,"sessions":[],"checkedAt":"2026-11-26T12:00:00.000Z"}"#,
        );
        let summary = parse_tray_summary_response(&raw).expect("valid idle summary");
        assert_eq!(summary.status, "idle");
        assert_eq!(
            format_summary_line(&summary, 1_795_694_400),
            "Idle · 999.8 CU (0.00/hr)"
        );
        assert_eq!(
            select_visual(&DaemonStatus::Running, Some(&summary)),
            TrayVisual::Idle
        );
    }

    #[test]
    fn parses_and_formats_active_gpu_summary_with_countdown() {
        let raw = http_ok(
            r#"{
              "status": "active",
              "balanceCu": 995.4,
              "burnRateCuHr": 2.33,
              "activeSessionsCount": 1,
              "activeJobsCount": 0,
              "sessions": [
                {
                  "name": "cf-image-flux-abc123",
                  "recipeId": "image-flux",
                  "kind": "service",
                  "gpu": "L4",
                  "status": "ready",
                  "localPort": 41234,
                  "remotePort": 8090,
                  "startedAt": "2026-11-26T12:00:00.000Z",
                  "lastActivityAt": "2026-11-26T12:02:00.000Z",
                  "idleTimeoutSec": 600,
                  "estimatedCuSpent": 0.12,
                  "endpoint": "http://127.0.0.1:41234",
                  "urls": {}
                }
              ],
              "checkedAt": "2026-11-26T12:04:00.000Z"
            }"#,
        );
        let summary = parse_tray_summary_response(&raw).expect("valid active summary");
        let now = parse_iso8601_utc("2026-11-26T12:04:00.000Z").unwrap();
        // lastActivityAt = 12:02, timeout = 600s -> expires at 12:12 -> 8m left
        assert_eq!(
            format_summary_line(&summary, now),
            "Active · 1 GPU · 2.33 CU/hr · 8m left"
        );
        assert_eq!(
            select_visual(&DaemonStatus::Running, Some(&summary)),
            TrayVisual::Active
        );
    }

    #[test]
    fn formats_multiple_gpus_jobs_error_and_offline_states() {
        let now = parse_iso8601_utc("2026-11-26T12:05:00.000Z").unwrap();
        let multi = TraySummary {
            status: "active".into(),
            balance_cu: 900.0,
            burn_rate_cu_hr: 4.66,
            active_sessions_count: 2,
            active_jobs_count: 1,
            orphans_count: None,
            usage_error: None,
            sessions: vec![
                SessionSummary {
                    name: "s1".into(),
                    recipe_id: "image-flux".into(),
                    kind: "service".into(),
                    gpu: "L4".into(),
                    status: "ready".into(),
                    last_activity_at: "2026-11-26T12:00:00.000Z".into(),
                    idle_timeout_sec: 600.0,
                    idle_deadline_at: None,
                    in_flight_requests: None,
                    estimated_cu_spent: 0.2,
                },
                SessionSummary {
                    name: "s2".into(),
                    recipe_id: "voice-tts".into(),
                    kind: "service".into(),
                    gpu: "T4".into(),
                    status: "ready".into(),
                    last_activity_at: "2026-11-26T12:04:00.000Z".into(),
                    idle_timeout_sec: 600.0,
                    idle_deadline_at: None,
                    in_flight_requests: None,
                    estimated_cu_spent: 0.1,
                },
            ],
            checked_at: "2026-11-26T12:05:00.000Z".into(),
        };
        // Shortest countdown is s1: expires at 12:10 -> 5m left
        assert_eq!(
            format_summary_line(&multi, now),
            "Active · 2 GPUs · 4.66 CU/hr · 5m left"
        );

        let job_only = TraySummary {
            status: "active".into(),
            balance_cu: 900.0,
            burn_rate_cu_hr: 8.16,
            active_sessions_count: 0,
            active_jobs_count: 1,
            orphans_count: Some(0),
            usage_error: None,
            sessions: vec![],
            checked_at: String::new(),
        };
        assert_eq!(
            format_summary_line(&job_only, now),
            "Active · 1 job · 8.16 CU/hr"
        );

        let err = TraySummary {
            status: "error".into(),
            balance_cu: 0.0,
            burn_rate_cu_hr: 0.0,
            active_sessions_count: 0,
            active_jobs_count: 0,
            orphans_count: None,
            usage_error: None,
            sessions: vec![],
            checked_at: String::new(),
        };
        assert_eq!(
            format_summary_line(&err, now),
            "Error · Colab usage unavailable"
        );
        assert_eq!(
            select_visual(&DaemonStatus::Running, Some(&err)),
            TrayVisual::Attention
        );

        assert_eq!(
            format_status_line(&DaemonStatus::Starting, None, now),
            "Starting colab-forge…"
        );
        assert_eq!(
            format_status_line(&DaemonStatus::Stopped, None, now),
            "Offline · Daemon stopped"
        );
        assert_eq!(
            format_status_line(&DaemonStatus::Attention("restarting in 2 s".into()), None, now),
            "Attention · restarting in 2 s"
        );
    }

    #[test]
    fn rejects_invalid_http_and_parses_stop_all() {
        assert!(parse_tray_summary_response("HTTP/1.1 500 Error\r\n\r\n{}").is_none());
        assert!(parse_tray_summary_response(&http_ok("not-json")).is_none());
        assert!(parse_tray_summary_response("").is_none());

        let stopped = parse_stop_all_response(&http_ok(r#"{"stopped":["cf-flux-1","cf-tts-2"]}"#))
            .expect("valid stop-all response");
        assert_eq!(stopped.stopped, vec!["cf-flux-1", "cf-tts-2"]);
    }

    #[test]
    fn iso8601_and_countdown_edge_cases() {
        assert_eq!(parse_iso8601_utc("1970-01-01T00:00:00.000Z"), Some(0));
        assert_eq!(parse_iso8601_utc("2000-02-29T00:00:00Z"), Some(951_782_400));
        assert!(parse_iso8601_utc("invalid").is_none());

        assert_eq!(format_countdown(0), "<1m left");
        assert_eq!(format_countdown(45), "<1m left");
        assert_eq!(format_countdown(480), "8m left");
        assert_eq!(format_countdown(3600), "1h left");
        assert_eq!(format_countdown(4500), "1h 15m left");
    }

    #[test]
    fn parses_orphans_and_usage_error_and_enables_stop_all() {
        let now = parse_iso8601_utc("2026-11-26T12:05:00.000Z").unwrap();

        // Idle with 0 orphans disables Stop All GPUs
        let idle = parse_tray_summary_response(&http_ok(
            r#"{"status":"idle","balanceCu":999.0,"burnRateCuHr":0,"activeSessionsCount":0,"activeJobsCount":0,"orphansCount":0,"sessions":[],"checkedAt":"2026-11-26T12:05:00.000Z"}"#,
        ))
        .expect("idle with zero orphans");
        assert_eq!(idle.orphans_count, Some(0));
        assert!(!should_enable_stop_all(&DaemonStatus::Running, Some(&idle)));
        assert_eq!(format_stop_all_label(Some(&idle)), "Stop All GPUs");

        // Idle with 2 orphaned Colab GPUs: surfaces warning in status/tooltip, attention visual, enables Stop All GPUs
        let orphaned = parse_tray_summary_response(&http_ok(
            r#"{"status":"idle","balanceCu":995.2,"burnRateCuHr":4.66,"activeSessionsCount":0,"activeJobsCount":0,"orphansCount":2,"sessions":[],"checkedAt":"2026-11-26T12:05:00.000Z"}"#,
        ))
        .expect("idle with orphans");
        assert_eq!(orphaned.orphans_count, Some(2));
        let line = format_summary_line(&orphaned, now);
        assert_eq!(line, "⚠ 2 orphaned Colab GPUs · 995.2 CU (4.66/hr)");
        assert_eq!(
            format_tooltip(&line),
            "Colab Forge — ⚠ 2 orphaned Colab GPUs · 995.2 CU (4.66/hr)"
        );
        assert_eq!(
            select_visual(&DaemonStatus::Running, Some(&orphaned)),
            TrayVisual::Attention
        );
        assert!(should_enable_stop_all(
            &DaemonStatus::Running,
            Some(&orphaned)
        ));
        assert!(!should_enable_stop_all(
            &DaemonStatus::Stopped,
            Some(&orphaned)
        ));
        assert_eq!(
            format_stop_all_label(Some(&orphaned)),
            "Stop All GPUs (⚠ 2 orphans)"
        );

        // Error state with usageError + 1 orphan
        let err_with_orphan = parse_tray_summary_response(&http_ok(
            r#"{"status":"error","balanceCu":0,"burnRateCuHr":0,"activeSessionsCount":0,"activeJobsCount":0,"orphansCount":1,"usageError":"colab auth expired","sessions":[],"checkedAt":"2026-11-26T12:05:00.000Z"}"#,
        ))
        .expect("error with usageError and orphan");
        assert_eq!(
            err_with_orphan.usage_error.as_deref(),
            Some("colab auth expired")
        );
        assert_eq!(
            format_summary_line(&err_with_orphan, now),
            "Error · colab auth expired · ⚠ 1 orphaned Colab GPU"
        );
        assert!(should_enable_stop_all(
            &DaemonStatus::Running,
            Some(&err_with_orphan)
        ));
        assert_eq!(
            format_stop_all_label(Some(&err_with_orphan)),
            "Stop All GPUs (⚠ 1 orphan)"
        );
    }

    #[test]
    fn prefers_idle_deadline_at_and_handles_in_flight_requests() {
        assert_eq!(TRAY_FETCH_READ_TIMEOUT, Duration::from_secs(8));

        let now = parse_iso8601_utc("2026-11-26T12:05:00.000Z").unwrap();

        // Extended session: lastActivityAt + idleTimeoutSec would be 12:10 (5m left),
        // but idleDeadlineAt is 12:20 (15m left).
        let extended = parse_tray_summary_response(&http_ok(
            r#"{
              "status": "active",
              "balanceCu": 990.0,
              "burnRateCuHr": 2.33,
              "activeSessionsCount": 1,
              "activeJobsCount": 0,
              "sessions": [
                {
                  "name": "cf-llm-1",
                  "recipeId": "llm-serve",
                  "kind": "service",
                  "gpu": "L4",
                  "status": "ready",
                  "lastActivityAt": "2026-11-26T12:00:00.000Z",
                  "idleTimeoutSec": 600,
                  "idleDeadlineAt": "2026-11-26T12:20:00.000Z",
                  "inFlightRequests": 0,
                  "estimatedCuSpent": 0.2
                }
              ],
              "checkedAt": "2026-11-26T12:05:00.000Z"
            }"#,
        ))
        .expect("extended summary");
        assert_eq!(
            extended.sessions[0].idle_deadline_at.as_deref(),
            Some("2026-11-26T12:20:00.000Z")
        );
        assert_eq!(extended.sessions[0].in_flight_requests, Some(0));
        assert_eq!(
            format_summary_line(&extended, now),
            "Active · 1 GPU · 2.33 CU/hr · 15m left"
        );

        // Session with inFlightRequests > 0 and an expired idleDeadlineAt shows "busy" instead of "<1m left".
        let busy = parse_tray_summary_response(&http_ok(
            r#"{
              "status": "active",
              "balanceCu": 990.0,
              "burnRateCuHr": 2.33,
              "activeSessionsCount": 1,
              "activeJobsCount": 0,
              "sessions": [
                {
                  "name": "cf-llm-1",
                  "recipeId": "llm-serve",
                  "kind": "service",
                  "gpu": "L4",
                  "status": "ready",
                  "lastActivityAt": "2026-11-26T11:50:00.000Z",
                  "idleTimeoutSec": 600,
                  "idleDeadlineAt": "2026-11-26T12:00:00.000Z",
                  "inFlightRequests": 2,
                  "estimatedCuSpent": 0.4
                }
              ],
              "checkedAt": "2026-11-26T12:05:00.000Z"
            }"#,
        ))
        .expect("busy summary");
        assert_eq!(
            shortest_idle_remaining_secs(&busy.sessions, now),
            None
        );
        assert_eq!(
            format_summary_line(&busy, now),
            "Active · 1 GPU · 2.33 CU/hr · busy"
        );

        // Mixed sessions: one busy (expired) and one idle with 7m remaining shows 7m left.
        let mixed = TraySummary {
            status: "active".into(),
            balance_cu: 980.0,
            burn_rate_cu_hr: 4.66,
            active_sessions_count: 2,
            active_jobs_count: 0,
            orphans_count: None,
            usage_error: None,
            sessions: vec![
                busy.sessions[0].clone(),
                SessionSummary {
                    name: "cf-tts-1".into(),
                    recipe_id: "voice-tts".into(),
                    kind: "service".into(),
                    gpu: "T4".into(),
                    status: "ready".into(),
                    last_activity_at: "2026-11-26T12:02:00.000Z".into(),
                    idle_timeout_sec: 600.0,
                    idle_deadline_at: Some("not-a-timestamp".into()),
                    in_flight_requests: Some(0),
                    estimated_cu_spent: 0.1,
                },
            ],
            checked_at: "2026-11-26T12:05:00.000Z".into(),
        };
        // Unparseable idleDeadlineAt falls back cleanly to lastActivityAt (12:02) + 600s = 12:12 -> 7m left
        assert_eq!(
            format_summary_line(&mixed, now),
            "Active · 2 GPUs · 4.66 CU/hr · 7m left"
        );
    }
}
