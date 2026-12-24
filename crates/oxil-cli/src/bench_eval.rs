//! Deterministic quality verification gates for `oxil bench --eval` (zero extra deps).
//!
//! Runs 4 fast, objective, temperature-0 correctness probes against the active `oxil-server`:
//! 1. **Code Execution**: Python `merge_intervals` extracted & executed against real assertions.
//! 2. **Decimal Finance Math**: Multi-step decimal arithmetic catching 2/3-bit rounding slips.
//! 3. **Structured Tool Calling**: Strict JSON schema with real booleans (`verbose: true`),
//!    verifying non-empty `tool_calls` and zero raw `[TOOL_CALLS]` text leakage.
//! 4. **Mini-NIAH (~2K ctx)**: 2 unique nonced needles embedded in realistic code context.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Value, json};

use crate::bench_helpers::{chat_req, round1, unix_nonce};
use crate::client;
use crate::server::ServerConfig;
use crate::sse;

const EVAL_TIMEOUT: Duration = Duration::from_secs(180);

/// Single quality verification gate result.
#[derive(Debug, Clone, Serialize)]
pub struct EvalGate {
    /// Gate identifier (`code_exec`, `decimal_math`, `tool_json`, `mini_niah`).
    pub id: String,
    /// Human-readable label shown on TUI/Markdown cards.
    pub label: String,
    /// Whether the objective verification passed.
    pub passed: bool,
    /// Short diagnostic detail (e.g. `"5/5 assertions"`, `"2/2 needles"`, or error reason).
    pub detail: String,
    /// Latency in milliseconds.
    pub elapsed_ms: f64,
    /// Short SHA-256 prefix of the deterministic (`temp=0`) model output.
    pub output_sha16: String,
}

/// Aggregated deterministic quality verification report embedded in `BenchReport` & `--share`.
#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    /// Number of gates passed.
    pub passed: usize,
    /// Total gates executed.
    pub total: usize,
    /// `true` iff every gate passed (`passed == total && total > 0`).
    pub quality_verified: bool,
    /// Combined SHA-256 fingerprint across all gate outputs (verifiable determinism proof).
    pub output_proof_sha256: String,
    /// Individual gate outcomes.
    pub gates: Vec<EvalGate>,
}

/// Executes all 4 deterministic quality gates against the live `oxil-server`.
pub fn run_eval_gates(cfg: &ServerConfig, model_id: &str) -> Result<EvalReport, String> {
    eprintln!("\nRunning deterministic quality verification (`--eval`, 4 gates, temp=0.0)...");
    let nonce = unix_nonce();
    let gates = vec![
        gate_code_exec(cfg, model_id)?,
        gate_decimal_math(cfg, model_id)?,
        gate_tool_json(cfg, model_id)?,
        gate_mini_niah(cfg, model_id, nonce)?,
    ];
    for (idx, g) in gates.iter().enumerate() {
        let status = if g.passed { "PASS" } else { "FAIL" };
        eprintln!(
            "  [eval {}/{}] {:<24} {} | {} ({:.0} ms)",
            idx + 1,
            gates.len(),
            g.label,
            status,
            g.detail,
            g.elapsed_ms
        );
    }
    let passed = gates.iter().filter(|g| g.passed).count();
    let total = gates.len();
    let mut proof_input = String::new();
    for g in &gates {
        let _ = writeln!(proof_input, "{}:{}:{}", g.id, g.passed, g.output_sha16);
    }
    let output_proof_sha256 = sha256_hex(proof_input.as_bytes());
    Ok(EvalReport {
        passed,
        total,
        quality_verified: total > 0 && passed == total,
        output_proof_sha256,
        gates,
    })
}

fn gate_code_exec(cfg: &ServerConfig, model_id: &str) -> Result<EvalGate, String> {
    let t0 = Instant::now();
    let prompt = "Write a clean Python function `merge_intervals(intervals)` that merges all overlapping \
                  inclusive `[start, end]` intervals and returns a sorted list of merged `[start, end]` lists. \
                  Handle empty input and touching endpoints (e.g. `[1, 4]` and `[4, 5]` merge to `[1, 5]`). \
                  Return ONLY a single ```python ... ``` code block.";
    let payload = chat_req(
        model_id,
        &json!([{ "role": "user", "content": prompt }]),
        0.0,
        768,
    );
    let r = sse::post_chat_sse(&cfg.host, cfg.port, &payload, EVAL_TIMEOUT, |_| {})?;
    let code = extract_python_block(&r.content);
    let (passed, detail) = verify_merge_intervals_python(&code);
    let digest = sha256_hex(r.content.as_bytes());
    Ok(EvalGate {
        id: "code_exec".to_owned(),
        label: "Code Exec (Python)".to_owned(),
        passed,
        detail,
        elapsed_ms: round1(t0.elapsed().as_secs_f64() * 1000.0),
        output_sha16: digest[..16].to_owned(),
    })
}

fn gate_decimal_math(cfg: &ServerConfig, model_id: &str) -> Result<EvalGate, String> {
    let t0 = Instant::now();
    let prompt = "Compute consolidated EBITDA margin (%) rounded to 2 decimal places:\n\
                  - Cloud: Revenue $184.65M, EBITDA $41.22M\n\
                  - Data: Revenue $219.40M, EBITDA $53.75M\n\
                  - Edge: Revenue $147.85M, EBITDA $29.18M\n\
                  Show brief steps and end with `Answer: <number>` (exact numeric percentage, e.g. `Answer: 22.50`).";
    let payload = chat_req(
        model_id,
        &json!([{ "role": "user", "content": prompt }]),
        0.0,
        768,
    );
    let r = sse::post_chat_sse(&cfg.host, cfg.port, &payload, EVAL_TIMEOUT, |_| {})?;
    // Exact gold: (41.22 + 53.75 + 29.18) / (184.65 + 219.40 + 147.85) * 100 = 124.15 / 551.90 * 100 = 22.495017... -> 22.50
    let (passed, detail) = verify_decimal_answer(&r.content, 22.50, 0.02);
    let digest = sha256_hex(r.content.as_bytes());
    Ok(EvalGate {
        id: "decimal_math".to_owned(),
        label: "Finance Decimal Math".to_owned(),
        passed,
        detail,
        elapsed_ms: round1(t0.elapsed().as_secs_f64() * 1000.0),
        output_sha16: digest[..16].to_owned(),
    })
}

fn gate_tool_json(cfg: &ServerConfig, model_id: &str) -> Result<EvalGate, String> {
    let t0 = Instant::now();
    let payload = json!({
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": "Run tests for crate `oxil-models` with filter `fitq`, verbose set to true, and release set to false."
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Execute cargo tests for a workspace crate.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "crate": { "type": "string" },
                        "filter": { "type": "string" },
                        "verbose": { "type": "boolean" },
                        "release": { "type": "boolean" }
                    },
                    "required": ["crate", "verbose", "release"]
                }
            }
        }],
        "tool_choice": "required",
        "temperature": 0.0,
        "max_tokens": 256,
        "enable_thinking": false,
        "reasoning_effort": "low",
        "stream": false
    });
    let raw = post_chat_json(&cfg.host, cfg.port, &payload, EVAL_TIMEOUT)?;
    let (passed, detail) = verify_tool_call_response(&raw);
    let digest = sha256_hex(raw.as_bytes());
    Ok(EvalGate {
        id: "tool_json".to_owned(),
        label: "Tool-Call Schema JSON".to_owned(),
        passed,
        detail,
        elapsed_ms: round1(t0.elapsed().as_secs_f64() * 1000.0),
        output_sha16: digest[..16].to_owned(),
    })
}

fn gate_mini_niah(cfg: &ServerConfig, model_id: &str, nonce: u64) -> Result<EvalGate, String> {
    let t0 = Instant::now();
    let needle_a = format!("OXIL-EVAL-A-{:04X}", nonce & 0xFFFF);
    let needle_b = format!("OXIL-EVAL-B-{:04X}", (nonce >> 16) & 0xFFFF);
    let mut doc = String::with_capacity(9_500);
    doc.push_str("Inspect the service audit log below and extract the two exact audit nonces.\n\n");
    for i in 0..72usize {
        if i == 11 {
            let _ = writeln!(doc, "PRIMARY_AUDIT_TOKEN = \"{needle_a}\" // mandatory");
        } else if i == 47 {
            let _ = writeln!(doc, "SECONDARY_AUDIT_TOKEN = \"{needle_b}\" // mandatory");
        }
        let _ = writeln!(
            doc,
            "fn shard_slot_{i:02}(seq: usize, page: u32) -> u64 {{ ((seq as u64).wrapping_mul(31) ^ (page as u64)) & 0xFFFF }}"
        );
    }
    doc.push_str(
        "\nReply with ONLY the exact values of PRIMARY_AUDIT_TOKEN and SECONDARY_AUDIT_TOKEN separated by a single space.",
    );
    let payload = chat_req(
        model_id,
        &json!([{ "role": "user", "content": doc }]),
        0.0,
        128,
    );
    let r = sse::post_chat_sse(&cfg.host, cfg.port, &payload, EVAL_TIMEOUT, |_| {})?;
    let a_ok = r.content.contains(&needle_a);
    let b_ok = r.content.contains(&needle_b);
    let found = usize::from(a_ok) + usize::from(b_ok);
    let passed = found == 2;
    let detail = if passed {
        "2/2 needles".to_owned()
    } else {
        format!("{found}/2 needles (a={a_ok}, b={b_ok})")
    };
    let digest = sha256_hex(format!("{found}:{a_ok}:{b_ok}").as_bytes());
    Ok(EvalGate {
        id: "mini_niah".to_owned(),
        label: "Mini-NIAH (~2K ctx)".to_owned(),
        passed,
        detail,
        elapsed_ms: round1(t0.elapsed().as_secs_f64() * 1000.0),
        output_sha16: digest[..16].to_owned(),
    })
}

/// Formats the quality verification summary block for terminal display.
#[must_use]
pub fn format_eval_tui(report: &EvalReport) -> String {
    let mut out = String::new();
    let badge = if report.quality_verified {
        "QUALITY VERIFIED"
    } else {
        "QUALITY CHECK FAILED"
    };
    let _ = writeln!(
        out,
        "┌───────────────────────────────────────┬──────────────────────────┐"
    );
    let _ = writeln!(
        out,
        "│ {:<37} │ {:>24} │",
        format!("oxil Quality Evals ({}/{})", report.passed, report.total),
        badge
    );
    let _ = writeln!(
        out,
        "├───────────────────────────────────────┼──────────────────────────┤"
    );
    for g in &report.gates {
        let icon = if g.passed { "PASS" } else { "FAIL" };
        let val = format!("{icon} · {}", g.detail);
        let clipped: String = val.chars().take(24).collect();
        let _ = writeln!(out, "│ {:<37} │ {:>24} │", g.label, clipped);
    }
    let _ = writeln!(
        out,
        "├───────────────────────────────────────┴──────────────────────────┤"
    );
    let _ = writeln!(
        out,
        "│ proof_sha256={:<51} │",
        &report.output_proof_sha256[..32]
    );
    let _ = writeln!(
        out,
        "└──────────────────────────────────────────────────────────────────┘"
    );
    out
}

/// Formats quality gates as a Markdown table snippet.
#[must_use]
pub fn format_eval_markdown(report: &EvalReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n#### Quality Verification (`{}/{}` · `{}`)\n",
        report.passed,
        report.total,
        if report.quality_verified {
            "PASS"
        } else {
            "FAIL"
        }
    );
    let _ = writeln!(out, "| Quality Gate | Status | Detail |");
    let _ = writeln!(out, "| :--- | :---: | :--- |");
    for g in &report.gates {
        let st = if g.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(out, "| {} | `{st}` | `{}` |", g.label, g.detail);
    }
    out
}

fn post_chat_json(
    host: &str,
    port: u16,
    payload: &Value,
    timeout: Duration,
) -> Result<String, String> {
    let body = serde_json::to_vec(payload)
        .map_err(|e| format!("failed to serialize eval request: {e}"))?;
    let addr = client::resolve_addr(host, port)?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
        .map_err(|e| format!("cannot connect to {host}:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|()| stream.write_all(&body))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("HTTP write failed: {e}"))?;
    let mut resp = Vec::new();
    stream
        .read_to_end(&mut resp)
        .map_err(|e| format!("HTTP read failed: {e}"))?;
    let text = String::from_utf8_lossy(&resp);
    let Some((head, body_part)) = text.split_once("\r\n\r\n") else {
        return Err("malformed HTTP response from oxil-server".to_owned());
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("0");
    if status != "200" {
        return Err(format!(
            "HTTP {status} from /v1/chat/completions: {}",
            body_part.trim()
        ));
    }
    Ok(decode_chunked_if_needed(head, body_part))
}

fn decode_chunked_if_needed(head: &str, body: &str) -> String {
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });
    if !is_chunked {
        return body.to_owned();
    }
    let mut out = String::new();
    let mut rest = body;
    while let Some((sz_line, after)) = rest.split_once("\r\n") {
        let Ok(sz) = usize::from_str_radix(sz_line.trim(), 16) else {
            break;
        };
        if sz == 0 || after.len() < sz {
            break;
        }
        out.push_str(&after[..sz]);
        rest = after[sz..].strip_prefix("\r\n").unwrap_or(&after[sz..]);
    }
    out
}

pub(crate) fn extract_python_block(text: &str) -> String {
    if let Some(start) = text.find("```python") {
        let after = &text[start + 9..];
        let body = after.strip_prefix('\n').unwrap_or(after);
        if let Some(end) = body.find("```") {
            return body[..end].trim().to_owned();
        }
    }
    if let Some(start) = text.find("```") {
        let after = &text[start + 3..];
        let body = after.find('\n').map_or(after, |i| &after[i + 1..]);
        if let Some(end) = body.find("```") {
            return body[..end].trim().to_owned();
        }
    }
    text.trim().to_owned()
}

fn verify_merge_intervals_python(code: &str) -> (bool, String) {
    verify_merge_intervals_with_cmd("python3", code)
}

fn verify_merge_intervals_with_cmd(python_cmd: &str, code: &str) -> (bool, String) {
    if !code.contains("def merge_intervals") {
        return (false, "missing def merge_intervals".to_owned());
    }
    let harness = format!(
        "{code}\n\n\
         assert merge_intervals([]) == []\n\
         assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n\
         assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n\
         assert merge_intervals([[5, 7], [1, 3], [2, 6]]) == [[1, 7]]\n\
         assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]\n\
         print('OK')\n"
    );
    match Command::new(python_cmd).args(["-c", &harness]).output() {
        Ok(out) if out.status.success() => (true, "5/5 asserts".to_owned()),
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let last = err.lines().last().unwrap_or("python assert failed");
            (false, last.chars().take(24).collect())
        }
        Err(_) => (false, "python3 missing".to_owned()),
    }
}

pub(crate) fn verify_decimal_answer(text: &str, gold: f64, tol: f64) -> (bool, String) {
    let cleaned = text.replace("{,}", "").replace([',', '$', '%'], "");
    let mut last_num: Option<f64> = None;
    let mut cur = String::new();
    for ch in cleaned.chars() {
        if ch.is_ascii_digit() || ch == '.' || (ch == '-' && cur.is_empty()) {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.trim_end_matches('.').parse::<f64>() {
                last_num = Some(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty()
        && let Ok(v) = cur.trim_end_matches('.').parse::<f64>()
    {
        last_num = Some(v);
    }
    match last_num {
        Some(v) if (v - gold).abs() <= tol => (true, format!("{v:.2} == {gold:.2}")),
        Some(v) => (false, format!("got {v:.2}, want {gold:.2}")),
        None => (false, "no number found".to_owned()),
    }
}

pub(crate) fn verify_tool_call_response(raw_json: &str) -> (bool, String) {
    let Ok(val) = serde_json::from_str::<Value>(raw_json) else {
        return (false, "invalid response JSON".to_owned());
    };
    let Some(msg) = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
    else {
        return (false, "missing choices[0].message".to_owned());
    };
    if msg
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|s| s.contains("[TOOL_CALLS]") || s.contains("<atem:function_calls>"))
    {
        return (false, "raw tool tag leak".to_owned());
    }
    let Some(tc) = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    else {
        return (false, "empty tool_calls".to_owned());
    };
    let name = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if name != "run_tests" {
        return (false, format!("wrong fn: {name}"));
    }
    let raw_args = tc
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let Ok(args) = serde_json::from_str::<Value>(raw_args) else {
        return (false, "malformed tool args".to_owned());
    };
    let crate_ok = args.get("crate").and_then(Value::as_str) == Some("oxil-models");
    let verbose_ok = args.get("verbose").and_then(Value::as_bool) == Some(true);
    let release_ok = args.get("release").and_then(Value::as_bool) == Some(false);
    if crate_ok && verbose_ok && release_ok {
        (true, "strict JSON OK".to_owned())
    } else {
        (
            false,
            format!("args mismatch c={crate_ok} v={verbose_ok} r={release_ok}"),
        )
    }
}

/// Pure-Rust FIPS-180-4 SHA-256 hex digest (zero external dependencies).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub(crate) fn sha256_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = input.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, b) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*b);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn decimal_verifier_handles_latex_commas_and_rejects_slips() {
        assert!(verify_decimal_answer("EBITDA = 124.15 -> Answer: \\boxed{22.50%}", 22.50, 0.02).0);
        assert!(verify_decimal_answer("Final: $274{,}980.73", 274_980.73, 0.02).0);
        assert!(!verify_decimal_answer("Answer: 2.25%", 22.50, 0.02).0);
    }

    #[test]
    fn tool_call_verifier_enforces_real_booleans_and_rejects_raw_leaks() {
        let good = r#"{"choices":[{"message":{"content":null,"tool_calls":[{"function":{"name":"run_tests","arguments":"{\"crate\":\"oxil-models\",\"verbose\":true,\"release\":false}"}}]}}]}"#;
        assert!(verify_tool_call_response(good).0);

        let string_bool = r#"{"choices":[{"message":{"content":null,"tool_calls":[{"function":{"name":"run_tests","arguments":"{\"crate\":\"oxil-models\",\"verbose\":\"true\",\"release\":false}"}}]}}]}"#;
        assert!(!verify_tool_call_response(string_bool).0);

        let leaked = r#"{"choices":[{"message":{"content":"[TOOL_CALLS]run_tests[ARGS]{}","tool_calls":[]}}]}"#;
        assert!(!verify_tool_call_response(leaked).0);
    }

    #[test]
    fn python_code_verifier_executes_merge_intervals() {
        let resp = "```python\ndef merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals.sort()\n    out = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n```";
        let code = extract_python_block(resp);
        assert!(verify_merge_intervals_python(&code).0);
    }

    #[test]
    fn python_code_verifier_rejects_broken_code_and_fails_closed_without_python3() {
        let broken = "def merge_intervals(intervals):\n    return sorted(intervals)\n";
        assert!(!verify_merge_intervals_python(broken).0);

        let (ok, detail) = verify_merge_intervals_with_cmd("oxil-missing-python3-bin", broken);
        assert!(!ok, "must never pass broken code when python3 is missing");
        assert_eq!(detail, "python3 missing");

        let valid = "def merge_intervals(intervals):\n    intervals.sort()\n    out = []\n    for s, e in intervals:\n        if not out or s > out[-1][1]:\n            out.append([s, e])\n        else:\n            out[-1][1] = max(out[-1][1], e)\n    return out\n";
        let (ok_valid, detail_valid) =
            verify_merge_intervals_with_cmd("oxil-missing-python3-bin", valid);
        assert!(!ok_valid, "must fail closed without executing assertions");
        assert_eq!(detail_valid, "python3 missing");
    }

    #[test]
    fn eval_tui_card_is_aligned() {
        let rep = EvalReport {
            passed: 4,
            total: 4,
            quality_verified: true,
            output_proof_sha256: "a".repeat(64),
            gates: vec![EvalGate {
                id: "code_exec".to_owned(),
                label: "Code Exec (Python)".to_owned(),
                passed: true,
                detail: "5/5 asserts".to_owned(),
                elapsed_ms: 420.0,
                output_sha16: "0123456789abcdef".to_owned(),
            }],
        };
        let card = format_eval_tui(&rep);
        let w = card.lines().next().map_or(0, |l| l.chars().count());
        for line in card.lines() {
            assert_eq!(line.chars().count(), w, "misaligned row: {line}");
        }
    }
}
