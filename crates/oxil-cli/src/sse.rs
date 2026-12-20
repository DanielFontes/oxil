//! Zero-dependency streaming HTTP/1.1 SSE client and RFC 4648 base64 encoder.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::client;

/// Streamed token delta emitted by `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delta<'a> {
    /// Reasoning / `<think>` token text.
    Reasoning(&'a str),
    /// Visible assistant response text.
    Content(&'a str),
}

/// Completed stream metrics returned by [`post_chat_sse`].
#[derive(Debug, Clone)]
pub struct StreamResult {
    /// Accumulated assistant visible content.
    pub content: String,
    /// Prompt token count from final `usage` chunk.
    pub prompt_tokens: usize,
    /// Completion token count from final `usage` chunk.
    pub completion_tokens: usize,
    /// Measured time-to-first-token in milliseconds.
    pub ttft_ms: f64,
    /// Decode throughput in tokens/sec (`(comp - 1) / (total - ttft)`).
    pub tok_s: f64,
}

/// Sends a streaming `POST /v1/chat/completions` request and invokes `on_delta` per SSE event.
pub fn post_chat_sse<F>(
    host: &str,
    port: u16,
    payload: &Value,
    timeout: Duration,
    mut on_delta: F,
) -> Result<StreamResult, String>
where
    F: FnMut(Delta<'_>),
{
    let mut body_obj = payload
        .as_object()
        .cloned()
        .ok_or_else(|| "request payload must be a JSON object".to_owned())?;
    body_obj.insert("stream".to_owned(), Value::Bool(true));
    body_obj
        .entry("stream_options".to_owned())
        .or_insert_with(|| serde_json::json!({ "include_usage": true }));
    let body = serde_json::to_vec(&Value::Object(body_obj))
        .map_err(|e| format!("failed to serialize request: {e}"))?;

    let addr = client::resolve_addr(host, port)?;
    let t0 = Instant::now();
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
        .map_err(|e| format!("cannot connect to {host}:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let header = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Content-Type: application/json\r\n\
         Accept: text/event-stream\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(&body))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("HTTP write failed: {e}"))?;

    consume_http_sse(BufReader::new(stream), t0, &mut on_delta)
}

fn consume_http_sse<R, F>(
    mut reader: BufReader<R>,
    t0: Instant,
    on_delta: &mut F,
) -> Result<StreamResult, String>
where
    R: Read,
    F: FnMut(Delta<'_>),
{
    let (status_code, status_line, is_chunked) = read_headers(&mut reader)?;
    if !(200..300).contains(&status_code) {
        let mut err_body = String::new();
        let _ = reader.take(2048).read_to_string(&mut err_body);
        return Err(format!(
            "HTTP {status_code} ({status_line}): {}",
            err_body.trim()
        ));
    }

    if is_chunked {
        let chunked = ChunkedReader::new(reader);
        read_sse_lines(BufReader::new(chunked), t0, on_delta)
    } else {
        read_sse_lines(reader, t0, on_delta)
    }
}

fn read_headers<R: BufRead>(reader: &mut R) -> Result<(u16, String, bool), String> {
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("failed reading HTTP status: {e}"))?;
    let trimmed = status_line.trim().to_owned();
    let code = trimmed
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading HTTP headers: {e}"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if line
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            is_chunked = true;
        }
    }
    Ok((code, trimmed, is_chunked))
}

#[allow(clippy::cast_precision_loss)]
fn read_sse_lines<R: BufRead, F: FnMut(Delta<'_>)>(
    mut reader: R,
    t0: Instant,
    on_delta: &mut F,
) -> Result<StreamResult, String> {
    let mut content = String::new();
    let mut ttft_ms: Option<f64> = None;
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut server_decode_tok_s: Option<f64> = None;
    let mut saw_done = false;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("SSE stream read failed: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        let Ok(ev) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if let Some(err) = ev.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map_or_else(|| err.to_string(), str::to_owned);
            return Err(format!("server error: {msg}"));
        }
        if let Some(usage) = ev.get("usage").and_then(Value::as_object) {
            if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                prompt_tokens = usize::try_from(p).unwrap_or(usize::MAX);
            }
            if let Some(c) = usage.get("completion_tokens").and_then(Value::as_u64) {
                completion_tokens = usize::try_from(c).unwrap_or(usize::MAX);
            }
        }
        if let Some(dt) = ev
            .get("x_oxil")
            .and_then(|x| x.get("decode_tok_s"))
            .and_then(Value::as_f64)
            && dt > 0.0
        {
            server_decode_tok_s = Some(dt);
        }
        if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
            for ch in choices {
                let Some(delta) = ch.get("delta") else {
                    continue;
                };
                if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str)
                    && !r.is_empty()
                {
                    ttft_ms.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1000.0);
                    on_delta(Delta::Reasoning(r));
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    ttft_ms.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1000.0);
                    content.push_str(c);
                    on_delta(Delta::Content(c));
                }
            }
        }
    }

    if !saw_done && prompt_tokens == 0 && completion_tokens == 0 && content.is_empty() {
        return Err(
            "SSE stream ended without output or [DONE] (inspect ~/.cache/oxil-hypic/server.log)"
                .to_owned(),
        );
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft = ttft_ms.unwrap_or(total_ms);
    let gen_secs = ((total_ms - ttft).max(1.0)) / 1000.0;
    let client_tok_s = if completion_tokens > 1 {
        (completion_tokens - 1) as f64 / gen_secs
    } else {
        0.0
    };
    let tok_s = server_decode_tok_s.unwrap_or(client_tok_s);
    Ok(StreamResult {
        content,
        prompt_tokens,
        completion_tokens,
        ttft_ms: ttft,
        tok_s,
    })
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` decoder yielding bytes immediately per chunk.
struct ChunkedReader<R> {
    inner: R,
    remaining: usize,
    done: bool,
}

impl<R> ChunkedReader<R> {
    const fn new(inner: R) -> Self {
        Self {
            inner,
            remaining: 0,
            done: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        while self.remaining == 0 {
            let mut size_line = String::new();
            let n = self.inner.read_line(&mut size_line)?;
            if n == 0 {
                self.done = true;
                return Ok(0);
            }
            let hex = size_line.split(';').next().unwrap_or("").trim();
            if hex.is_empty() {
                continue;
            }
            let size = usize::from_str_radix(hex, 16).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad chunk size '{hex}': {e}"),
                )
            })?;
            if size == 0 {
                self.done = true;
                return Ok(0);
            }
            self.remaining = size;
        }
        let want = buf.len().min(self.remaining);
        let got = self.inner.read(&mut buf[..want])?;
        if got == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining -= got;
        if self.remaining == 0 {
            let mut crlf = [0u8; 2];
            let _ = self.inner.read_exact(&mut crlf);
        }
        Ok(got)
    }
}

/// Standard RFC 4648 base64 encoder (zero dependencies) for `--image` data URIs.
pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = usize::from(chunk[0]);
        let b1 = usize::from(*chunk.get(1).unwrap_or(&0));
        let b2 = usize::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[(n >> 18) & 0x3f]));
        out.push(char::from(TABLE[(n >> 12) & 0x3f]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[(n >> 6) & 0x3f]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[n & 0x3f]));
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumes_chunked_sse_events_and_usage() {
        let ev1 = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n";
        let ev2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n";
        let ev3 = "data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":3}}\n\ndata: [DONE]\n\n";
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n\
             {:x}\r\n{ev1}\r\n{:x}\r\n{ev2}\r\n{:x}\r\n{ev3}\r\n0\r\n\r\n",
            ev1.len(),
            ev2.len(),
            ev3.len()
        );
        let mut seen = Vec::new();
        let res = consume_http_sse(
            BufReader::new(raw.as_bytes()),
            Instant::now(),
            &mut |d| match d {
                Delta::Reasoning(s) => seen.push(format!("R:{s}")),
                Delta::Content(s) => seen.push(format!("C:{s}")),
            },
        );
        assert!(res.is_ok());
        if let Ok(res) = res {
            assert_eq!(res.content, "Hello world");
            assert_eq!(res.prompt_tokens, 10);
            assert_eq!(res.completion_tokens, 3);
            assert_eq!(seen, vec!["R:think", "C:Hello ", "C:world"]);
        }
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn surfaces_sse_error_event_and_rejects_empty_truncated_stream() {
        let err_frame = "data: {\"error\":{\"message\":\"[METAL] Insufficient Memory\"}}\n\n";
        let raw_err =
            format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n{err_frame}");
        let res = consume_http_sse(
            BufReader::new(raw_err.as_bytes()),
            Instant::now(),
            &mut |_| {},
        );
        assert!(res.is_err());
        if let Err(msg) = res {
            assert!(
                msg.contains("Insufficient Memory"),
                "unexpected error: {msg}"
            );
        }

        let raw_eof = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
        let eof = consume_http_sse(
            BufReader::new(raw_eof.as_bytes()),
            Instant::now(),
            &mut |_| {},
        );
        assert!(eof.is_err());
    }
}
