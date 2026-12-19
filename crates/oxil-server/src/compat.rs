//! HTTP client compatibility middleware and JSON extractor for `OpenAI` and Anthropic SDKs.

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde_json::Value;

const DEFAULT_ALLOW_HEADERS: &str =
    "authorization, content-type, x-api-key, anthropic-version, anthropic-beta";

/// Returns `true` when `origin` is a trusted local origin (loopback HTTP/HTTPS or desktop/extension
/// scheme) or explicitly permitted via `OXIL_CORS_ORIGINS` (comma-separated origins, or `*`).
///
/// Blocking arbitrary remote websites by default preserves the loopback `allow_local_media`
/// security boundary against cross-origin local file reads via browser `fetch()`.
pub(crate) fn is_allowed_cors_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("null") {
        return false;
    }
    if is_local_or_desktop_origin(trimmed) {
        return true;
    }
    if let Ok(extra) = std::env::var("OXIL_CORS_ORIGINS") {
        return extra.split(',').map(str::trim).any(|allowed| {
            !allowed.is_empty() && (allowed == "*" || allowed.eq_ignore_ascii_case(trimmed))
        });
    }
    false
}

fn is_local_or_desktop_origin(origin: &str) -> bool {
    let lower = origin.to_ascii_lowercase();
    if let Some(rest) = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
    {
        return is_loopback_authority(rest);
    }
    [
        "tauri://",
        "app://",
        "chrome-extension://",
        "moz-extension://",
        "safari-web-extension://",
        "vscode-webview://",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
}

fn is_loopback_authority(authority: &str) -> bool {
    if authority.contains('/') || authority.contains('?') || authority.contains('#') {
        return false;
    }
    if let Some(rest) = authority.strip_prefix("[::1]") {
        return rest.is_empty() || valid_port_suffix(rest);
    }
    for host in ["localhost", "127.0.0.1"] {
        if let Some(rest) = authority.strip_prefix(host)
            && (rest.is_empty() || valid_port_suffix(rest))
        {
            return true;
        }
    }
    false
}

fn valid_port_suffix(rest: &str) -> bool {
    rest.strip_prefix(':')
        .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn sanitize_requested_headers(headers: &HeaderMap) -> HeaderValue {
    let mut names = Vec::new();
    for val in headers.get_all(header::ACCESS_CONTROL_REQUEST_HEADERS) {
        let Ok(raw) = val.to_str() else {
            return HeaderValue::from_static(DEFAULT_ALLOW_HEADERS);
        };
        for part in raw.split(',') {
            let tok = part.trim();
            if tok.is_empty() {
                continue;
            }
            let valid_token = tok
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
            if !valid_token {
                return HeaderValue::from_static(DEFAULT_ALLOW_HEADERS);
            }
            names.push(tok);
        }
    }
    if names.is_empty() {
        return HeaderValue::from_static(DEFAULT_ALLOW_HEADERS);
    }
    HeaderValue::from_str(&names.join(", "))
        .unwrap_or_else(|_| HeaderValue::from_static(DEFAULT_ALLOW_HEADERS))
}

/// Adds loopback-safe CORS headers and answers browser `OPTIONS` preflight requests for trusted
/// local origins (Open WebUI, LibreChat, localhost dev apps, desktop apps, and extensions) while
/// rejecting untrusted cross-origin preflights to protect loopback `allow_local_media`.
pub(crate) async fn cors_middleware(req: Request, next: Next) -> Response {
    let allowed_origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .filter(|o| is_allowed_cors_origin(o))
        .and_then(|o| HeaderValue::from_str(o.trim()).ok());
    let has_origin_header = req.headers().contains_key(header::ORIGIN);

    if req.method() == Method::OPTIONS {
        if has_origin_header && allowed_origin.is_none() {
            return StatusCode::FORBIDDEN.into_response();
        }
        let allow_headers = sanitize_requested_headers(req.headers());
        let mut resp = StatusCode::NO_CONTENT.into_response();
        let headers = resp.headers_mut();
        if let Some(origin) = allowed_origin {
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        }
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, allow_headers);
        headers.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("86400"),
        );
        headers.insert(
            header::VARY,
            HeaderValue::from_static("Origin, Access-Control-Request-Headers"),
        );
        return resp;
    }

    let mut resp = next.run(req).await;
    if let Some(origin) = allowed_origin {
        let headers = resp.headers_mut();
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        headers.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static("Retry-After"),
        );
        headers.insert(header::VARY, HeaderValue::from_static("Origin"));
    }
    resp
}

/// Drop-in replacement for [`axum::Json`] that turns malformed/invalid JSON rejections into
/// structured `OpenAI`/Anthropic JSON error envelopes (`HTTP 400`) instead of `text/plain` 422.
pub(crate) struct CompatJson<T>(pub(crate) T);

impl<S, T> FromRequest<S> for CompatJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(val)) => Ok(Self(val)),
            Err(rejection) => Err(json_rejection_response(&rejection)),
        }
    }
}

fn json_rejection_response(rejection: &JsonRejection) -> Response {
    let (status, err_type, code) = match rejection {
        JsonRejection::JsonDataError(_) | JsonRejection::JsonSyntaxError(_) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
        ),
        JsonRejection::MissingJsonContentType(_) => (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "unsupported_media_type",
        ),
        JsonRejection::BytesRejection(_) if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                "payload_too_large",
            )
        }
        JsonRejection::BytesRejection(_) => {
            (rejection.status(), "invalid_request_error", "invalid_body")
        }
        _ => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
        ),
    };
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": rejection.body_text(),
            "param": Value::Null,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use oxil_backend::ByteBudget;
    use oxil_engine::{MemoryGuard, MemoryGuardConfig};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use super::is_allowed_cors_origin;
    use crate::{AppState, ServerDefaults, build_router};

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    async fn send_raw(addr: std::net::SocketAddr, req: &str) -> Result<String, std::io::Error> {
        let mut s = TcpStream::connect(addr).await?;
        s.write_all(req.as_bytes()).await?;
        let mut buf = String::new();
        s.read_to_string(&mut buf).await?;
        Ok(buf)
    }

    #[test]
    fn cors_origin_policy_allows_loopback_and_blocks_remote_sites_by_default() {
        assert!(is_allowed_cors_origin("http://localhost:3000"));
        assert!(is_allowed_cors_origin("http://127.0.0.1:5173"));
        assert!(is_allowed_cors_origin("https://[::1]:8443"));
        assert!(is_allowed_cors_origin("tauri://localhost"));
        assert!(is_allowed_cors_origin("chrome-extension://abcdef"));
        assert!(!is_allowed_cors_origin("https://evil.example.com"));
        assert!(!is_allowed_cors_origin("http://localhost.evil.com"));
        assert!(!is_allowed_cors_origin("http://127.0.0.1.evil.com"));
        assert!(!is_allowed_cors_origin("null"));
        assert!(!is_allowed_cors_origin(""));
    }

    #[tokio::test]
    async fn cors_preflight_models_retrieve_and_json_400_work_over_http()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("oxil_srv_compat_{}", std::process::id()));
        let _cleanup = TempDirGuard(dir.clone());
        let ckpt = dir.join("Demo-Qwen4");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&ckpt)?;
        std::fs::write(
            ckpt.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"partial_rotary_factor":0.25,"num_experts":256,"num_experts_per_tok":8,"hc_count":4,"indexer_budget":2048,"max_position_embeddings":1048576,"ple_layer_ids":[2],"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"vocab_size":248320}}"#,
        )?;

        let state = Arc::new(AppState {
            model_dir: dir,
            memory_guard: MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget::from_gib(
                16,
            ))),
            mlx_version: "0.32.5".to_owned(),
            engine: None,
            defaults: ServerDefaults::default(),
            allow_local_media: true,
        });
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        // 1a. Loopback CORS OPTIONS preflight reflects origin + multi-line requested headers.
        let opt = send_raw(
            addr,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nAccess-Control-Request-Headers: authorization\r\nAccess-Control-Request-Headers: x-title\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(opt.starts_with("HTTP/1.1 204"));
        assert!(
            opt.to_ascii_lowercase()
                .contains("access-control-allow-origin: http://localhost:3000")
        );
        assert!(
            opt.to_ascii_lowercase()
                .contains("access-control-allow-headers: authorization, x-title")
        );

        // 1b. Untrusted remote Origin is rejected on OPTIONS (403) and gets no ACAO header.
        let evil_opt = send_raw(
            addr,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example.com\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(evil_opt.starts_with("HTTP/1.1 403"));
        assert!(
            !evil_opt
                .to_ascii_lowercase()
                .contains("access-control-allow-origin")
        );

        // 2. GET /v1/models includes OpenAI `created` + `owned_by` and standard context-window keys.
        let list = send_raw(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(list.starts_with("HTTP/1.1 200"));
        assert!(list.contains("\"owned_by\":\"oxil\""));
        assert!(list.contains("\"created\":"));
        assert!(list.contains("\"context_length\":1048576"));
        assert!(list.contains("\"max_model_len\":1048576"));
        assert!(list.contains("\"context_window\":1048576"));
        assert!(
            list.to_ascii_lowercase()
                .contains("access-control-allow-origin: http://localhost:3000")
        );

        // 3. GET /v1/models/{id} supports exact ID, trailing slash, single `org/id`, and rejects deep paths.
        let hit = send_raw(
            addr,
            "GET /v1/models/org/Demo-Qwen4 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(hit.starts_with("HTTP/1.1 200"));
        assert!(hit.contains("\"id\":\"Demo-Qwen4\""));
        assert!(hit.contains("\"max_model_len\":1048576"));
        assert!(hit.contains("\"context_window\":1048576"));

        let trail = send_raw(
            addr,
            "GET /v1/models/Demo-Qwen4/ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(trail.starts_with("HTTP/1.1 200"));

        let deep = send_raw(
            addr,
            "GET /v1/models/a/b/c/Demo-Qwen4 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        .await?;
        assert!(deep.starts_with("HTTP/1.1 404"));
        assert!(deep.contains("\"type\":\"not_found_error\""));

        // 4. Malformed JSON returns HTTP 400 structured JSON (not text/plain 422), and missing Content-Type returns 415 JSON.
        let bad = send_raw(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nContent-Type: application/json\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{broken",
        )
        .await?;
        assert!(bad.starts_with("HTTP/1.1 400"));
        assert!(bad.to_ascii_lowercase().contains("application/json"));
        assert!(
            bad.to_ascii_lowercase()
                .contains("access-control-allow-origin: http://localhost:3000")
        );
        assert!(bad.contains("\"type\":\"invalid_request_error\""));

        let no_ct = send_raw(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        )
        .await?;
        assert!(no_ct.starts_with("HTTP/1.1 415"));
        assert!(no_ct.contains("\"code\":\"unsupported_media_type\""));

        // 5. Empty `messages: []` and unsupported roles return HTTP 400 `invalid_request_error` on both APIs.
        for (path, body) in [
            (
                "/v1/chat/completions",
                r#"{"model":"Demo-Qwen4","messages":[]}"#,
            ),
            (
                "/v1/chat/completions",
                r#"{"model":"Demo-Qwen4","messages":[{"role":"bogus","content":"hi"}]}"#,
            ),
            (
                "/v1/messages",
                r#"{"model":"Demo-Qwen4","max_tokens":16,"messages":[]}"#,
            ),
            (
                "/v1/messages",
                r#"{"model":"Demo-Qwen4","max_tokens":16,"messages":[{"role":"bogus","content":"hi"}]}"#,
            ),
        ] {
            let raw = format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let resp = send_raw(addr, &raw).await?;
            assert!(
                resp.starts_with("HTTP/1.1 400"),
                "expected 400 for {path} {body}, got: {resp}"
            );
            assert!(resp.contains("\"type\":\"invalid_request_error\""));
        }

        srv.abort();
        Ok(())
    }
}
