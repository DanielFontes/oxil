//! Interactive streaming prompt command (`oxil ask [prompt] [--image ...]`).

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::discover::expand_tilde;
use crate::server::{self, ServerConfig};
use crate::sse::{self, Delta};

/// Options for `oxil ask`.
#[derive(Debug, Clone)]
pub struct AskOpts {
    /// Positional prompt words joined by spaces (optional when piped via `stdin`).
    pub prompt: Vec<String>,
    /// Optional local image paths attached as base64 `image_url` data URIs.
    pub images: Vec<PathBuf>,
    /// Optional local video paths attached as `video_url`.
    pub videos: Vec<PathBuf>,
    /// Optional local audio paths attached as `audio_url`.
    pub audios: Vec<PathBuf>,
    /// Optional system prompt prepended to the request.
    pub system: Option<String>,
    /// Optional reasoning effort (`off`, `low`, `high`, `xhigh`).
    pub reasoning: Option<String>,
    /// Optional sampling temperature override.
    pub temperature: Option<f32>,
    /// Optional max completion tokens override.
    pub max_tokens: Option<usize>,
    /// Raw mode: print only visible assistant content to stdout (no thinking, no stats).
    pub raw: bool,
}

/// Ensures `oxil-server` is running and streams a completion directly to the terminal.
pub fn cmd_ask(cfg: &ServerConfig, opts: &AskOpts) -> Result<(), String> {
    let prompt = build_prompt_text(&opts.prompt)?;
    if prompt.is_empty()
        && opts.images.is_empty()
        && opts.videos.is_empty()
        && opts.audios.is_empty()
    {
        return Err(
            "empty prompt. Pass text (`oxil ask \"...\"`), pipe stdin (`git diff | oxil ask \"...\"`), \
             or attach `--image`, `--video`, or `--audio`."
                .to_owned(),
        );
    }

    let ep = server::ensure_running(cfg)?;
    let payload = build_payload(&ep.model_id, &prompt, opts)?;

    let is_tty = fd_is_tty(libc::STDOUT_FILENO);
    let mut in_think = false;
    let mut printed_content = false;
    let mut stdout = io::stdout();

    let res = sse::post_chat_sse(
        &cfg.host,
        cfg.port,
        &payload,
        Duration::from_secs(600),
        |delta| match delta {
            Delta::Reasoning(s) if !opts.raw => {
                if !in_think {
                    in_think = true;
                    let _ = if is_tty {
                        writeln!(stdout, "\x1b[2m<think>")
                    } else {
                        writeln!(stdout, "<think>")
                    };
                }
                let _ = write!(stdout, "{s}");
                let _ = stdout.flush();
            }
            Delta::Reasoning(_) => {}
            Delta::Content(s) => {
                if in_think {
                    in_think = false;
                    let _ = if is_tty {
                        write!(stdout, "\n</think>\x1b[0m\n\n")
                    } else {
                        write!(stdout, "\n</think>\n\n")
                    };
                }
                printed_content = true;
                let _ = write!(stdout, "{s}");
                let _ = stdout.flush();
            }
        },
    )?;

    if in_think {
        let _ = if is_tty {
            writeln!(stdout, "\n</think>\x1b[0m")
        } else {
            writeln!(stdout, "\n</think>")
        };
    } else if printed_content && !res.content.ends_with('\n') {
        let _ = writeln!(stdout);
    }
    let _ = stdout.flush();

    if !opts.raw {
        eprintln!(
            "[oxil | {} | TTFT {:.0} ms | {:.1} tok/s | {} -> {} tok]",
            ep.model_id, res.ttft_ms, res.tok_s, res.prompt_tokens, res.completion_tokens
        );
    }
    Ok(())
}

fn build_prompt_text(args: &[String]) -> Result<String, String> {
    let cli_text = args.join(" ").trim().to_owned();
    let piped = if fd_is_tty(libc::STDIN_FILENO) {
        String::new()
    } else {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed reading stdin: {e}"))?;
        buf.trim().to_owned()
    };
    Ok(match (cli_text.is_empty(), piped.is_empty()) {
        (true, true) => String::new(),
        (false, true) => cli_text,
        (true, false) => piped,
        (false, false) => format!("{cli_text}\n\n{piped}"),
    })
}

fn build_payload(model_id: &str, prompt: &str, opts: &AskOpts) -> Result<Value, String> {
    let mut messages = Vec::new();
    if let Some(sys) = &opts.system
        && !sys.trim().is_empty()
    {
        messages.push(json!({ "role": "system", "content": sys }));
    }

    let user_content = if opts.images.is_empty() && opts.videos.is_empty() && opts.audios.is_empty()
    {
        Value::String(prompt.to_owned())
    } else {
        let mut parts = Vec::new();
        for img in &opts.images {
            let data_uri = encode_image_data_uri(img)?;
            parts.push(json!({ "type": "image_url", "image_url": { "url": data_uri } }));
        }
        for vid in &opts.videos {
            let resolved = expand_tilde(&vid.display().to_string());
            if !resolved.is_file() {
                return Err(format!("video file not found: {}", resolved.display()));
            }
            let abs = fs::canonicalize(&resolved).unwrap_or(resolved);
            parts.push(
                json!({ "type": "video_url", "video_url": { "url": abs.display().to_string() } }),
            );
        }
        for aud in &opts.audios {
            let resolved = expand_tilde(&aud.display().to_string());
            if !resolved.is_file() {
                return Err(format!("audio file not found: {}", resolved.display()));
            }
            let abs = fs::canonicalize(&resolved).unwrap_or(resolved);
            parts.push(
                json!({ "type": "audio_url", "audio_url": { "url": abs.display().to_string() } }),
            );
        }
        if !prompt.is_empty() {
            parts.push(json!({ "type": "text", "text": prompt }));
        }
        Value::Array(parts)
    };
    messages.push(json!({ "role": "user", "content": user_content }));

    let mut req = Map::new();
    req.insert("model".to_owned(), Value::String(model_id.to_owned()));
    req.insert("messages".to_owned(), Value::Array(messages));
    if let Some(max_tok) = opts.max_tokens {
        req.insert("max_tokens".to_owned(), json!(max_tok));
    }
    if let Some(temp) = opts.temperature {
        req.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(reason) = &opts.reasoning {
        let r = reason.trim().to_ascii_lowercase();
        match r.as_str() {
            "off" | "none" => {
                req.insert("enable_thinking".to_owned(), Value::Bool(false));
                req.insert(
                    "reasoning_effort".to_owned(),
                    Value::String("off".to_owned()),
                );
            }
            "low" | "medium" | "high" | "xhigh" | "max" => {
                req.insert("enable_thinking".to_owned(), Value::Bool(true));
                req.insert("reasoning_effort".to_owned(), Value::String(r));
            }
            _ => {
                return Err(format!(
                    "invalid --reasoning '{reason}': expected off, low, medium, high, xhigh, or max"
                ));
            }
        }
    }
    Ok(Value::Object(req))
}

fn encode_image_data_uri(path: &Path) -> Result<String, String> {
    let resolved = expand_tilde(&path.display().to_string());
    let bytes = fs::read(&resolved)
        .map_err(|e| format!("cannot read image {}: {e}", resolved.display()))?;
    let mime = image_mime(&resolved);
    let b64 = sse::base64_encode(&bytes);
    Ok(format!("data:{mime};base64,{b64}"))
}

fn image_mime(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "image/png",
    }
}

fn fd_is_tty(fd: libc::c_int) -> bool {
    // SAFETY: `isatty` only inspects whether the given file descriptor refers to a terminal.
    #[allow(unsafe_code)]
    unsafe {
        libc::isatty(fd) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_text_and_reasoning_payload() {
        let opts = AskOpts {
            prompt: vec!["hello".to_owned()],
            images: Vec::new(),
            videos: Vec::new(),
            audios: Vec::new(),
            system: Some("be brief".to_owned()),
            reasoning: Some("high".to_owned()),
            temperature: Some(0.0),
            max_tokens: Some(64),
            raw: false,
        };
        let payload = build_payload("qwen4", "hello", &opts);
        assert!(payload.is_ok());
        if let Ok(payload) = payload {
            assert_eq!(payload["model"], "qwen4");
            assert_eq!(payload["reasoning_effort"], "high");
            assert_eq!(payload["enable_thinking"], true);
            assert_eq!(payload["max_tokens"], 64);
            assert_eq!(payload["messages"].as_array().map(Vec::len), Some(2));
        }
    }
}
