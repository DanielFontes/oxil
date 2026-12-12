# Security Policy

## Local-First Threat Model

`oxil-server` is designed as a **local-first Apple Silicon inference server**:

- **Loopback by default**: `oxil-server` binds to `127.0.0.1:8080` by default. Do not bind to `0.0.0.0` on untrusted networks without placing an authenticating reverse proxy (TLS + auth) in front of it.
- **Anti-injection chat tokenization**: All user, tool, and assistant message payloads are tokenized with `allow_special = false` so literal control strings (such as `<|im_end|>` or `<tool_call>`) inside untrusted inputs can never forge protocol boundaries.
- **No blind SSRF on multimodal URLs**: Remote `http://` and `https://` URLs inside `image_url` / `video_url` requests are rejected by default. Pass base64 `data:` URIs or explicit local files.
- **Bounded request bodies and memory**: HTTP request payloads are capped at `64 MiB`, and Darwin `phys_footprint` + Metal active memory are continuously guarded with `503 Service Unavailable` + `Retry-After` backpressure before macOS Jetsam pressure occurs.
- **No external telemetry**: `oxil` makes zero outbound network calls during model loading or inference.

## Reporting a Vulnerability

If you discover a security vulnerability (for example: path traversal, parser crash, memory-safety bug in the C++20 `cxx` bridge, or prompt-boundary injection), please report it privately via GitHub Security Advisories on the repository rather than opening a public issue.

Please include:
- A concise description of the issue and affected crate/file
- Reproduction steps or a minimal proof-of-concept payload
- The macOS version, Apple Silicon chip, and `libmlx` version used

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
