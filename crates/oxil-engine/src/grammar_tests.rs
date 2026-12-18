//! Comprehensive unit and Metal GPU tests for Think-aware JSON Schema and `Qwen4` tool-call
//! constrained decoding.

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId};
use oxil_models::{Qwen4Tokenizer, ReasoningEffort, parse_qwen4_tool_call_body_with_tools};
use serde_json::json;

use crate::emitter::StreamEmitter;
use crate::grammar::{ConstrainedDecoder, ThinkStep, validate_constraint};
use crate::grammar_schema::JsonSchemaAutomaton;
use crate::grammar_tool::Qwen4ToolAutomaton;
use crate::grammar_types::{StructuredOutputConstraint, ToolConstraintSpec};
use crate::sampler::{SamplingParams, TokenSampler};
use crate::types::{GenerationEvent, RequestId};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
type TestResult = Result<(), Box<dyn Error>>;

fn encode_b64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = usize::from(chunk[0]);
        let b1 = usize::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = usize::from(chunk.get(2).copied().unwrap_or(0));
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0F) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3F] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Builds a lightweight real `Qwen4Tokenizer` covering all 256 raw bytes, common multi-byte JSON/XML
/// tokens, and `Qwen4` control tokens (`<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
fn build_test_tokenizer() -> Result<(Qwen4Tokenizer, PathBuf), Box<dyn Error>> {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "oxil_grammar_test_tok_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;

    let mut lines = String::new();
    for b in 0u8..=255u8 {
        let _ = writeln!(lines, "{} {b}", encode_b64(&[b]));
    }
    let extras: &[&[u8]] = &[
        b"{\"name\":",
        b"\"alice\"",
        b"\"age\":",
        b"true",
        b"false",
        b"null",
        b"hello world",
        b"\n<function=",
        b"<parameter=",
        b"</parameter>\n",
        b"</function>\n",
        b"}\n",
        b"{broken",
    ];
    for (idx, piece) in extras.iter().enumerate() {
        let rank = 256 + idx;
        let _ = writeln!(lines, "{} {rank}", encode_b64(piece));
    }
    let base_count = 256 + extras.len();
    let cfg = json!({
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "added_tokens_decoder": {
            (base_count).to_string(): { "content": "<|im_end|>" },
            (base_count + 1).to_string(): { "content": "<|endoftext|>" },
            (base_count + 2).to_string(): { "content": "<think>" },
            (base_count + 3).to_string(): { "content": "</think>" },
            (base_count + 4).to_string(): { "content": "<tool_call>" },
            (base_count + 5).to_string(): { "content": "</tool_call>" },
            (base_count + 6).to_string(): { "content": "<|im_start|>" }
        }
    });
    fs::write(dir.join("tiktoken.model"), lines)?;
    fs::write(dir.join("tokenizer_config.json"), cfg.to_string())?;
    let tok = Qwen4Tokenizer::load(&dir)?;
    Ok((tok, dir))
}

fn feed_chunks(auto: &mut JsonSchemaAutomaton, chunks: &[&[u8]]) -> bool {
    for &c in chunks {
        if !auto.advance_bytes(c) {
            return false;
        }
    }
    true
}

#[test]
fn json_object_enforces_rfc8259_and_rejects_malformed() {
    let mut a = JsonSchemaAutomaton::json_object();
    assert!(!a.is_complete());
    assert!(!a.accepts_bytes(b"[1, 2]"));
    assert!(!a.accepts_bytes(b"\"hi\""));
    assert!(feed_chunks(
        &mut a,
        &[b" {\n  \"k", b"ey\": [1, true, ", b"null, -0.5e+2]\n}\n"]
    ));
    assert!(a.is_complete());

    // Duplicate key and trailing comma must be rejected.
    let mut dup = JsonSchemaAutomaton::json_object();
    assert!(dup.advance_bytes(b"{\"a\":1,"));
    assert!(!dup.accepts_bytes(b"}"));
    assert!(!dup.accepts_bytes(b"\"a\":2}"));
    assert!(dup.advance_bytes(b"\"b\":2}"));
    assert!(dup.is_complete());
}

#[test]
fn json_schema_strict_object_required_and_closed_keys() -> TestResult {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "age": { "type": "integer" },
            "role": { "enum": ["admin", "user"] }
        },
        "required": ["name", "age"],
        "additionalProperties": false
    });
    let mut a = JsonSchemaAutomaton::from_schema(&schema)?;
    assert!(a.advance_bytes(b"{"));
    // Cannot close early before required keys.
    assert!(!a.accepts_bytes(b"}"));
    assert!(a.advance_bytes(b"\""));
    // Closed-key first-byte mask must ONLY allow 'n', 'a', 'r'!
    let mask = a.allowed_first_bytes();
    assert!(mask[usize::from(b'n')]);
    assert!(mask[usize::from(b'a')]);
    assert!(mask[usize::from(b'r')]);
    assert!(!mask[usize::from(b'z')]);
    assert!(!mask[usize::from(b'"')]);
    assert!(!a.accepts_bytes(b"unknown\":1}"));

    assert!(a.advance_bytes(b"name\":\"Ada\","));
    // Cannot repeat "name" or close before "age".
    assert!(!a.accepts_bytes(b"\"name\":\"B\"}"));
    assert!(a.advance_bytes(b"\"age\":"));
    // Integer forbids decimals, exponents, and leading zeros.
    assert!(!a.accepts_bytes(b"3.14"));
    assert!(!a.accepts_bytes(b"01"));
    assert!(!a.accepts_bytes(b"1e2"));
    assert!(a.advance_bytes(b"36"));
    // Now both required keys are present: '}' and ',' are both valid.
    assert!(a.accepts_bytes(b"}"));
    assert!(a.advance_bytes(b",\"role\":"));
    assert!(!a.accepts_bytes(b"\"guest\""));
    assert!(a.advance_bytes(b"\"admin\""));
    // All 3 declared properties emitted and additionalProperties=false: ',' must be forbidden!
    assert!(!a.accepts_bytes(b","));
    assert!(a.advance_bytes(b"}"));
    assert!(a.is_complete());
    Ok(())
}

#[test]
fn json_schema_top_level_number_enum_anyof_ref_and_array_bounds() -> TestResult {
    // Top-level integer completes immediately after valid digits.
    let mut int_a = JsonSchemaAutomaton::from_schema(&json!({"type": "integer"}))?;
    assert!(!int_a.is_complete());
    assert!(int_a.advance_bytes(b"-"));
    assert!(!int_a.is_complete());
    assert!(int_a.advance_bytes(b"42"));
    assert!(int_a.is_complete());
    assert!(!int_a.accepts_bytes(b".5"));

    // Recursive `$defs`/`$ref` + nullable `["object", "null"]` + `minItems`/`maxItems`.
    let tree_schema = json!({
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "val": { "type": "integer" },
                    "next": { "anyOf": [{ "$ref": "#/$defs/node" }, { "type": "null" }] },
                    "tags": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 2 }
                },
                "required": ["val", "next", "tags"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/node"
    });
    let mut t = JsonSchemaAutomaton::from_schema(&tree_schema)?;
    assert!(t.advance_bytes(b"{\"val\":1,\"next\":{\"val\":2,\"next\":null,\"tags\":["));
    // minItems=1 forbids empty array `]`.
    assert!(!t.accepts_bytes(b"]"));
    assert!(t.advance_bytes(b"\"a\",\"b\""));
    // maxItems=2 forbids third element `,`.
    assert!(!t.accepts_bytes(b","));
    assert!(t.advance_bytes(b"]},\"tags\":[\"root\"]}"));
    assert!(t.is_complete());

    // Pure uninhabited `$ref` cycle must fail validation cleanly (never become `Any`).
    let cyc = json!({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"});
    assert!(JsonSchemaAutomaton::from_schema(&cyc).is_err());

    // Indirect ancestor `$ref` alias must preserve strict target type (not decay to `Any`).
    let alias_schema = json!({
        "$defs": {
            "expr": { "anyOf": [{ "type": "integer" }, { "$ref": "#/$defs/wrap" }] },
            "wrap": {
                "type": "object",
                "properties": { "x": { "$ref": "#/$defs/expr_alias" } },
                "required": ["x"],
                "additionalProperties": false
            },
            "expr_alias": { "$ref": "#/$defs/expr" }
        },
        "$ref": "#/$defs/expr"
    });
    let mut al = JsonSchemaAutomaton::from_schema(&alias_schema)?;
    assert!(!al.accepts_bytes(b"{\"x\":\"invalid_string\"}"));
    assert!(al.advance_bytes(b"{\"x\":42}"));
    assert!(al.is_complete());

    // Depth-cap lookahead on recursive `tree_schema`: at depth 31 (`node` needs depth 2 for
    // itself + required `tags` array), `"next": {` must be forbidden, forcing `"next": null`.
    let mut deep = JsonSchemaAutomaton::from_schema(&tree_schema)?;
    for _ in 0..31 {
        assert!(deep.advance_bytes(b"{\"val\":1,\"tags\":[\"a\"],\"next\":"));
    }
    assert!(!deep.accepts_bytes(b"{"));
    assert!(deep.advance_bytes(b"null"));
    for _ in 0..31 {
        assert!(deep.advance_bytes(b"}"));
    }
    assert!(deep.is_complete());

    // 33-level fixed nested schema exceeds `MAX_JSON_DEPTH = 32` and fails compilation upfront.
    let mut deep_doc = json!({"type": "integer"});
    for _ in 0..33 {
        deep_doc = json!({
            "type": "object",
            "properties": { "a": deep_doc },
            "required": ["a"],
            "additionalProperties": false
        });
    }
    assert!(JsonSchemaAutomaton::from_schema(&deep_doc).is_err());

    // Unsatisfiable schemas fail validation cleanly.
    assert!(
        validate_constraint(&StructuredOutputConstraint::JsonSchema(
            json!({"type": "array", "minItems": 3, "maxItems": 1})
        ))
        .is_err()
    );
    assert!(
        validate_constraint(&StructuredOutputConstraint::JsonSchema(
            json!({"$ref": "#/$defs/missing"})
        ))
        .is_err()
    );
    Ok(())
}

#[test]
fn json_string_validates_split_utf8_and_rejects_overlong_and_surrogates() -> TestResult {
    let mut a = JsonSchemaAutomaton::from_schema(&json!({"type": "string"}))?;
    // "é🚀\u0041" split mid-UTF-8 codepoint across chunks.
    let rocket = "🚀".as_bytes();
    assert_eq!(rocket.len(), 4);
    assert!(a.advance_bytes(b"\""));
    assert!(a.advance_bytes(&[0xC3]));
    // Cannot close quote mid-UTF-8 sequence.
    assert!(!a.accepts_bytes(b"\""));
    assert!(a.advance_bytes(&[0xA9]));
    assert!(a.advance_bytes(&rocket[..2]));
    assert!(a.advance_bytes(&rocket[2..]));
    assert!(a.advance_bytes(b"\\u0041\""));
    assert!(a.is_complete());

    // RFC-3629 invalid UTF-8 sequences must be rejected inside JSON strings.
    let mut bad = JsonSchemaAutomaton::from_schema(&json!({"type": "string"}))?;
    assert!(bad.advance_bytes(b"\""));
    assert!(!bad.accepts_bytes(&[0xE0, 0x80, 0x80])); // overlong
    assert!(!bad.accepts_bytes(&[0xED, 0xA0, 0x80])); // UTF-16 surrogate
    assert!(!bad.accepts_bytes(&[0xF4, 0x90, 0x80, 0x80])); // > U+10FFFF
    assert!(!bad.accepts_bytes(&[0x01])); // unescaped control char
    Ok(())
}

#[test]
fn qwen4_tool_automaton_enforces_required_closed_params_and_roundtrips_parser() -> TestResult {
    let (tok, dir) = build_test_tokenizer()?;
    let open = tok.tool_call_open_id();
    let close = tok.tool_call_close_id();
    let eos = tok.im_end_id().ok_or("missing im_end_id")?;
    let open_id = open.ok_or("missing tool_call_open_id")?;
    let close_id = close.ok_or("missing tool_call_close_id")?;

    let spec = ToolConstraintSpec {
        name: "edit_file".to_owned(),
        required_params: vec!["path".to_owned(), "content".to_owned()],
        allowed_params: Some(vec![
            "path".to_owned(),
            "content".to_owned(),
            "create".to_owned(),
        ]),
    };
    let mut auto = Qwen4ToolAutomaton::new(vec![spec.clone()], false, open, close)?;

    // Must not allow EOS or prose before `<tool_call>` control token.
    assert!(!auto.accepts_token(&tok, eos));
    assert!(!auto.accepts_token(&tok, TokenId(u32::from(b'h'))));
    assert!(auto.advance_token(&tok, open_id));

    // Feed `<function=edit_file>\n` and verify premature `</function>` is rejected
    // (both as the single multi-byte `</function>\n` token and byte-by-byte after `<`).
    for id in tok.encode_segment("\n<function=edit_file>\n", false) {
        assert!(auto.advance_token(&tok, id));
    }
    let fn_close_tok = TokenId(256 + 10);
    assert_eq!(tok.token_bytes(fn_close_tok), b"</function>\n");
    assert!(!auto.accepts_token(&tok, fn_close_tok));
    let mut lt_fork = auto.clone();
    assert!(lt_fork.advance_token(&tok, TokenId(u32::from(b'<'))));
    assert!(!lt_fork.accepts_token(&tok, TokenId(u32::from(b'/'))));
    assert!(lt_fork.accepts_token(&tok, TokenId(u32::from(b'p'))));

    // Unknown parameter must be rejected when `allowed_params` is closed.
    let mut fork = auto.clone();
    for id in tok.encode_segment("<parameter=", false) {
        assert!(fork.advance_token(&tok, id));
    }
    assert!(!fork.accepts_token(&tok, TokenId(u32::from(b'z'))));

    // Emit required params with multiline code including `<tag>` inside `content`.
    let body = "<parameter=path>\nsrc/lib.rs\n</parameter>\n\
                <parameter=content>\nfn f<T>() { let x = 1; }\n</parameter>\n\
                <parameter=create>\ntrue\n</parameter>\n\
                </function>\n";
    for id in tok.encode_segment(body, false) {
        assert!(auto.advance_token(&tok, id), "rejected token id={}", id.0);
    }
    assert!(!auto.is_complete());
    assert!(auto.advance_token(&tok, close_id));
    assert!(auto.is_complete());
    // `allow_multiple == false` forbids a second `<tool_call>`, while allowing EOS.
    assert!(!auto.accepts_token(&tok, open_id));
    assert!(auto.accepts_token(&tok, eos));

    // Verify `allow_multiple == true` accepts a second back-to-back `<tool_call>`.
    let spec2 = ToolConstraintSpec {
        name: "ping".to_owned(),
        required_params: Vec::new(),
        allowed_params: None,
    };
    let mut multi = Qwen4ToolAutomaton::new(vec![spec, spec2], true, open, close)?;
    assert!(multi.advance_token(&tok, open_id));
    for id in tok.encode_segment("\n<function=ping>\n</function>\n", false) {
        assert!(multi.advance_token(&tok, id));
    }
    assert!(multi.advance_token(&tok, close_id));
    assert!(multi.is_complete());
    assert!(multi.advance_token(&tok, TokenId(u32::from(b'\n'))));
    assert!(multi.advance_token(&tok, open_id));
    for id in tok.encode_segment("\n<function=ping>\n</function>\n", false) {
        assert!(multi.advance_token(&tok, id));
    }
    assert!(multi.advance_token(&tok, close_id));
    assert!(multi.accepts_token(&tok, eos));

    // Verify exact emitted body parses 100% cleanly via `parse_qwen4_tool_call_body_with_tools`.
    let full_inner = format!("\n<function=edit_file>\n{body}");
    let tool_schema = vec![json!({
        "type": "function",
        "function": {
            "name": "edit_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "create": {"type": "boolean"}
                },
                "required": ["path", "content"]
            }
        }
    })];
    let parsed = parse_qwen4_tool_call_body_with_tools(&full_inner, "call_0".into(), &tool_schema)
        .ok_or("expected valid parsed tool call")?;
    assert_eq!(parsed.name, "edit_file");
    assert_eq!(parsed.arguments["path"], "src/lib.rs");
    assert_eq!(parsed.arguments["content"], "fn f<T>() { let x = 1; }");
    assert_eq!(parsed.arguments["create"], json!(true));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn constrained_decoder_think_handoff_and_metal_two_tier_sampling() -> TestResult {
    let (tok, dir) = build_test_tokenizer()?;
    let think_close = tok.think_close_id().ok_or("missing think_close_id")?;
    let eos = tok.im_end_id().ok_or("missing im_end_id")?;
    let tool_open = tok.tool_call_open_id().ok_or("missing tool_call_open_id")?;

    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    });
    let mut dec = ConstrainedDecoder::new(
        &tok,
        &StructuredOutputConstraint::JsonSchema(schema),
        ReasoningEffort::High,
    )?;

    // Phase A (`<think>`): arbitrary prose/broken JSON allowed, premature EOS/tool_call blocked.
    assert!(dec.is_think_phase());
    assert!(!dec.accepts_token(&tok, eos));
    assert!(!dec.accepts_token(&tok, tool_open));
    for id in tok.encode_segment("Let me plan: {broken json", false) {
        assert!(dec.accepts_token(&tok, id));
        assert!(dec.advance_token(&tok, id));
        assert!(dec.is_think_phase());
    }
    // `</think>` flips immediately into Phase B strict JSON!
    assert!(dec.accepts_token(&tok, think_close));
    assert!(dec.advance_token(&tok, think_close));
    assert!(!dec.is_think_phase());
    assert!(!dec.accepts_token(&tok, TokenId(u32::from(b'A'))));
    assert!(dec.accepts_token(&tok, TokenId(u32::from(b'{'))));

    // Exercise REAL Metal two-tier GPU sampling (Tier 1 sharp valid + Tier 2 fallback when top-K invalid).
    if let Ok(backend) = MlxBackend::new() {
        let vocab = tok.vocab_size();
        let brace_id = usize::from(b'{');

        // Case 1 (Tier 1 GPU fast path): `{` has highest logit (+15.0).
        let mut raw1 = vec![-20.0_f32; vocab];
        raw1[brace_id] = 15.0;
        raw1[usize::from(b'a')] = 5.0;
        let t1 = backend.tensor_from_f32(&raw1, &TensorShape::new(vec![1, 1, vocab]))?;
        let mut s_greedy = TokenSampler::new(SamplingParams::default());
        let chosen1 = dec.sample_next_token(&backend, &t1, &mut s_greedy, &tok)?;
        assert_eq!(chosen1, TokenId(u32::from(b'{')));

        // Case 2 (Tier 2 exact full-vocab fallback): top 58 tokens are invalid prose (+25.0),
        // while valid `{` sits far below at -5.0. Must STILL select `{`!
        let mut raw2 = vec![-30.0_f32; vocab];
        for id in b'A'..=b'z' {
            raw2[usize::from(id)] = 25.0;
        }
        raw2[brace_id] = -5.0;
        let t2 = backend.tensor_from_f32(&raw2, &TensorShape::new(vec![1, 1, vocab]))?;
        let chosen2 = dec.sample_next_token(&backend, &t2, &mut s_greedy, &tok)?;
        assert_eq!(chosen2, TokenId(u32::from(b'{')));

        // Case 3 (Sampled temp=0.7 with presence penalty): must ONLY ever emit valid tokens.
        let mut s_sampled = TokenSampler::new(SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            seed: Some(12345),
            presence_penalty: 1.5,
            stop_sequences: Vec::new(),
        });
        let chosen3 = dec.sample_next_token(&backend, &t2, &mut s_sampled, &tok)?;
        assert!(dec.accepts_token(&tok, chosen3));
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn audit_regressions_large_enum_surrogates_specials_and_emitter_think_guard() -> TestResult {
    // 1. Large `enum` (> 32 entries) + prefix-overlapping numeric enum `[1, 10, 100]`.
    let items: Vec<serde_json::Value> = (0..64).map(|i| json!(format!("item_{i:02}"))).collect();
    let mut large_enum = JsonSchemaAutomaton::from_schema(&json!({"enum": items}))?;
    assert!(large_enum.advance_bytes(b"\"item_63\""));
    assert!(large_enum.is_complete());

    let mut num_enum = JsonSchemaAutomaton::from_schema(&json!({"enum": [1, 10, 100]}))?;
    assert!(num_enum.advance_bytes(b"1"));
    assert!(num_enum.is_complete());
    assert!(num_enum.advance_bytes(b"0"));
    assert!(num_enum.is_complete());
    assert!(!num_enum.accepts_bytes(b"5"));

    // 2. Sibling constraints on `anyOf` + `false` subschemas + RFC 6901 array/percent pointer.
    let sib = json!({
        "type": "object",
        "properties": { "a": { "type": "integer" }, "bad": false },
        "additionalProperties": false,
        "anyOf": [{ "required": ["a"] }]
    });
    let mut sib_a = JsonSchemaAutomaton::from_schema(&sib)?;
    assert!(!sib_a.accepts_bytes(b"{\"a\":\"str\"}"));
    assert!(!sib_a.accepts_bytes(b"{\"bad\":1}"));
    assert!(sib_a.advance_bytes(b"{\"a\":7}"));
    assert!(sib_a.is_complete());

    let mut empty_arr =
        JsonSchemaAutomaton::from_schema(&json!({"type": "array", "items": false}))?;
    assert!(!empty_arr.accepts_bytes(b"[1]"));
    assert!(empty_arr.advance_bytes(b"[]"));
    assert!(empty_arr.is_complete());

    let arr_ptr = json!({
        "$defs": {
            "choices": { "anyOf": [{ "type": "integer" }, { "type": "boolean" }] },
            "my key": { "$ref": "#/$defs/choices/anyOf/0" }
        },
        "type": "object",
        "properties": { "v": { "$ref": "#/$defs/my%20key" } },
        "required": ["v"],
        "additionalProperties": false
    });
    let mut ptr_a = JsonSchemaAutomaton::from_schema(&arr_ptr)?;
    assert!(ptr_a.advance_bytes(b"{\"v\":9}"));
    assert!(ptr_a.is_complete());

    // 3. UTF-16 surrogate pair escape validation (valid pair accepted, lone surrogates rejected).
    let mut sur = JsonSchemaAutomaton::from_schema(&json!({"type": "string"}))?;
    assert!(sur.advance_bytes(b"\"\\uD83D\\uDE80\""));
    assert!(sur.is_complete());
    let mut lone_hi = JsonSchemaAutomaton::from_schema(&json!({"type": "string"}))?;
    assert!(lone_hi.advance_bytes(b"\"\\uD800"));
    assert!(!lone_hi.accepts_bytes(b"\""));
    assert!(!lone_hi.accepts_bytes(b"a"));
    let lone_lo = JsonSchemaAutomaton::from_schema(&json!({"type": "string"}))?;
    assert!(!lone_lo.accepts_bytes(b"\"\\uDC00\""));
    let key_lone = JsonSchemaAutomaton::json_object();
    assert!(!key_lone.accepts_bytes(b"{\"\\uDC00\":1}"));

    // 4. Special/reserved tokens (`<|im_start|>`, `<|reserved_token_...|>`) & DEL (0x7F) rejected.
    let (tok, dir) = build_test_tokenizer()?;
    let im_start = TokenId(u32::try_from(256 + 13 + 6).unwrap_or(0));
    assert_eq!(tok.token_bytes(im_start), b"<|im_start|>");
    assert!(tok.is_special(im_start));

    let mut jdec = ConstrainedDecoder::new(
        &tok,
        &StructuredOutputConstraint::JsonSchema(json!({"type": "string"})),
        ReasoningEffort::Off,
    )?;
    assert!(jdec.advance_token(&tok, TokenId(u32::from(b'"'))));
    assert!(!jdec.accepts_token(&tok, im_start));

    let open = tok.tool_call_open_id();
    let close = tok.tool_call_close_id();
    let open_id = open.ok_or("missing tool_call_open_id")?;
    let mut tauto = Qwen4ToolAutomaton::new(
        vec![ToolConstraintSpec {
            name: "run".into(),
            required_params: vec!["ns:path/file".into()],
            allowed_params: None,
        }],
        false,
        open,
        close,
    )?;
    assert!(tauto.advance_token(&tok, open_id));
    for id in tok.encode_segment("\n<function=run>\n<parameter=ns:path/file>\n", false) {
        assert!(tauto.advance_token(&tok, id));
    }
    assert!(!tauto.accepts_token(&tok, im_start));
    assert!(!tauto.accepts_token(&tok, TokenId(0x7F)));
    assert!(!tauto.allowed_first_bytes()[0x7F]);
    assert!(
        Qwen4ToolAutomaton::new(
            vec![ToolConstraintSpec {
                name: "bad>name".into(),
                required_params: Vec::new(),
                allowed_params: None,
            }],
            false,
            open,
            close,
        )
        .is_err()
    );

    // 5. Phase A `preview_think_token` rejects premature EOS / `<tool_call>` / `<|im_start|>`
    //    and `StreamEmitter` never enters `in_tool_call` while inside `<think>`.
    let tdec = ConstrainedDecoder::new(
        &tok,
        &StructuredOutputConstraint::JsonObject,
        ReasoningEffort::High,
    )?;
    let eos = tok.im_end_id().ok_or("missing eos")?;
    let think_close = tok.think_close_id().ok_or("missing think_close")?;
    assert_eq!(
        tdec.preview_think_token(&tok, eos),
        ThinkStep::RejectAndForceClose
    );
    assert_eq!(
        tdec.preview_think_token(&tok, open_id),
        ThinkStep::RejectAndForceClose
    );
    assert_eq!(
        tdec.preview_think_token(&tok, im_start),
        ThinkStep::RejectAndForceClose
    );
    assert_eq!(
        tdec.preview_think_token(&tok, think_close),
        ThinkStep::TransitionClean
    );

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let cancel = tokio_util::sync::CancellationToken::new();
    let mut em = StreamEmitter::new(
        RequestId(1),
        Vec::new(),
        ReasoningEffort::High,
        &[],
        cancel,
        tx,
    );
    assert!(em.push_token(&tok, open_id));
    assert!(em.push_token(&tok, think_close));
    for id in tok.encode_segment("{\"ok\":true}", false) {
        assert!(em.push_token(&tok, id));
    }
    assert!(!em.push_token(&tok, eos));
    em.flush();
    let (mut content, mut reasoning) = (String::new(), String::new());
    while let Ok(ev) = rx.try_recv() {
        if let GenerationEvent::Delta {
            content: c,
            reasoning: r,
        } = ev
        {
            content.push_str(&c);
            reasoning.push_str(&r);
        }
    }
    assert_eq!(reasoning, "<tool_call>");
    assert_eq!(content, "{\"ok\":true}");

    // 6. StreamEmitter reliability: missing `</think>` shadow recovery, unclosed `<tool_call>`
    //    recovery at EOS, no duplicates after `</think>`, and stop sequences ignored in `<think>`.
    let close_id = tok.tool_call_close_id().ok_or("missing tool_call_close")?;
    let declared = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }
    })];
    let run_stream = |ids: &[TokenId],
                      stops: &[String]|
     -> (
        Vec<String>,
        String,
        Option<crate::types::FinishReason>,
        bool,
    ) {
        let (tx_s, mut rx_s) = tokio::sync::mpsc::unbounded_channel();
        let mut em_s = StreamEmitter::new(
            RequestId(7),
            declared.clone(),
            ReasoningEffort::High,
            stops,
            tokio_util::sync::CancellationToken::new(),
            tx_s,
        );
        for &id in ids {
            if !em_s.push_token(&tok, id) {
                break;
            }
        }
        let has_vis = em_s.has_visible_output_or_tool();
        em_s.flush();
        let (mut calls, mut txt) = (Vec::new(), String::new());
        while let Ok(ev) = rx_s.try_recv() {
            match ev {
                GenerationEvent::ToolCall(tc) => {
                    calls.push(format!("{}:{}", tc.name, tc.arguments["path"]));
                }
                GenerationEvent::Delta { content: c, .. } => txt.push_str(&c),
                _ => {}
            }
        }
        (calls, txt, em_s.finish_reason, has_vis)
    };
    let body_a = tok.encode_segment(
        "\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n",
        false,
    );
    let body_b = tok.encode_segment(
        "\n<function=read_file>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n",
        false,
    );

    // 6a. Missing `</think>` before `<tool_call>...`: shadow recovers ToolCall + FinishReason::ToolCalls.
    let mut seq_a = vec![open_id];
    seq_a.extend_from_slice(&body_a);
    seq_a.push(close_id);
    seq_a.push(eos);
    let (calls_a, txt_a, fr_a, vis_a) = run_stream(&seq_a, &[]);
    assert!(vis_a);
    assert_eq!(calls_a, vec!["read_file:\"a.rs\""]);
    assert_eq!(txt_a, "");
    assert_eq!(fr_a, Some(crate::types::FinishReason::ToolCalls));

    // 6b. Mention inside `<think>` followed by real `</think>` + `<tool_call>`: no duplicate!
    let mut seq_b = vec![open_id];
    seq_b.extend_from_slice(&body_a);
    seq_b.push(close_id);
    seq_b.push(think_close);
    seq_b.push(open_id);
    seq_b.extend_from_slice(&body_b);
    seq_b.push(close_id);
    seq_b.push(eos);
    let (calls_b, _, fr_b, _) = run_stream(&seq_b, &[]);
    assert_eq!(calls_b, vec!["read_file:\"b.rs\""]);
    assert_eq!(fr_b, Some(crate::types::FinishReason::ToolCalls));

    // 6c. Unclosed `<tool_call>` at EOS after `</think>` still recovers ToolCall + ToolCalls reason.
    let mut seq_c = vec![think_close, open_id];
    seq_c.extend_from_slice(&body_a);
    seq_c.push(eos);
    let (calls_c, _, fr_c, _) = run_stream(&seq_c, &[]);
    assert_eq!(calls_c, vec!["read_file:\"a.rs\""]);
    assert_eq!(fr_c, Some(crate::types::FinishReason::ToolCalls));

    // 6d. Stop sequence inside `<think>` does NOT prematurely kill the turn.
    let mut seq_d = tok.encode_segment("STOP", false);
    seq_d.push(think_close);
    seq_d.extend(tok.encode_segment("hello", false));
    seq_d.push(eos);
    let (_, txt_d, fr_d, vis_d) = run_stream(&seq_d, &["STOP".to_owned()]);
    assert!(vis_d);
    assert_eq!(txt_d, "hello");
    assert_eq!(fr_d, Some(crate::types::FinishReason::Stop));

    // 6e. `<think>short</think>\n\n` has `has_visible_output_or_tool() == false` (triggers anti-EOS!).
    let mut seq_e = tok.encode_segment("short", false);
    seq_e.push(think_close);
    seq_e.extend(tok.encode_segment("\n\n", false));
    let (_, _, _, vis_e) = run_stream(&seq_e, &[]);
    assert!(!vis_e);

    // 6f. `max_tokens` truncation (no EOS -> finish_reason == None) MUST NOT emit truncated
    //     `<tool_call>` or rewrite `None` (`Length`) into `ToolCalls`!
    let mut seq_f = vec![think_close, open_id];
    seq_f.extend_from_slice(&body_a);
    let (calls_f, txt_f, fr_f, _) = run_stream(&seq_f, &[]);
    assert_eq!(calls_f, Vec::<String>::new());
    assert!(txt_f.starts_with("<tool_call>"));
    assert_eq!(fr_f, None);

    // 6g. Short content buffered in `StopSequenceFilter` still counts as visible output, while
    //     an empty unclosed `<tool_call>` does NOT block anti-EOS recovery.
    let mut seq_g = vec![think_close];
    seq_g.extend(tok.encode_segment("ok", false));
    let (_, txt_g, _, vis_g) = run_stream(&seq_g, &["\nObservation:".to_owned()]);
    assert!(vis_g);
    assert_eq!(txt_g, "ok");

    let seq_h = vec![think_close, open_id];
    let (_, _, _, vis_h) = run_stream(&seq_h, &[]);
    assert!(!vis_h);

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
