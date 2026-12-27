//! Investigation: whether interior whitespace is bounded in the JSON Schema automaton.

use std::error::Error;
use std::fmt::Write as _;

use serde_json::json;

use crate::grammar_schema::JsonSchemaAutomaton;

type TestResult = Result<(), Box<dyn Error>>;

fn allowed(a: &JsonSchemaAutomaton) -> Vec<String> {
    let mask = a.allowed_first_bytes();
    (0u8..=255)
        .filter(|&b| mask[usize::from(b)])
        .map(|b| match b {
            b' ' => "SP".to_owned(),
            b'\t' => "TAB".to_owned(),
            b'\r' => "CR".to_owned(),
            b'\n' => "LF".to_owned(),
            _ => char::from(b).to_string(),
        })
        .collect()
}

#[test]
fn interior_whitespace_is_unbounded() -> TestResult {
    // A satisfiable schema whose required value a model is unlikely to want.
    let schema = json!({
        "type": "object",
        "properties": { "answer": { "type": "string", "enum": ["XYZZY"] } },
        "required": ["answer"],
        "additionalProperties": false
    });
    let mut a = JsonSchemaAutomaton::from_schema(&schema)?;
    assert!(a.advance_bytes(b"{\"answer\":"));
    eprintln!("after `{{\"answer\":` allowed = {:?}", allowed(&a));

    // Filler is bounded: count how much is accepted before the automaton refuses.
    let mut n = 0;
    while a.accepts_bytes(b"\t") && n < 100_000 {
        assert!(a.advance_bytes(b"\t"));
        n += 1;
    }
    eprintln!("interior filler accepted before refusal: {n}");
    eprintln!("allowed once filler is spent = {:?}", allowed(&a));
    assert!(
        n < 1_000,
        "interior filler is still effectively unbounded: {n}"
    );
    assert!(
        !a.accepts_bytes(b"\t"),
        "filler still accepted past the bound"
    );
    assert!(!a.is_complete());
    // The required literal is still reachable, so the schema stayed satisfiable.
    assert!(
        a.accepts_bytes(b"\""),
        "the bound closed off the only real continuation"
    );
    // The document can still be completed, so the constraint was satisfiable throughout.
    assert!(a.advance_bytes(b"\"XYZZY\"}"));
    assert!(a.is_complete());

    // Contrast: trailing whitespace after a complete document is capped at 4.
    let mut t = JsonSchemaAutomaton::from_schema(&json!({"type": "integer"}))?;
    assert!(t.advance_bytes(b"42"));
    assert!(t.is_complete());
    let mut n = 0;
    while t.accepts_bytes(b" ") && n < 50 {
        assert!(t.advance_bytes(b" "));
        n += 1;
    }
    eprintln!("trailing whitespace accepted after a complete value: {n}");
    assert!(n <= 4, "trailing whitespace cap did not hold: {n}");
    Ok(())
}

#[test]
fn whitespace_inside_strings_and_pretty_printing() -> TestResult {
    // Whitespace inside a string is content, not filler: a cap must not reach it.
    let mut s = JsonSchemaAutomaton::from_schema(&json!({"type": "string"}))?;
    assert!(s.advance_bytes(b"\"a"));
    let spaces = vec![b' '; 10_000];
    assert!(
        s.advance_bytes(&spaces),
        "10k spaces inside a string were rejected"
    );
    assert!(s.advance_bytes(b"b\""));
    assert!(s.is_complete());
    eprintln!("string content: 10000 interior spaces accepted (correctly)");

    // Legitimate pretty-printing: how much whitespace does indentation need at depth?
    let mut schema = json!({"type": "integer"});
    for _ in 0..8 {
        schema = json!({"type": "object", "properties": {"k": schema}, "required": ["k"]});
    }
    let mut doc = String::new();
    for d in 0..8 {
        write!(doc, "{{\n{}\"k\":", "  ".repeat(d + 1))?;
    }
    doc.push('1');
    for d in (0..8).rev() {
        write!(doc, "\n{}}}", "  ".repeat(d))?;
    }
    let mut p = JsonSchemaAutomaton::from_schema(&schema)?;
    assert!(
        p.advance_bytes(doc.as_bytes()),
        "pretty-printed document rejected"
    );
    assert!(p.is_complete());
    let worst = doc
        .split(|c: char| !c.is_ascii_whitespace())
        .map(str::len)
        .max()
        .unwrap_or(0);
    eprintln!("depth-8 pretty-print: longest whitespace run = {worst} bytes");
    Ok(())
}

#[test]
fn mask_and_automaton_agree_once_filler_is_spent() -> TestResult {
    // The sampler trusts the mask. If it advertised a byte the automaton then refused, a
    // generation could be masked into a byte that kills every branch.
    let schema = json!({
        "type": "object",
        "properties": { "answer": { "type": "string", "enum": ["XYZZY"] } },
        "required": ["answer"],
        "additionalProperties": false
    });
    let mut a = JsonSchemaAutomaton::from_schema(&schema)?;
    assert!(a.advance_bytes(b"{\"answer\":"));
    for step in 0..200u32 {
        let mask = a.allowed_first_bytes();
        for b in 0u8..=255 {
            assert_eq!(
                mask[usize::from(b)],
                a.accepts_bytes(&[b]),
                "mask and automaton disagree on byte {b} at filler step {step}"
            );
        }
        if !a.accepts_bytes(b" ") {
            eprintln!("agreement held through {step} filler bytes, then filler closed");
            break;
        }
        assert!(a.advance_bytes(b" "));
    }
    Ok(())
}
