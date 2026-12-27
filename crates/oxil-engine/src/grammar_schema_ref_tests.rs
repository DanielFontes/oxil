//! Regression tests for `$ref` resolution in the JSON Schema automaton.

use std::error::Error;

use serde_json::json;

use crate::grammar_schema::JsonSchemaAutomaton;

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn json_schema_recursive_ref_through_array_items() -> TestResult {
    // A recursive `$ref` reached through `items` rather than through
    // `properties`. Observed live: every nested array was forced closed, so the
    // model could emit `["+",1,[],2,[],3]` but never `["+",1,["*",2,3]]`.
    let sexp = json!({
        "$defs": {
            "sexp": { "anyOf": [
                { "type": "string" },
                { "type": "number" },
                { "type": "array", "items": { "$ref": "#/$defs/sexp" } }
            ] }
        },
        "type": "array",
        "items": { "$ref": "#/$defs/sexp" }
    });
    let mut a = JsonSchemaAutomaton::from_schema(&sexp)?;
    assert!(a.advance_bytes(b"[\"+\",1,"));
    // The nested array must admit an element, not only the closing bracket.
    assert!(
        a.accepts_bytes(b"[\""),
        "nested array reached through a recursive $ref admits no element"
    );
    assert!(a.advance_bytes(b"[\"*\",2,3]]"));
    assert!(a.is_complete());

    // The same shape with the recursion unrolled by hand, which worked live.
    let unrolled = json!({
        "type": "array",
        "items": { "anyOf": [
            { "type": "string" },
            { "type": "number" },
            { "type": "array", "items": { "anyOf": [
                { "type": "string" },
                { "type": "number" }
            ] } }
        ] }
    });
    let mut u = JsonSchemaAutomaton::from_schema(&unrolled)?;
    assert!(u.advance_bytes(b"[\"+\",1,[\"*\",2,3]]"));
    assert!(u.is_complete());

    // Three levels, because the cap was applied per array node: an inlined array
    // compiled after its target was sound while the one inside `$defs` was not.
    let mut deep = JsonSchemaAutomaton::from_schema(&sexp)?;
    assert!(deep.advance_bytes(b"[\"a\",[\"b\",[\"c\"]]]"));
    assert!(deep.is_complete());

    // A recursive array that requires an element must still admit one.
    let required = json!({
        "$defs": {
            "sexp": { "anyOf": [
                { "type": "string" },
                { "type": "array", "items": { "$ref": "#/$defs/sexp" }, "minItems": 1 }
            ] }
        },
        "$ref": "#/$defs/sexp"
    });
    let mut r = JsonSchemaAutomaton::from_schema(&required)?;
    assert!(r.advance_bytes(b"[\"a\"]"));
    assert!(r.is_complete());

    // A declared minItems > maxItems stays a build error.
    assert!(
        JsonSchemaAutomaton::from_schema(&json!({"type": "array", "minItems": 3, "maxItems": 1}))
            .is_err()
    );
    Ok(())
}
