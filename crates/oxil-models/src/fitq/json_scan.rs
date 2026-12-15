//! Strict FITQ header JSON scanner: rejects duplicate keys at every nesting level and captures
//! exact raw-byte member value spans for zero-re-encode SHA-256 verification (§3.2, §4.2.1).

use std::collections::{HashMap, HashSet};

use crate::ModelError;

/// Maximum JSON nesting depth accepted in a FITQ header (defends against stack overflow).
const MAX_JSON_DEPTH: usize = 64;

/// Validates a FITQ header UTF-8 byte slice against strict RFC 8259 JSON with NO duplicate keys
/// at any nesting level, and returns exact `(start, end)` byte spans of the top-level object
/// members.
pub fn validate_no_dup_keys_and_top_spans(
    raw: &[u8],
) -> Result<HashMap<String, (usize, usize)>, ModelError> {
    let text = std::str::from_utf8(raw)
        .map_err(|e| ModelError::UnsupportedFormat(format!("FITQ header invalid UTF-8: {e}")))?;
    let mut scanner = Scanner::new(text.as_bytes());
    scanner.skip_ws();
    let spans = scanner.parse_object_spans(0)?;
    scanner.skip_ws();
    if scanner.pos != scanner.bytes.len() {
        return Err(ModelError::UnsupportedFormat(
            "FITQ header JSON has trailing bytes".into(),
        ));
    }
    Ok(spans)
}

/// Returns exact `(start, end)` raw-byte value spans of the JSON object beginning at `offset`.
pub fn object_spans_at(
    raw: &[u8],
    offset: usize,
) -> Result<HashMap<String, (usize, usize)>, ModelError> {
    if offset > raw.len() {
        return Err(ModelError::UnsupportedFormat(
            "FITQ JSON object span offset out of bounds".into(),
        ));
    }
    let mut scanner = Scanner::new(raw);
    scanner.pos = offset;
    scanner.skip_ws();
    scanner.parse_object_spans(0)
}

struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_object_spans(
        &mut self,
        depth: usize,
    ) -> Result<HashMap<String, (usize, usize)>, ModelError> {
        if depth > MAX_JSON_DEPTH {
            return Err(ModelError::UnsupportedFormat(
                "FITQ header JSON exceeds maximum nesting depth".into(),
            ));
        }
        if self.peek() != Some(b'{') {
            return Err(ModelError::UnsupportedFormat(
                "FITQ header JSON expected '{'".into(),
            ));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(ModelError::UnsupportedFormat(
                    "FITQ header JSON expected ':'".into(),
                ));
            }
            self.pos += 1;
            self.skip_ws();
            let val_start = self.pos;
            self.skip_value(depth + 1)?;
            let val_end = self.pos;
            if out.insert(key.clone(), (val_start, val_end)).is_some() {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ header JSON contains duplicate key {key:?}"
                )));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(ModelError::UnsupportedFormat(
                        "FITQ header JSON expected ',' or '}'".into(),
                    ));
                }
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ModelError> {
        if depth > MAX_JSON_DEPTH {
            return Err(ModelError::UnsupportedFormat(
                "FITQ header JSON exceeds maximum nesting depth".into(),
            ));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.skip_object(depth),
            Some(b'[') => self.skip_array(depth),
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            _ => Err(ModelError::UnsupportedFormat(format!(
                "FITQ header JSON unexpected token at byte {}",
                self.pos
            ))),
        }
    }

    fn skip_object(&mut self, depth: usize) -> Result<(), ModelError> {
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        let mut seen = HashSet::new();
        loop {
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ header JSON contains duplicate key {key:?}"
                )));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(ModelError::UnsupportedFormat(
                    "FITQ header JSON expected ':'".into(),
                ));
            }
            self.pos += 1;
            self.skip_value(depth + 1)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(ModelError::UnsupportedFormat(
                        "FITQ header JSON expected ',' or '}'".into(),
                    ));
                }
            }
        }
    }

    fn skip_array(&mut self, depth: usize) -> Result<(), ModelError> {
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_value(depth + 1)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(ModelError::UnsupportedFormat(
                        "FITQ header JSON expected ',' or ']'".into(),
                    ));
                }
            }
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), ModelError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(ModelError::UnsupportedFormat(format!(
                "FITQ header JSON invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn skip_number(&mut self) -> Result<(), ModelError> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ header JSON invalid number at byte {}",
                    self.pos
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ header JSON invalid fractional number at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ header JSON invalid exponent at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }

    fn parse_string(&mut self) -> Result<String, ModelError> {
        if self.peek() != Some(b'"') {
            return Err(ModelError::UnsupportedFormat(format!(
                "FITQ header JSON expected string at byte {}",
                self.pos
            )));
        }
        let start = self.pos;
        self.pos += 1;
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    let slice = &self.bytes[start..self.pos];
                    return serde_json::from_slice::<String>(slice).map_err(|e| {
                        ModelError::UnsupportedFormat(format!(
                            "FITQ header JSON invalid string: {e}"
                        ))
                    });
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| {
                        ModelError::UnsupportedFormat("unterminated JSON escape".into())
                    })?;
                    self.pos += 1;
                    if esc == b'u' {
                        for _ in 0..4 {
                            let hex = self.peek().ok_or_else(|| {
                                ModelError::UnsupportedFormat("truncated \\u escape".into())
                            })?;
                            if !hex.is_ascii_hexdigit() {
                                return Err(ModelError::UnsupportedFormat(
                                    "invalid hex digit in \\u escape".into(),
                                ));
                            }
                            self.pos += 1;
                        }
                    } else if !matches!(esc, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't')
                    {
                        return Err(ModelError::UnsupportedFormat(
                            "invalid JSON escape character".into(),
                        ));
                    }
                }
                0x00..=0x1F => {
                    return Err(ModelError::UnsupportedFormat(
                        "unescaped control byte in FITQ header JSON string".into(),
                    ));
                }
                _ => self.pos += 1,
            }
        }
        Err(ModelError::UnsupportedFormat(
            "unterminated string in FITQ header JSON".into(),
        ))
    }
}
