//! RFC-8259 JSON lexical helpers (whitespace, numbers, strings with exact UTF-16 surrogate-pair
//! escape validation) and RFC-3629 exact incremental UTF-8 decoder state.

/// Exact RFC-3629 incremental UTF-8 decoder state preventing overlongs and UTF-16 surrogates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Utf8State {
    Ready,
    Cont1,
    Cont2,
    Cont3,
    /// After lead byte `0xE0`: next byte must be `0xA0..=0xBF`, then 1 continuation byte.
    E0,
    /// After lead byte `0xED`: next byte must be `0x80..=0x9F`, then 1 continuation byte.
    Ed,
    /// After lead byte `0xF0`: next byte must be `0x90..=0xBF`, then 2 continuation bytes.
    F0,
    /// After lead byte `0xF4`: next byte must be `0x80..=0x8F`, then 2 continuation bytes.
    F4,
}

#[inline]
pub(crate) const fn step_utf8_byte(state: Utf8State, b: u8) -> Option<Utf8State> {
    match state {
        Utf8State::Ready => match b {
            0x00..=0x7F => Some(Utf8State::Ready),
            0xC2..=0xDF => Some(Utf8State::Cont1),
            0xE0 => Some(Utf8State::E0),
            0xE1..=0xEC | 0xEE..=0xEF => Some(Utf8State::Cont2),
            0xED => Some(Utf8State::Ed),
            0xF0 => Some(Utf8State::F0),
            0xF1..=0xF3 => Some(Utf8State::Cont3),
            0xF4 => Some(Utf8State::F4),
            _ => None,
        },
        Utf8State::Cont1 => {
            if matches!(b, 0x80..=0xBF) {
                Some(Utf8State::Ready)
            } else {
                None
            }
        }
        Utf8State::Cont2 => {
            if matches!(b, 0x80..=0xBF) {
                Some(Utf8State::Cont1)
            } else {
                None
            }
        }
        Utf8State::Cont3 => {
            if matches!(b, 0x80..=0xBF) {
                Some(Utf8State::Cont2)
            } else {
                None
            }
        }
        Utf8State::E0 => {
            if matches!(b, 0xA0..=0xBF) {
                Some(Utf8State::Cont1)
            } else {
                None
            }
        }
        Utf8State::Ed => {
            if matches!(b, 0x80..=0x9F) {
                Some(Utf8State::Cont1)
            } else {
                None
            }
        }
        Utf8State::F0 => {
            if matches!(b, 0x90..=0xBF) {
                Some(Utf8State::Cont2)
            } else {
                None
            }
        }
        Utf8State::F4 => {
            if matches!(b, 0x80..=0x8F) {
                Some(Utf8State::Cont2)
            } else {
                None
            }
        }
    }
}

pub(crate) fn mark_utf8_cont_bytes(state: Utf8State, mask: &mut [bool; 256]) {
    let range = match state {
        Utf8State::Ready => return,
        Utf8State::Cont1 | Utf8State::Cont2 | Utf8State::Cont3 => 0x80u8..=0xBFu8,
        Utf8State::E0 => 0xA0u8..=0xBFu8,
        Utf8State::Ed => 0x80u8..=0x9Fu8,
        Utf8State::F0 => 0x90u8..=0xBFu8,
        Utf8State::F4 => 0x80u8..=0x8Fu8,
    };
    for b in range {
        mask[usize::from(b)] = true;
    }
}

/// Incremental JSON string escape state enforcing valid UTF-16 surrogate pairs (`\uD800..\uDBFF`
/// immediately followed by `\uDC00..\uDFFF`, forbidding lone surrogates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StrEsc {
    None,
    Backslash,
    UnicodeHex {
        rem: u8,
        acc: u16,
        expecting_low: bool,
    },
    /// Immediately after `\uD800..=\uDBFF`: only `\` is valid.
    NeedLowBackslash,
    /// Immediately after `\uD800..=\uDBFF\`: only `u` is valid.
    NeedLowU,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumPhase {
    AfterMinus,
    Zero,
    Int,
    Dot,
    Frac,
    ExpSign,
    ExpDigit,
    Exp,
}

#[inline]
pub(crate) const fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

pub(crate) fn mark_ws(mask: &mut [bool; 256]) {
    mask[usize::from(b' ')] = true;
    mask[usize::from(b'\t')] = true;
    mask[usize::from(b'\r')] = true;
    mask[usize::from(b'\n')] = true;
}

pub(crate) fn unmark_ws(mask: &mut [bool; 256]) {
    mask[usize::from(b' ')] = false;
    mask[usize::from(b'\t')] = false;
    mask[usize::from(b'\r')] = false;
    mask[usize::from(b'\n')] = false;
}

pub(crate) const fn start_num_byte(b: u8) -> Option<NumPhase> {
    match b {
        b'-' => Some(NumPhase::AfterMinus),
        b'0' => Some(NumPhase::Zero),
        b'1'..=b'9' => Some(NumPhase::Int),
        _ => None,
    }
}

pub(crate) const fn step_num_byte(integer_only: bool, phase: NumPhase, b: u8) -> Option<NumPhase> {
    match phase {
        NumPhase::AfterMinus => match b {
            b'0' => Some(NumPhase::Zero),
            b'1'..=b'9' => Some(NumPhase::Int),
            _ => None,
        },
        NumPhase::Zero => match b {
            b'.' if !integer_only => Some(NumPhase::Dot),
            b'e' | b'E' if !integer_only => Some(NumPhase::ExpSign),
            _ => None,
        },
        NumPhase::Int => match b {
            b'0'..=b'9' => Some(NumPhase::Int),
            b'.' if !integer_only => Some(NumPhase::Dot),
            b'e' | b'E' if !integer_only => Some(NumPhase::ExpSign),
            _ => None,
        },
        NumPhase::Dot => match b {
            b'0'..=b'9' => Some(NumPhase::Frac),
            _ => None,
        },
        NumPhase::Frac => match b {
            b'0'..=b'9' => Some(NumPhase::Frac),
            b'e' | b'E' => Some(NumPhase::ExpSign),
            _ => None,
        },
        NumPhase::ExpSign => match b {
            b'+' | b'-' => Some(NumPhase::ExpDigit),
            b'0'..=b'9' => Some(NumPhase::Exp),
            _ => None,
        },
        NumPhase::ExpDigit | NumPhase::Exp => match b {
            b'0'..=b'9' => Some(NumPhase::Exp),
            _ => None,
        },
    }
}

pub(crate) const fn num_can_end(phase: NumPhase) -> bool {
    matches!(
        phase,
        NumPhase::Zero | NumPhase::Int | NumPhase::Frac | NumPhase::Exp
    )
}

const fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

pub(crate) const fn step_json_string_byte(
    esc: StrEsc,
    utf8: Utf8State,
    b: u8,
) -> Option<(StrEsc, Utf8State, bool)> {
    if !matches!(utf8, Utf8State::Ready) {
        return match step_utf8_byte(utf8, b) {
            Some(next_u8) => Some((StrEsc::None, next_u8, false)),
            None => None,
        };
    }
    match esc {
        StrEsc::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                Some((StrEsc::None, Utf8State::Ready, false))
            }
            b'u' => Some((
                StrEsc::UnicodeHex {
                    rem: 4,
                    acc: 0,
                    expecting_low: false,
                },
                Utf8State::Ready,
                false,
            )),
            _ => None,
        },
        StrEsc::NeedLowBackslash => {
            if b == b'\\' {
                Some((StrEsc::NeedLowU, Utf8State::Ready, false))
            } else {
                None
            }
        }
        StrEsc::NeedLowU => {
            if b == b'u' {
                Some((
                    StrEsc::UnicodeHex {
                        rem: 4,
                        acc: 0,
                        expecting_low: true,
                    },
                    Utf8State::Ready,
                    false,
                ))
            } else {
                None
            }
        }
        StrEsc::UnicodeHex {
            rem,
            acc,
            expecting_low,
        } => {
            let Some(nib) = hex_nibble(b) else {
                return None;
            };
            let next_acc = (acc << 4) | nib;
            if expecting_low {
                if rem == 4 && nib != 0xD {
                    return None;
                }
                if rem == 3 && !matches!(nib, 0xC..=0xF) {
                    return None;
                }
            } else if rem == 3 && acc == 0xD && matches!(nib, 0xC..=0xF) {
                // Reject lone trailing surrogate `\uDC00..=\uDFFF` immediately at nibble 2.
                return None;
            }
            if rem <= 1 {
                if expecting_low {
                    if matches!(next_acc, 0xDC00..=0xDFFF) {
                        Some((StrEsc::None, Utf8State::Ready, false))
                    } else {
                        None
                    }
                } else if matches!(next_acc, 0xD800..=0xDBFF) {
                    Some((StrEsc::NeedLowBackslash, Utf8State::Ready, false))
                } else if matches!(next_acc, 0xDC00..=0xDFFF) {
                    None
                } else {
                    Some((StrEsc::None, Utf8State::Ready, false))
                }
            } else {
                Some((
                    StrEsc::UnicodeHex {
                        rem: rem - 1,
                        acc: next_acc,
                        expecting_low,
                    },
                    Utf8State::Ready,
                    false,
                ))
            }
        }
        StrEsc::None => match b {
            b'"' => Some((StrEsc::None, Utf8State::Ready, true)),
            b'\\' => Some((StrEsc::Backslash, Utf8State::Ready, false)),
            0x00..=0x1F => None,
            0x20..=0x7F => Some((StrEsc::None, Utf8State::Ready, false)),
            _ => match step_utf8_byte(Utf8State::Ready, b) {
                Some(next_u8) => Some((StrEsc::None, next_u8, false)),
                None => None,
            },
        },
    }
}

pub(crate) fn mark_str_bytes(esc: StrEsc, utf8: Utf8State, mask: &mut [bool; 256]) {
    if !matches!(utf8, Utf8State::Ready) {
        mark_utf8_cont_bytes(utf8, mask);
        return;
    }
    match esc {
        StrEsc::Backslash => {
            for b in *b"\"\\/bfnrtu" {
                mask[usize::from(b)] = true;
            }
        }
        StrEsc::NeedLowBackslash => {
            mask[usize::from(b'\\')] = true;
        }
        StrEsc::NeedLowU => {
            mask[usize::from(b'u')] = true;
        }
        StrEsc::UnicodeHex {
            rem,
            acc,
            expecting_low,
        } => {
            if expecting_low && rem == 4 {
                mask[usize::from(b'd')] = true;
                mask[usize::from(b'D')] = true;
            } else if expecting_low && rem == 3 {
                for b in *b"cdefCDEF" {
                    mask[usize::from(b)] = true;
                }
            } else if !expecting_low && rem == 3 && acc == 0xD {
                for b in *b"0123456789abAB" {
                    mask[usize::from(b)] = true;
                }
            } else {
                for b in (b'0'..=b'9').chain(b'a'..=b'f').chain(b'A'..=b'F') {
                    mask[usize::from(b)] = true;
                }
            }
        }
        StrEsc::None => {
            for b in 0x20u8..=0x7Fu8 {
                mask[usize::from(b)] = true;
            }
            for b in 0xC2u8..=0xF4u8 {
                mask[usize::from(b)] = true;
            }
        }
    }
}

pub(crate) fn json_escaped_key_inner(key: &str) -> Vec<u8> {
    let encoded = serde_json::to_vec(key).unwrap_or_else(|_| {
        let mut v = Vec::with_capacity(key.len() + 2);
        v.push(b'"');
        v.extend_from_slice(key.as_bytes());
        v.push(b'"');
        v
    });
    if encoded.len() >= 2 {
        encoded[1..encoded.len() - 1].to_vec()
    } else {
        Vec::new()
    }
}

pub(crate) fn decode_json_key(raw: &[u8]) -> Result<String, ()> {
    let mut wrapped = Vec::with_capacity(raw.len() + 2);
    wrapped.push(b'"');
    wrapped.extend_from_slice(raw);
    wrapped.push(b'"');
    serde_json::from_slice::<String>(&wrapped).map_err(|_| ())
}
