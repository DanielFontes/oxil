//! Clean-room incremental byte-level JSON & JSON Schema pushdown automaton.
//!
//! Enforces RFC-8259 JSON syntax and JSON Schema constraints (`type`, `properties`, `required`,
//! `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf`,
//! `$defs`/`definitions` `$ref`) with zero external dependencies, single-branch arbitrary-size
//! `enum` matching, fixed-point depth lookahead (zero dead-ends), and O(1) first-byte pruning.

use serde_json::Value;

use crate::grammar_lex::{
    NumPhase, StrEsc, Utf8State, decode_json_key, is_ws, num_can_end, step_json_string_byte,
    step_num_byte, unmark_ws,
};
use crate::grammar_types::{AdditionalProps, MAX_JSON_DEPTH, SchemaArena, SchemaId, SchemaNode};

/// Maximum parallel NFA branches tracked across `anyOf` / `oneOf` alternatives.
const MAX_NFA_BRANCHES: usize = 32;
/// Guard against cyclic `anyOf`/`$ref` expansions.
pub(super) const MAX_ANYOF_DEPTH: usize = 16;
/// Maximum trailing whitespace bytes accepted after a top-level JSON value completes.
pub(super) const MAX_DONE_TRAILING_WS: u8 = 4;

/// Maximum consecutive whitespace bytes accepted between structural tokens.
///
/// Whitespace is legal at every structural position, so with no bound a model whose preferred
/// token the mask forbids can emit filler until `max_tokens` while staying schema-valid, which
/// spends the budget and reports `finish_reason: length` instead of an answer.
/// `MAX_DONE_TRAILING_WS` already bounds the same hazard after a complete document. The bound
/// cannot reject anyone's JSON, because the automaton only ever consumes bytes generated under
/// a mask it produced itself and is never fed a document to validate. Reaching the bound
/// therefore withdraws whitespace from the mask rather than failing: a model indenting deeply
/// is carried on to the next structural byte, which keeps the document valid and merely less
/// indented. Two spaces per level stay available to depth 15.
pub(super) const MAX_INTERIOR_WS: u16 = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ContainerFrame {
    Object {
        schema: SchemaId,
        seen_keys: Vec<String>,
        expecting_colon: bool,
        pending_val: Option<SchemaId>,
        has_any: bool,
    },
    Array {
        schema: SchemaId,
        count: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ActiveAtom {
    ValueStart(SchemaId),
    ObjOpenOrKey(SchemaId),
    ObjKey {
        schema: SchemaId,
        raw: Vec<u8>,
        esc: StrEsc,
        utf8: Utf8State,
    },
    ObjColon,
    ObjAfterValue,
    ArrOpenOrElem(SchemaId),
    ArrAfterValue,
    Str {
        esc: StrEsc,
        utf8: Utf8State,
    },
    Num {
        integer_only: bool,
        phase: NumPhase,
    },
    Literal {
        target: &'static [u8],
        pos: usize,
    },
    SchemaLiteral {
        schema: SchemaId,
        pos: usize,
    },
    /// Single-branch prefix tracker for arbitrary-size `SchemaNode::Enum` lists.
    SchemaEnum {
        schema: SchemaId,
        raw: Vec<u8>,
    },
    Done(u8),
}

/// Returns `true` where whitespace separates tokens instead of carrying meaning.
///
/// `ObjKey` and `Str` take whitespace as string content, and the numeric, literal and enum atoms
/// read it as a terminator that makes structural progress, so none of them are filler positions.
/// `Done` carries its own tighter bound.
pub(super) const fn is_filler_position(atom: &ActiveAtom) -> bool {
    matches!(
        atom,
        ActiveAtom::ValueStart(_)
            | ActiveAtom::ObjOpenOrKey(_)
            | ActiveAtom::ObjColon
            | ActiveAtom::ObjAfterValue
            | ActiveAtom::ArrOpenOrElem(_)
            | ActiveAtom::ArrAfterValue
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BranchState {
    pub(super) atom: ActiveAtom,
    pub(super) stack: Vec<ContainerFrame>,
}

/// Incremental byte-level JSON Schema automaton supporting parallel `anyOf`/`oneOf` branches.
#[derive(Debug, Clone)]
pub struct JsonSchemaAutomaton {
    pub(super) arena: SchemaArena,
    branches: Vec<BranchState>,
    /// Consecutive filler bytes consumed at the current position, bounded by `MAX_INTERIOR_WS`.
    ws_run: u16,
}

impl JsonSchemaAutomaton {
    /// Builds an automaton accepting any valid RFC-8259 JSON object.
    #[must_use]
    pub fn json_object() -> Self {
        let arena = SchemaArena::json_object();
        let root = arena.root;
        Self {
            arena,
            branches: vec![BranchState {
                atom: ActiveAtom::ValueStart(root),
                stack: Vec::new(),
            }],
            ws_run: 0,
        }
    }

    /// Compiles a JSON Schema document into an incremental byte automaton.
    pub fn from_schema(schema: &Value) -> Result<Self, String> {
        let arena = SchemaArena::from_schema(schema)?;
        let root = arena.root;
        Ok(Self {
            arena,
            branches: vec![BranchState {
                atom: ActiveAtom::ValueStart(root),
                stack: Vec::new(),
            }],
            ws_run: 0,
        })
    }

    /// Returns `true` when at least one active branch has completed the top-level JSON value.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.branches.iter().any(|b| {
            matches!(b.atom, ActiveAtom::Done(_))
                || (b.stack.is_empty()
                    && matches!(b.atom, ActiveAtom::Num { phase, .. } if num_can_end(phase)))
                || (b.stack.is_empty() && self.enum_can_end(&b.atom))
        })
    }

    /// Returns a 256-entry lookup table of bytes accepted as the immediate next byte.
    #[must_use]
    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut mask = [false; 256];
        for br in &self.branches {
            self.fill_branch_mask(br, &mut mask);
        }
        if self.ws_run >= MAX_INTERIOR_WS
            && self.branches.iter().all(|br| is_filler_position(&br.atom))
        {
            unmark_ws(&mut mask);
        }
        mask
    }

    /// Returns `true` if feeding `bytes` leaves at least one live valid state.
    #[must_use]
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        self.try_advance_bytes(bytes).is_some()
    }

    /// Advances the automaton by `bytes`, returning `false` without mutating if rejected.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        if let Some((next, ws_run)) = self.try_advance_bytes(bytes) {
            self.branches = next;
            self.ws_run = ws_run;
            true
        } else {
            false
        }
    }

    fn try_advance_bytes(&self, bytes: &[u8]) -> Option<(Vec<BranchState>, u16)> {
        let mut cur = self.branches.clone();
        let mut next = Vec::with_capacity(cur.len());
        let mut ws_run = self.ws_run;
        for &b in bytes {
            // Count only filler the model could emit without end: whitespace that every live
            // branch reads as separation. One branch inside a string makes the byte content,
            // and leaving the run uncounted is the safe direction.
            let filler = is_ws(b) && cur.iter().all(|br| is_filler_position(&br.atom));
            if filler && ws_run >= MAX_INTERIOR_WS {
                return None;
            }
            next.clear();
            for br in &cur {
                self.step_branch(br, b, &mut next);
            }
            if next.is_empty() {
                return None;
            }
            ws_run = if filler { ws_run + 1 } else { 0 };
            std::mem::swap(&mut cur, &mut next);
        }
        Some((cur, ws_run))
    }

    /// Pushes a branch with inline deduplication before checking `MAX_NFA_BRANCHES`.
    pub(super) fn push_branch(out: &mut Vec<BranchState>, br: BranchState) {
        if out.len() < MAX_NFA_BRANCHES && !out.iter().any(|prev| prev == &br) {
            out.push(br);
        }
    }

    /// Returns `true` if `sid` can be satisfied without exceeding `MAX_JSON_DEPTH` from `stack_len`.
    pub(super) fn can_fit(&self, sid: SchemaId, stack_len: usize) -> bool {
        self.arena
            .min_depth(sid)
            .is_some_and(|d| stack_len.saturating_add(d) <= MAX_JSON_DEPTH)
    }

    pub(super) fn enum_can_end(&self, atom: &ActiveAtom) -> bool {
        if let ActiveAtom::SchemaEnum { schema, raw } = atom
            && let SchemaNode::Enum(items) = self.arena.get(*schema)
        {
            return items.iter().any(|item| item.as_slice() == raw.as_slice());
        }
        false
    }

    pub(super) fn finish_value(mut stack: Vec<ContainerFrame>, out: &mut Vec<BranchState>) {
        match stack.last_mut() {
            None => Self::push_branch(
                out,
                BranchState {
                    atom: ActiveAtom::Done(0),
                    stack,
                },
            ),
            Some(ContainerFrame::Object { has_any, .. }) => {
                *has_any = true;
                Self::push_branch(
                    out,
                    BranchState {
                        atom: ActiveAtom::ObjAfterValue,
                        stack,
                    },
                );
            }
            Some(ContainerFrame::Array { count, .. }) => {
                *count += 1;
                Self::push_branch(
                    out,
                    BranchState {
                        atom: ActiveAtom::ArrAfterValue,
                        stack,
                    },
                );
            }
        }
    }

    pub(super) fn object_can_close(&self, schema: SchemaId, seen: &[String]) -> bool {
        let SchemaNode::Object {
            properties,
            required_indices,
            required_extra,
            ..
        } = self.arena.get(schema)
        else {
            return true;
        };
        required_indices
            .iter()
            .all(|&idx| seen.iter().any(|k| k == &properties[idx].name))
            && required_extra
                .iter()
                .all(|req| seen.iter().any(|k| k == req))
    }

    pub(super) fn object_can_add_key(
        &self,
        schema: SchemaId,
        seen: &[String],
        stack_len: usize,
    ) -> bool {
        let SchemaNode::Object {
            properties,
            additional,
            ..
        } = self.arena.get(schema)
        else {
            return true;
        };
        let prop_ok = properties
            .iter()
            .any(|p| !seen.iter().any(|s| s == &p.name) && self.can_fit(p.schema, stack_len));
        if prop_ok {
            return true;
        }
        match additional {
            AdditionalProps::AllowAny => true,
            AdditionalProps::Disallow => false,
            AdditionalProps::Schema(sid) => self.can_fit(*sid, stack_len),
        }
    }

    fn key_prefix_allowed(
        &self,
        schema: SchemaId,
        seen: &[String],
        raw: &[u8],
        stack_len: usize,
    ) -> bool {
        let SchemaNode::Object {
            properties,
            additional,
            ..
        } = self.arena.get(schema)
        else {
            return true;
        };
        match additional {
            AdditionalProps::AllowAny => true,
            AdditionalProps::Schema(sid) if self.can_fit(*sid, stack_len) => true,
            AdditionalProps::Disallow | AdditionalProps::Schema(_) => properties.iter().any(|p| {
                !seen.iter().any(|s| s == &p.name)
                    && self.can_fit(p.schema, stack_len)
                    && p.escaped_bytes.starts_with(raw)
            }),
        }
    }

    fn resolve_key_value_schema(
        &self,
        schema: SchemaId,
        seen: &[String],
        key: &str,
        stack_len: usize,
    ) -> Option<SchemaId> {
        if seen.iter().any(|k| k == key) {
            return None;
        }
        let SchemaNode::Object {
            properties,
            additional,
            ..
        } = self.arena.get(schema)
        else {
            return Some(SchemaId::ANY_SENTINEL);
        };
        if let Some(prop) = properties.iter().find(|p| p.name == key) {
            return self.can_fit(prop.schema, stack_len).then_some(prop.schema);
        }
        match additional {
            AdditionalProps::AllowAny => Some(SchemaId::ANY_SENTINEL),
            AdditionalProps::Disallow => None,
            AdditionalProps::Schema(sid) => self.can_fit(*sid, stack_len).then_some(*sid),
        }
    }

    pub(super) fn array_meta(&self, sid: SchemaId) -> (Option<SchemaId>, usize, Option<usize>) {
        match self.arena.get(sid) {
            SchemaNode::Array {
                items,
                min_items,
                max_items,
            } => (*items, *min_items, *max_items),
            _ => (None, 0, None),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step_branch(&self, br: &BranchState, b: u8, out: &mut Vec<BranchState>) {
        let depth = br.stack.len();
        match &br.atom {
            ActiveAtom::Done(ws) => {
                if is_ws(b) && *ws < MAX_DONE_TRAILING_WS {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Done(*ws + 1),
                            stack: br.stack.clone(),
                        },
                    );
                }
            }
            ActiveAtom::ValueStart(sid) => {
                if is_ws(b) {
                    Self::push_branch(out, br.clone());
                    return;
                }
                self.step_value_start(*sid, &br.stack, b, 0, out);
            }
            ActiveAtom::ObjOpenOrKey(sid) => {
                if is_ws(b) {
                    Self::push_branch(out, br.clone());
                    return;
                }
                let Some(ContainerFrame::Object {
                    seen_keys, has_any, ..
                }) = br.stack.last()
                else {
                    return;
                };
                if b == b'}' && !*has_any && self.object_can_close(*sid, seen_keys) {
                    let mut st = br.stack.clone();
                    st.pop();
                    Self::finish_value(st, out);
                } else if b == b'"' && self.object_can_add_key(*sid, seen_keys, depth) {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::ObjKey {
                                schema: *sid,
                                raw: Vec::new(),
                                esc: StrEsc::None,
                                utf8: Utf8State::Ready,
                            },
                            stack: br.stack.clone(),
                        },
                    );
                }
            }
            ActiveAtom::ObjKey {
                schema,
                raw,
                esc,
                utf8,
            } => {
                self.step_obj_key(*schema, raw, *esc, *utf8, &br.stack, b, out);
            }
            ActiveAtom::ObjColon => {
                if is_ws(b) {
                    Self::push_branch(out, br.clone());
                } else if b == b':' {
                    let mut st = br.stack.clone();
                    if let Some(ContainerFrame::Object {
                        expecting_colon,
                        pending_val,
                        ..
                    }) = st.last_mut()
                    {
                        *expecting_colon = false;
                        if let Some(vs) = pending_val.take() {
                            Self::push_branch(
                                out,
                                BranchState {
                                    atom: ActiveAtom::ValueStart(vs),
                                    stack: st,
                                },
                            );
                        }
                    }
                }
            }
            ActiveAtom::ObjAfterValue => {
                if is_ws(b) {
                    Self::push_branch(out, br.clone());
                    return;
                }
                let Some(ContainerFrame::Object {
                    schema, seen_keys, ..
                }) = br.stack.last()
                else {
                    return;
                };
                if b == b',' && self.object_can_add_key(*schema, seen_keys, depth) {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::ObjOpenOrKey(*schema),
                            stack: br.stack.clone(),
                        },
                    );
                } else if b == b'}' && self.object_can_close(*schema, seen_keys) {
                    let mut st = br.stack.clone();
                    st.pop();
                    Self::finish_value(st, out);
                }
            }
            ActiveAtom::ArrOpenOrElem(sid) => {
                if is_ws(b) {
                    Self::push_branch(out, br.clone());
                    return;
                }
                let (items, min_items, max_items) = self.array_meta(*sid);
                let count = match br.stack.last() {
                    Some(ContainerFrame::Array { count, .. }) => *count,
                    _ => 0,
                };
                if b == b']' && count == 0 && min_items == 0 {
                    let mut st = br.stack.clone();
                    st.pop();
                    Self::finish_value(st, out);
                } else if max_items.is_none_or(|mx| count < mx) {
                    let elem_sid = items.unwrap_or(SchemaId::ANY_SENTINEL);
                    if self.can_fit(elem_sid, depth) {
                        self.step_value_start(elem_sid, &br.stack, b, 0, out);
                    }
                }
            }
            ActiveAtom::ArrAfterValue => {
                if is_ws(b) {
                    Self::push_branch(out, br.clone());
                    return;
                }
                let Some(ContainerFrame::Array { schema, count }) = br.stack.last() else {
                    return;
                };
                let (items, min_items, max_items) = self.array_meta(*schema);
                let elem_sid = items.unwrap_or(SchemaId::ANY_SENTINEL);
                if b == b','
                    && max_items.is_none_or(|mx| *count < mx)
                    && self.can_fit(elem_sid, depth)
                {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::ValueStart(elem_sid),
                            stack: br.stack.clone(),
                        },
                    );
                } else if b == b']' && *count >= min_items {
                    let mut st = br.stack.clone();
                    st.pop();
                    Self::finish_value(st, out);
                }
            }
            ActiveAtom::Str { esc, utf8 } => {
                if let Some((n_esc, n_u8, closed)) = step_json_string_byte(*esc, *utf8, b) {
                    if closed {
                        Self::finish_value(br.stack.clone(), out);
                    } else {
                        Self::push_branch(
                            out,
                            BranchState {
                                atom: ActiveAtom::Str {
                                    esc: n_esc,
                                    utf8: n_u8,
                                },
                                stack: br.stack.clone(),
                            },
                        );
                    }
                }
            }
            ActiveAtom::Num {
                integer_only,
                phase,
            } => {
                if let Some(next_p) = step_num_byte(*integer_only, *phase, b) {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Num {
                                integer_only: *integer_only,
                                phase: next_p,
                            },
                            stack: br.stack.clone(),
                        },
                    );
                } else if num_can_end(*phase) {
                    let mut ended = Vec::new();
                    Self::finish_value(br.stack.clone(), &mut ended);
                    for eb in &ended {
                        self.step_branch(eb, b, out);
                    }
                }
            }
            ActiveAtom::Literal { target, pos } => {
                if target.get(*pos) == Some(&b) {
                    if *pos + 1 == target.len() {
                        Self::finish_value(br.stack.clone(), out);
                    } else {
                        Self::push_branch(
                            out,
                            BranchState {
                                atom: ActiveAtom::Literal {
                                    target,
                                    pos: *pos + 1,
                                },
                                stack: br.stack.clone(),
                            },
                        );
                    }
                }
            }
            ActiveAtom::SchemaLiteral { schema, pos } => {
                if let SchemaNode::Literal(target) = self.arena.get(*schema)
                    && target.get(*pos) == Some(&b)
                {
                    if *pos + 1 == target.len() {
                        Self::finish_value(br.stack.clone(), out);
                    } else {
                        Self::push_branch(
                            out,
                            BranchState {
                                atom: ActiveAtom::SchemaLiteral {
                                    schema: *schema,
                                    pos: *pos + 1,
                                },
                                stack: br.stack.clone(),
                            },
                        );
                    }
                }
            }
            ActiveAtom::SchemaEnum { schema, raw } => {
                if let SchemaNode::Enum(items) = self.arena.get(*schema) {
                    let exact_now = items.iter().any(|item| item.as_slice() == raw.as_slice());
                    let mut next_raw = raw.clone();
                    next_raw.push(b);
                    let mut has_longer = false;
                    let mut exact_next = false;
                    for item in items {
                        if item.starts_with(&next_raw) {
                            if item.len() == next_raw.len() {
                                exact_next = true;
                            } else {
                                has_longer = true;
                            }
                        }
                    }
                    if has_longer {
                        Self::push_branch(
                            out,
                            BranchState {
                                atom: ActiveAtom::SchemaEnum {
                                    schema: *schema,
                                    raw: next_raw,
                                },
                                stack: br.stack.clone(),
                            },
                        );
                    } else if exact_next {
                        Self::finish_value(br.stack.clone(), out);
                    }
                    if exact_now {
                        let mut ended = Vec::new();
                        Self::finish_value(br.stack.clone(), &mut ended);
                        for eb in &ended {
                            self.step_branch(eb, b, out);
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_obj_key(
        &self,
        schema: SchemaId,
        raw: &[u8],
        esc: StrEsc,
        utf8: Utf8State,
        stack: &[ContainerFrame],
        b: u8,
        out: &mut Vec<BranchState>,
    ) {
        let Some(ContainerFrame::Object { seen_keys, .. }) = stack.last() else {
            return;
        };
        let Some((n_esc, n_u8, closed)) = step_json_string_byte(esc, utf8, b) else {
            return;
        };
        if closed {
            let Ok(key_str) = decode_json_key(raw) else {
                return;
            };
            let Some(val_sid) =
                self.resolve_key_value_schema(schema, seen_keys, &key_str, stack.len())
            else {
                return;
            };
            let mut st = stack.to_vec();
            if let Some(ContainerFrame::Object {
                seen_keys: sk,
                expecting_colon,
                pending_val,
                ..
            }) = st.last_mut()
            {
                sk.push(key_str);
                *expecting_colon = true;
                *pending_val = Some(val_sid);
            }
            Self::push_branch(
                out,
                BranchState {
                    atom: ActiveAtom::ObjColon,
                    stack: st,
                },
            );
            return;
        }
        let mut next_raw = raw.to_vec();
        next_raw.push(b);
        if !self.key_prefix_allowed(schema, seen_keys, &next_raw, stack.len()) {
            return;
        }
        Self::push_branch(
            out,
            BranchState {
                atom: ActiveAtom::ObjKey {
                    schema,
                    raw: next_raw,
                    esc: n_esc,
                    utf8: n_u8,
                },
                stack: stack.to_vec(),
            },
        );
    }
}
