//! O(1) 256-byte first-byte acceptance mask builder for [`JsonSchemaAutomaton`].

use crate::grammar_lex::{
    StrEsc, Utf8State, mark_str_bytes, mark_ws, num_can_end, start_num_byte, step_num_byte,
};
use crate::grammar_schema::{
    ActiveAtom, BranchState, ContainerFrame, JsonSchemaAutomaton, MAX_ANYOF_DEPTH,
    MAX_DONE_TRAILING_WS,
};
use crate::grammar_types::{AdditionalProps, MAX_JSON_DEPTH, SchemaId, SchemaNode};

impl JsonSchemaAutomaton {
    pub(super) fn fill_branch_mask(&self, br: &BranchState, mask: &mut [bool; 256]) {
        let depth = br.stack.len();
        match &br.atom {
            ActiveAtom::Done(ws) => {
                if *ws < MAX_DONE_TRAILING_WS {
                    mark_ws(mask);
                }
            }
            ActiveAtom::ValueStart(sid) => {
                mark_ws(mask);
                self.mark_value_start(*sid, depth, 0, mask);
            }
            ActiveAtom::ObjOpenOrKey(sid) => {
                mark_ws(mask);
                if let Some(ContainerFrame::Object {
                    seen_keys, has_any, ..
                }) = br.stack.last()
                {
                    if !*has_any && self.object_can_close(*sid, seen_keys) {
                        mask[usize::from(b'}')] = true;
                    }
                    if self.object_can_add_key(*sid, seen_keys, depth) {
                        mask[usize::from(b'"')] = true;
                    }
                }
            }
            ActiveAtom::ObjKey {
                schema,
                raw,
                esc,
                utf8,
            } => {
                if let (
                    SchemaNode::Object {
                        properties,
                        additional,
                        ..
                    },
                    Some(ContainerFrame::Object { seen_keys, .. }),
                ) = (self.arena.get(*schema), br.stack.last())
                {
                    let extra_allowed = match additional {
                        AdditionalProps::AllowAny => true,
                        AdditionalProps::Disallow => false,
                        AdditionalProps::Schema(sid) => self.can_fit(*sid, depth),
                    };
                    if extra_allowed {
                        mark_str_bytes(*esc, *utf8, mask);
                    } else {
                        for p in properties {
                            if seen_keys.iter().any(|s| s == &p.name)
                                || !self.can_fit(p.schema, depth)
                            {
                                continue;
                            }
                            if p.escaped_bytes.starts_with(raw) {
                                if p.escaped_bytes.len() == raw.len() {
                                    mask[usize::from(b'"')] = true;
                                } else {
                                    mask[usize::from(p.escaped_bytes[raw.len()])] = true;
                                }
                            }
                        }
                    }
                } else {
                    mark_str_bytes(*esc, *utf8, mask);
                }
            }
            ActiveAtom::Str { esc, utf8 } => mark_str_bytes(*esc, *utf8, mask),
            ActiveAtom::ObjColon => {
                mark_ws(mask);
                mask[usize::from(b':')] = true;
            }
            ActiveAtom::ObjAfterValue => {
                mark_ws(mask);
                if let Some(ContainerFrame::Object {
                    schema, seen_keys, ..
                }) = br.stack.last()
                {
                    if self.object_can_add_key(*schema, seen_keys, depth) {
                        mask[usize::from(b',')] = true;
                    }
                    if self.object_can_close(*schema, seen_keys) {
                        mask[usize::from(b'}')] = true;
                    }
                }
            }
            ActiveAtom::ArrOpenOrElem(sid) => {
                mark_ws(mask);
                let (items, min_items, max_items) = self.array_meta(*sid);
                if min_items == 0 {
                    mask[usize::from(b']')] = true;
                }
                if max_items.is_none_or(|mx| mx > 0) {
                    let elem_sid = items.unwrap_or(SchemaId::ANY_SENTINEL);
                    if self.can_fit(elem_sid, depth) {
                        self.mark_value_start(elem_sid, depth, 0, mask);
                    }
                }
            }
            ActiveAtom::ArrAfterValue => {
                mark_ws(mask);
                if let Some(ContainerFrame::Array { schema, count }) = br.stack.last() {
                    let (items, min_items, max_items) = self.array_meta(*schema);
                    let elem_sid = items.unwrap_or(SchemaId::ANY_SENTINEL);
                    if max_items.is_none_or(|mx| *count < mx) && self.can_fit(elem_sid, depth) {
                        mask[usize::from(b',')] = true;
                    }
                    if *count >= min_items {
                        mask[usize::from(b']')] = true;
                    }
                }
            }
            ActiveAtom::Num {
                integer_only,
                phase,
            } => {
                for b in 0u8..=127u8 {
                    if step_num_byte(*integer_only, *phase, b).is_some() {
                        mask[usize::from(b)] = true;
                    }
                }
                if num_can_end(*phase) {
                    let mut ended = Vec::new();
                    Self::finish_value(br.stack.clone(), &mut ended);
                    for eb in &ended {
                        self.fill_branch_mask(eb, mask);
                    }
                }
            }
            ActiveAtom::Literal { target, pos } => {
                if let Some(&b) = target.get(*pos) {
                    mask[usize::from(b)] = true;
                }
            }
            ActiveAtom::SchemaLiteral { schema, pos } => {
                if let SchemaNode::Literal(target) = self.arena.get(*schema)
                    && let Some(&b) = target.get(*pos)
                {
                    mask[usize::from(b)] = true;
                }
            }
            ActiveAtom::SchemaEnum { schema, raw } => {
                if let SchemaNode::Enum(items) = self.arena.get(*schema) {
                    let mut exact_now = false;
                    for item in items {
                        if item.starts_with(raw) {
                            if item.len() == raw.len() {
                                exact_now = true;
                            } else {
                                mask[usize::from(item[raw.len()])] = true;
                            }
                        }
                    }
                    if exact_now {
                        let mut ended = Vec::new();
                        Self::finish_value(br.stack.clone(), &mut ended);
                        for eb in &ended {
                            self.fill_branch_mask(eb, mask);
                        }
                    }
                }
            }
        }
    }

    fn mark_value_start(
        &self,
        sid: SchemaId,
        stack_depth: usize,
        anyof_depth: usize,
        mask: &mut [bool; 256],
    ) {
        if anyof_depth > MAX_ANYOF_DEPTH {
            return;
        }
        let resolved = self.arena.resolve_id(sid);
        match self.arena.get(resolved) {
            SchemaNode::Unsatisfiable | SchemaNode::Ref(_) => {}
            SchemaNode::AnyOf(alts) => {
                for &a in alts {
                    self.mark_value_start(a, stack_depth, anyof_depth + 1, mask);
                }
            }
            SchemaNode::Any => {
                if stack_depth < MAX_JSON_DEPTH {
                    mask[usize::from(b'{')] = true;
                    mask[usize::from(b'[')] = true;
                }
                for b in *b"\"tfn-" {
                    mask[usize::from(b)] = true;
                }
                for b in b'0'..=b'9' {
                    mask[usize::from(b)] = true;
                }
            }
            SchemaNode::Null => mask[usize::from(b'n')] = true,
            SchemaNode::Boolean => {
                mask[usize::from(b't')] = true;
                mask[usize::from(b'f')] = true;
            }
            SchemaNode::Integer | SchemaNode::Number => {
                mask[usize::from(b'-')] = true;
                for b in b'0'..=b'9' {
                    mask[usize::from(b)] = true;
                }
            }
            SchemaNode::String => mask[usize::from(b'"')] = true,
            SchemaNode::Literal(t) => {
                if let Some(&b) = t.first() {
                    mask[usize::from(b)] = true;
                }
            }
            SchemaNode::Enum(items) => {
                for item in items {
                    if let Some(&b) = item.first() {
                        mask[usize::from(b)] = true;
                    }
                }
            }
            SchemaNode::Object { .. } => {
                if self.can_fit(resolved, stack_depth) {
                    mask[usize::from(b'{')] = true;
                }
            }
            SchemaNode::Array { .. } => {
                if self.can_fit(resolved, stack_depth) {
                    mask[usize::from(b'[')] = true;
                }
            }
        }
    }

    pub(super) fn step_value_start(
        &self,
        sid: SchemaId,
        stack: &[ContainerFrame],
        b: u8,
        anyof_depth: usize,
        out: &mut Vec<BranchState>,
    ) {
        if anyof_depth > MAX_ANYOF_DEPTH {
            return;
        }
        let resolved = self.arena.resolve_id(sid);
        match self.arena.get(resolved) {
            SchemaNode::Unsatisfiable | SchemaNode::Ref(_) => {}
            SchemaNode::AnyOf(alts) => {
                for &a in alts {
                    self.step_value_start(a, stack, b, anyof_depth + 1, out);
                }
            }
            SchemaNode::Any => Self::start_any_value(resolved, stack, b, out),
            SchemaNode::Null => {
                if b == b'n' {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Literal {
                                target: b"null",
                                pos: 1,
                            },
                            stack: stack.to_vec(),
                        },
                    );
                }
            }
            SchemaNode::Boolean => {
                if b == b't' {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Literal {
                                target: b"true",
                                pos: 1,
                            },
                            stack: stack.to_vec(),
                        },
                    );
                } else if b == b'f' {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Literal {
                                target: b"false",
                                pos: 1,
                            },
                            stack: stack.to_vec(),
                        },
                    );
                }
            }
            SchemaNode::Integer | SchemaNode::Number => {
                let int_only = matches!(self.arena.get(resolved), SchemaNode::Integer);
                if let Some(phase) = start_num_byte(b) {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Num {
                                integer_only: int_only,
                                phase,
                            },
                            stack: stack.to_vec(),
                        },
                    );
                }
            }
            SchemaNode::String => {
                if b == b'"' {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Str {
                                esc: StrEsc::None,
                                utf8: Utf8State::Ready,
                            },
                            stack: stack.to_vec(),
                        },
                    );
                }
            }
            SchemaNode::Literal(target) => {
                if target.first() == Some(&b) {
                    if target.len() == 1 {
                        Self::finish_value(stack.to_vec(), out);
                    } else {
                        Self::push_branch(
                            out,
                            BranchState {
                                atom: ActiveAtom::SchemaLiteral {
                                    schema: resolved,
                                    pos: 1,
                                },
                                stack: stack.to_vec(),
                            },
                        );
                    }
                }
            }
            SchemaNode::Enum(items) => {
                let mut has_longer = false;
                let mut exact = false;
                for item in items {
                    if item.first() == Some(&b) {
                        if item.len() == 1 {
                            exact = true;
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
                                schema: resolved,
                                raw: vec![b],
                            },
                            stack: stack.to_vec(),
                        },
                    );
                } else if exact {
                    Self::finish_value(stack.to_vec(), out);
                }
            }
            SchemaNode::Object { .. } => {
                if b == b'{' && self.can_fit(resolved, stack.len()) {
                    let mut st = stack.to_vec();
                    st.push(ContainerFrame::Object {
                        schema: resolved,
                        seen_keys: Vec::new(),
                        expecting_colon: false,
                        pending_val: None,
                        has_any: false,
                    });
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::ObjOpenOrKey(resolved),
                            stack: st,
                        },
                    );
                }
            }
            SchemaNode::Array { .. } => {
                if b == b'[' && self.can_fit(resolved, stack.len()) {
                    let mut st = stack.to_vec();
                    st.push(ContainerFrame::Array {
                        schema: resolved,
                        count: 0,
                    });
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::ArrOpenOrElem(resolved),
                            stack: st,
                        },
                    );
                }
            }
        }
    }

    fn start_any_value(sid: SchemaId, stack: &[ContainerFrame], b: u8, out: &mut Vec<BranchState>) {
        match b {
            b'{' if stack.len() < MAX_JSON_DEPTH => {
                let mut st = stack.to_vec();
                st.push(ContainerFrame::Object {
                    schema: sid,
                    seen_keys: Vec::new(),
                    expecting_colon: false,
                    pending_val: None,
                    has_any: false,
                });
                Self::push_branch(
                    out,
                    BranchState {
                        atom: ActiveAtom::ObjOpenOrKey(sid),
                        stack: st,
                    },
                );
            }
            b'[' if stack.len() < MAX_JSON_DEPTH => {
                let mut st = stack.to_vec();
                st.push(ContainerFrame::Array {
                    schema: sid,
                    count: 0,
                });
                Self::push_branch(
                    out,
                    BranchState {
                        atom: ActiveAtom::ArrOpenOrElem(sid),
                        stack: st,
                    },
                );
            }
            b'"' => Self::push_branch(
                out,
                BranchState {
                    atom: ActiveAtom::Str {
                        esc: StrEsc::None,
                        utf8: Utf8State::Ready,
                    },
                    stack: stack.to_vec(),
                },
            ),
            b't' => Self::push_branch(
                out,
                BranchState {
                    atom: ActiveAtom::Literal {
                        target: b"true",
                        pos: 1,
                    },
                    stack: stack.to_vec(),
                },
            ),
            b'f' => Self::push_branch(
                out,
                BranchState {
                    atom: ActiveAtom::Literal {
                        target: b"false",
                        pos: 1,
                    },
                    stack: stack.to_vec(),
                },
            ),
            b'n' => Self::push_branch(
                out,
                BranchState {
                    atom: ActiveAtom::Literal {
                        target: b"null",
                        pos: 1,
                    },
                    stack: stack.to_vec(),
                },
            ),
            _ => {
                if let Some(phase) = start_num_byte(b) {
                    Self::push_branch(
                        out,
                        BranchState {
                            atom: ActiveAtom::Num {
                                integer_only: false,
                                phase,
                            },
                            stack: stack.to_vec(),
                        },
                    );
                }
            }
        }
    }
}
