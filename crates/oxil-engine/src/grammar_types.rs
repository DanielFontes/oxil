//! Public structured-output constraint types and JSON Schema IR compiler (`SchemaArena`).
//!
//! Supports `$ref` (including recursive and ancestor-alias pointers via `SchemaNode::Ref`),
//! RFC 6901 array indices & percent-encoding, arbitrary-size `enum` (single-branch prefix trie),
//! `const`, `anyOf`/`oneOf` with sibling-constraint merging, `false` subschemas (`Unsatisfiable`),
//! and fixed-point `min_nesting_depth` lookahead preventing depth-cap dead-ends.

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::grammar_lex::json_escaped_key_inner;

/// Maximum JSON nesting depth permitted by the automaton (prevents unbounded stack growth).
pub(crate) const MAX_JSON_DEPTH: usize = 32;
const MAX_REF_HOPS: usize = 32;

/// Structured output constraint attached to an inference request.
#[derive(Debug, Clone, PartialEq)]
pub enum StructuredOutputConstraint {
    /// Enforce any valid RFC-8259 JSON object (`response_format: { "type": "json_object" }`).
    JsonObject,
    /// Enforce JSON conforming to the provided JSON Schema document.
    JsonSchema(Value),
    /// Enforce one or more native `Qwen4` `<tool_call>` invocations matching declared tools.
    ToolCall {
        /// Allowed tool definitions (`1` entry for forced named tool, `>= 1` for `required`/`any`).
        allowed_tools: Vec<ToolConstraintSpec>,
        /// When `true` (`"required"` / `"any"`), additional `<tool_call>` blocks may follow the first.
        allow_multiple: bool,
    },
}

/// Per-tool constraint specification extracted from `OpenAI` or Anthropic tool schemas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolConstraintSpec {
    /// Exact function name emitted in `<function=NAME>`.
    pub name: String,
    /// Required parameter names that must be emitted before `</function>`.
    pub required_params: Vec<String>,
    /// Optional closed set of declared parameter names when `additionalProperties: false`.
    pub allowed_params: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SchemaId(pub(crate) u16);

impl SchemaId {
    pub(crate) const ANY_SENTINEL: Self = Self(u16::MAX);
}

#[derive(Debug, Clone)]
pub(crate) enum AdditionalProps {
    AllowAny,
    Disallow,
    Schema(SchemaId),
}

#[derive(Debug, Clone)]
pub(crate) struct ObjectProp {
    pub(crate) name: String,
    /// Canonical JSON-encoded inner bytes of `name` (without enclosing quotes).
    pub(crate) escaped_bytes: Vec<u8>,
    pub(crate) schema: SchemaId,
}

#[derive(Debug, Clone)]
pub(crate) enum SchemaNode {
    Any,
    Unsatisfiable,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Literal(Vec<u8>),
    /// Arbitrary-size enum compiled to a single prefix-matched automaton branch.
    Enum(Vec<Vec<u8>>),
    Object {
        properties: Vec<ObjectProp>,
        required_indices: Vec<usize>,
        required_extra: Vec<String>,
        additional: AdditionalProps,
    },
    Array {
        items: Option<SchemaId>,
        min_items: usize,
        max_items: Option<usize>,
    },
    AnyOf(Vec<SchemaId>),
    /// Indirection preserving `$ref` identity even across ancestor/mutual recursion.
    Ref(SchemaId),
}

/// Pre-compiled JSON Schema arena with fixed-point minimum nesting depth per node.
#[derive(Debug, Clone)]
pub(crate) struct SchemaArena {
    pub(crate) nodes: Vec<SchemaNode>,
    min_depths: Vec<Option<usize>>,
    pub(crate) root: SchemaId,
}

impl SchemaArena {
    pub(crate) fn json_object() -> Self {
        Self {
            nodes: vec![SchemaNode::Object {
                properties: Vec::new(),
                required_indices: Vec::new(),
                required_extra: Vec::new(),
                additional: AdditionalProps::AllowAny,
            }],
            min_depths: vec![Some(1)],
            root: SchemaId(0),
        }
    }

    pub(crate) fn from_schema(root_doc: &Value) -> Result<Self, String> {
        let mut arena = Self {
            nodes: Vec::new(),
            min_depths: Vec::new(),
            root: SchemaId(0),
        };
        let mut ref_cache: HashMap<String, SchemaId> = HashMap::new();
        // Reserve root slot for `"#"` self-references before compiling the root document.
        let root_slot = arena.push(SchemaNode::Unsatisfiable)?;
        ref_cache.insert("#".to_owned(), root_slot);
        let compiled = arena.compile(root_doc, root_doc, &mut ref_cache, 0)?;
        if compiled != root_slot {
            arena.nodes[usize::from(root_slot.0)] = SchemaNode::Ref(compiled);
        }
        arena.root = root_slot;
        arena.compute_min_depths();
        match arena.min_depth(arena.root) {
            None => Err("JSON schema is unsatisfiable".to_owned()),
            Some(d) if d > MAX_JSON_DEPTH => Err(format!(
                "JSON schema minimum nesting depth ({d}) exceeds limit ({MAX_JSON_DEPTH})"
            )),
            Some(_) => Ok(arena),
        }
    }

    fn push(&mut self, node: SchemaNode) -> Result<SchemaId, String> {
        let len = self.nodes.len();
        if len >= usize::from(u16::MAX - 1) {
            return Err("JSON schema exceeds maximum node count".to_owned());
        }
        let id = u16::try_from(len).map_err(|_| "JSON schema node index overflow".to_owned())?;
        self.nodes.push(node);
        Ok(SchemaId(id))
    }

    /// Resolves `id` through any `SchemaNode::Ref` chain (cycle-guarded).
    pub(crate) fn resolve_id(&self, mut id: SchemaId) -> SchemaId {
        if id == SchemaId::ANY_SENTINEL {
            return id;
        }
        for _ in 0..MAX_REF_HOPS {
            match self.nodes.get(usize::from(id.0)) {
                Some(SchemaNode::Ref(next)) => id = *next,
                Some(_) => return id,
                None => return SchemaId::ANY_SENTINEL,
            }
        }
        // Pure cycle with no concrete node -> treat as Unsatisfiable.
        SchemaId(u16::MAX - 1)
    }

    pub(crate) fn get(&self, id: SchemaId) -> &SchemaNode {
        if id == SchemaId::ANY_SENTINEL {
            return &SchemaNode::Any;
        }
        let resolved = self.resolve_id(id);
        if resolved == SchemaId::ANY_SENTINEL {
            return &SchemaNode::Any;
        }
        self.nodes
            .get(usize::from(resolved.0))
            .unwrap_or(&SchemaNode::Unsatisfiable)
    }

    /// Minimum container nesting depth needed to satisfy `id` (`None` = unsatisfiable).
    pub(crate) fn min_depth(&self, id: SchemaId) -> Option<usize> {
        if id == SchemaId::ANY_SENTINEL {
            return Some(0);
        }
        self.min_depths.get(usize::from(id.0)).copied().flatten()
    }

    fn compute_min_depths(&mut self) {
        let n = self.nodes.len();
        self.min_depths = vec![None; n];
        for _ in 0..=(n.min(MAX_JSON_DEPTH + 4)) {
            let mut changed = false;
            for i in 0..n {
                let next = match &self.nodes[i] {
                    SchemaNode::Any
                    | SchemaNode::Null
                    | SchemaNode::Boolean
                    | SchemaNode::Integer
                    | SchemaNode::Number
                    | SchemaNode::String
                    | SchemaNode::Literal(_) => Some(0),
                    SchemaNode::Enum(items) => (!items.is_empty()).then_some(0),
                    SchemaNode::Unsatisfiable => None,
                    SchemaNode::Ref(target) => self.min_depths[usize::from(target.0)],
                    SchemaNode::AnyOf(alts) => alts
                        .iter()
                        .filter_map(|a| self.min_depths[usize::from(a.0)])
                        .min(),
                    SchemaNode::Array {
                        items,
                        min_items,
                        max_items,
                    } => {
                        if *min_items == 0 {
                            Some(1)
                        } else if max_items.is_some_and(|mx| *min_items > mx) {
                            None
                        } else {
                            let elem_d = match items {
                                Some(it) => self.min_depths[usize::from(it.0)],
                                None => Some(0),
                            };
                            elem_d.map(|d| d.saturating_add(1))
                        }
                    }
                    SchemaNode::Object {
                        properties,
                        required_indices,
                        required_extra,
                        additional,
                    } => {
                        let mut max_child = 0usize;
                        let mut ok = true;
                        for &idx in required_indices {
                            if let Some(d) = self.min_depths[usize::from(properties[idx].schema.0)]
                            {
                                max_child = max_child.max(d);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok && !required_extra.is_empty() {
                            match additional {
                                AdditionalProps::Disallow => ok = false,
                                AdditionalProps::AllowAny => {}
                                AdditionalProps::Schema(sid) => {
                                    if let Some(d) = self.min_depths[usize::from(sid.0)] {
                                        max_child = max_child.max(d);
                                    } else {
                                        ok = false;
                                    }
                                }
                            }
                        }
                        ok.then(|| max_child.saturating_add(1))
                    }
                };
                if next != self.min_depths[i] {
                    self.min_depths[i] = next;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn compile(
        &mut self,
        doc: &Value,
        root_doc: &Value,
        ref_cache: &mut HashMap<String, SchemaId>,
        depth: usize,
    ) -> Result<SchemaId, String> {
        if depth > MAX_JSON_DEPTH + 4 {
            return Err("JSON schema exceeds maximum nesting depth (32)".to_owned());
        }
        if let Value::Bool(b) = doc {
            return self.push(if *b {
                SchemaNode::Any
            } else {
                SchemaNode::Unsatisfiable
            });
        }
        let Some(obj) = doc.as_object() else {
            return Err("JSON schema node must be an object or boolean".to_owned());
        };
        if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
            if let Some(&cached) = ref_cache.get(ref_str) {
                return Ok(cached);
            }
            let target = resolve_json_pointer(root_doc, ref_str)
                .ok_or_else(|| format!("unresolved JSON schema $ref: {ref_str}"))?;
            let placeholder = self.push(SchemaNode::Unsatisfiable)?;
            ref_cache.insert(ref_str.to_owned(), placeholder);
            let compiled = self.compile(target, root_doc, ref_cache, depth + 1)?;
            if compiled != placeholder {
                self.nodes[usize::from(placeholder.0)] = SchemaNode::Ref(compiled);
            }
            return Ok(placeholder);
        }
        if let Some(cval) = obj.get("const") {
            let bytes = serde_json::to_vec(cval)
                .map_err(|e| format!("failed to serialize schema const: {e}"))?;
            return self.push(SchemaNode::Literal(bytes));
        }
        if let Some(evals) = obj.get("enum").and_then(Value::as_array) {
            if evals.is_empty() {
                return Err("JSON schema `enum` must not be empty".to_owned());
            }
            let mut items = Vec::with_capacity(evals.len());
            for v in evals {
                let bytes = serde_json::to_vec(v)
                    .map_err(|e| format!("failed to serialize schema enum item: {e}"))?;
                if !items.contains(&bytes) {
                    items.push(bytes);
                }
            }
            return if items.len() == 1 {
                let only = items.swap_remove(0);
                self.push(SchemaNode::Literal(only))
            } else {
                self.push(SchemaNode::Enum(items))
            };
        }
        if let Some(branches) = obj
            .get("anyOf")
            .or_else(|| obj.get("oneOf"))
            .and_then(Value::as_array)
        {
            if branches.is_empty() {
                return Err("JSON schema `anyOf`/`oneOf` must not be empty".to_owned());
            }
            let has_siblings = obj.keys().any(|k| {
                matches!(
                    k.as_str(),
                    "type"
                        | "properties"
                        | "required"
                        | "additionalProperties"
                        | "items"
                        | "minItems"
                        | "maxItems"
                )
            });
            let mut alts = Vec::with_capacity(branches.len());
            for b in branches {
                let effective = if has_siblings {
                    merge_sibling_schema(obj, b)
                } else {
                    b.clone()
                };
                alts.push(self.compile(&effective, root_doc, ref_cache, depth + 1)?);
            }
            return if alts.len() == 1 {
                Ok(alts[0])
            } else {
                self.push(SchemaNode::AnyOf(alts))
            };
        }
        if let Some(type_val) = obj.get("type") {
            match type_val {
                Value::String(t) => return self.compile_typed(t, obj, root_doc, ref_cache, depth),
                Value::Array(ts) if !ts.is_empty() => {
                    let mut alts = Vec::with_capacity(ts.len());
                    for t in ts {
                        let s = t.as_str().ok_or_else(|| {
                            "JSON schema `type` array must contain strings".to_owned()
                        })?;
                        alts.push(self.compile_typed(s, obj, root_doc, ref_cache, depth)?);
                    }
                    return if alts.len() == 1 {
                        Ok(alts[0])
                    } else {
                        self.push(SchemaNode::AnyOf(alts))
                    };
                }
                _ => {
                    return Err(
                        "JSON schema `type` must be a string or non-empty string array".to_owned(),
                    );
                }
            }
        }
        if obj.contains_key("properties")
            || obj.contains_key("required")
            || obj.contains_key("additionalProperties")
        {
            return self.compile_typed("object", obj, root_doc, ref_cache, depth);
        }
        if obj.contains_key("items") || obj.contains_key("minItems") || obj.contains_key("maxItems")
        {
            return self.compile_typed("array", obj, root_doc, ref_cache, depth);
        }
        self.push(SchemaNode::Any)
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &Map<String, Value>,
        root_doc: &Value,
        ref_cache: &mut HashMap<String, SchemaId>,
        depth: usize,
    ) -> Result<SchemaId, String> {
        match ty {
            "null" => self.push(SchemaNode::Null),
            "boolean" => self.push(SchemaNode::Boolean),
            "integer" => self.push(SchemaNode::Integer),
            "number" => self.push(SchemaNode::Number),
            "string" => self.push(SchemaNode::String),
            "object" => {
                let mut properties = Vec::new();
                if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                    for (k, v) in props {
                        let sid = self.compile(v, root_doc, ref_cache, depth + 1)?;
                        properties.push(ObjectProp {
                            escaped_bytes: json_escaped_key_inner(k),
                            name: k.clone(),
                            schema: sid,
                        });
                    }
                }
                let mut required_indices = Vec::new();
                let mut required_extra = Vec::new();
                if let Some(reqs) = obj.get("required").and_then(Value::as_array) {
                    for r in reqs {
                        if let Some(name) = r.as_str() {
                            if let Some(idx) = properties.iter().position(|p| p.name == name) {
                                if !required_indices.contains(&idx) {
                                    required_indices.push(idx);
                                }
                            } else if !required_extra.iter().any(|s| s == name) {
                                required_extra.push(name.to_owned());
                            }
                        }
                    }
                }
                let additional = match obj.get("additionalProperties") {
                    Some(Value::Bool(false)) => AdditionalProps::Disallow,
                    Some(Value::Bool(true)) | None => AdditionalProps::AllowAny,
                    Some(sub) => AdditionalProps::Schema(self.compile(
                        sub,
                        root_doc,
                        ref_cache,
                        depth + 1,
                    )?),
                };
                if matches!(additional, AdditionalProps::Disallow) && !required_extra.is_empty() {
                    return Err(format!(
                        "JSON schema requires undeclared property `{}` with additionalProperties=false",
                        required_extra[0]
                    ));
                }
                self.push(SchemaNode::Object {
                    properties,
                    required_indices,
                    required_extra,
                    additional,
                })
            }
            "array" => {
                let items = match obj.get("items") {
                    Some(sub) => Some(self.compile(sub, root_doc, ref_cache, depth + 1)?),
                    None => None,
                };
                let min_items = obj
                    .get("minItems")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let max_items = obj
                    .get("maxItems")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok());
                // An array whose element schema is uninhabited can hold no element, but that
                // cannot be decided here: a `$ref` inside a cycle is still the `Unsatisfiable`
                // placeholder its own compilation will replace, so a recursive array read its
                // own unfinished element as empty and capped itself at zero. The cap is also
                // unnecessary. `compute_min_depths` already yields `None` for an array that
                // needs an element it cannot have, and `can_fit` refuses an element whose
                // schema has no minimum depth, so both the automaton and the mask decline the
                // element without a bound on the count.
                if let Some(mx) = max_items
                    && min_items > mx
                {
                    return Err("JSON schema minItems > maxItems is unsatisfiable".to_owned());
                }
                self.push(SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                })
            }
            other => Err(format!("unsupported JSON schema type: {other}")),
        }
    }
}

fn merge_sibling_schema(parent: &Map<String, Value>, branch: &Value) -> Value {
    let Some(b_obj) = branch.as_object() else {
        return branch.clone();
    };
    let mut merged = Map::new();
    for (k, v) in parent {
        if k != "anyOf" && k != "oneOf" {
            merged.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in b_obj {
        if k == "required"
            && let (Some(Value::Array(p_req)), Some(b_req)) = (merged.get("required"), v.as_array())
        {
            let mut combined = p_req.clone();
            for item in b_req {
                if !combined.contains(item) {
                    combined.push(item.clone());
                }
            }
            merged.insert(k.clone(), Value::Array(combined));
        } else if k == "properties"
            && let (Some(Value::Object(p_props)), Some(b_props)) =
                (merged.get("properties"), v.as_object())
        {
            let mut combined = p_props.clone();
            for (pk, pv) in b_props {
                combined.insert(pk.clone(), pv.clone());
            }
            merged.insert(k.clone(), Value::Object(combined));
        } else {
            merged.insert(k.clone(), v.clone());
        }
    }
    Value::Object(merged)
}

pub(crate) fn resolve_json_pointer<'a>(root: &'a Value, ptr: &str) -> Option<&'a Value> {
    if ptr == "#" {
        return Some(root);
    }
    let rest = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let decoded = percent_decode(raw_seg);
        let seg = decoded.replace("~1", "/").replace("~0", "~");
        cur = match cur {
            Value::Object(map) => map.get(&seg)?,
            Value::Array(arr) => arr.get(seg.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_byte(bytes[i + 1]), hex_byte(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_owned())
}

const fn hex_byte(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
