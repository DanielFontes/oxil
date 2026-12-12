//! Sequence slicing and concatenation helpers for compressed [`QsaLayerChunk`] payloads.

use oxil_backend::{MlxBackend, QuantizedInt8, Tensor, Tq4Tensor};

use crate::KvError;
use crate::pre_rope_store::{
    CompressedQsaPayload, QsaCompressed, QsaLayerChunk, RopeSplitTq4Payload,
};

impl QsaLayerChunk {
    /// Concatenates multiple sub-chunks of the same compression format along the sequence axis.
    pub fn concat_seq(backend: &MlxBackend, parts: &[Self]) -> Result<Self, KvError> {
        let first = parts
            .first()
            .ok_or_else(|| KvError::InvalidRange("empty QsaLayerChunk concat".into()))?;
        if parts.len() == 1 {
            return Ok(first.clone());
        }
        match first.compressed.as_ref() {
            Some(QsaCompressed::RopeSplitTq4(f)) => concat_rope_split(backend, first, parts, f),
            Some(QsaCompressed::Int8(f)) => concat_int8(backend, first, parts, f),
            None => Ok(Self {
                pre_rope_k: concat_tree(
                    backend,
                    parts.iter().map(|p| p.pre_rope_k.clone()).collect(),
                    2,
                )?,
                values: concat_tree(backend, parts.iter().map(|p| p.values.clone()).collect(), 2)?,
                raw_index_keys: concat_tree(
                    backend,
                    parts.iter().map(|p| p.raw_index_keys.clone()).collect(),
                    1,
                )?,
                compressed: None,
            }),
        }
    }

    /// Slices token range `[start..end)` along the sequence axis.
    pub fn slice_tokens(
        &self,
        backend: &MlxBackend,
        start: usize,
        end: usize,
    ) -> Result<Self, KvError> {
        let s = to_i32(start)?;
        let e = to_i32(end)?;
        match self.compressed.as_ref() {
            Some(QsaCompressed::RopeSplitTq4(r)) => Ok(Self {
                pre_rope_k: self.pre_rope_k.clone(),
                values: self.values.clone(),
                raw_index_keys: self.raw_index_keys.clone(),
                compressed: Some(QsaCompressed::RopeSplitTq4(RopeSplitTq4Payload {
                    k_rope_int8: slice_int8_axis2(backend, &r.k_rope_int8, s, e)?,
                    k_nope_tq4: slice_tq4_axis2(backend, &r.k_nope_tq4, s, e)?,
                    values_tq4: slice_tq4_axis2(backend, &r.values_tq4, s, e)?,
                    raw_index_keys_int8: slice_int8_axis1(backend, &r.raw_index_keys_int8, s, e)?,
                    rotary_dim: r.rotary_dim,
                })),
            }),
            Some(QsaCompressed::Int8(c)) => Ok(Self {
                pre_rope_k: self.pre_rope_k.clone(),
                values: self.values.clone(),
                raw_index_keys: self.raw_index_keys.clone(),
                compressed: Some(QsaCompressed::Int8(CompressedQsaPayload {
                    pre_rope_k_int8: slice_int8_axis2(backend, &c.pre_rope_k_int8, s, e)?,
                    values_int8: slice_int8_axis2(backend, &c.values_int8, s, e)?,
                    raw_index_keys_int8: slice_int8_axis1(backend, &c.raw_index_keys_int8, s, e)?,
                    rotary_dim: c.rotary_dim,
                })),
            }),
            None => slice_uncompressed(backend, self, s, e),
        }
    }
}

fn concat_rope_split(
    backend: &MlxBackend,
    first: &QsaLayerChunk,
    parts: &[QsaLayerChunk],
    head: &RopeSplitTq4Payload,
) -> Result<QsaLayerChunk, KvError> {
    let n = parts.len();
    let (mut rope_q, mut rope_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut static_c, mut static_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut val_c, mut val_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut idx_q, mut idx_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for p in parts {
        let Some(QsaCompressed::RopeSplitTq4(r)) = p.compressed.as_ref() else {
            return Err(KvError::InvalidRange("mixed QSA formats in concat".into()));
        };
        rope_q.push(r.k_rope_int8.data.clone());
        rope_s.push(r.k_rope_int8.scales.clone());
        static_c.push(r.k_nope_tq4.codes.clone());
        static_s.push(r.k_nope_tq4.scales.clone());
        val_c.push(r.values_tq4.codes.clone());
        val_s.push(r.values_tq4.scales.clone());
        idx_q.push(r.raw_index_keys_int8.data.clone());
        idx_s.push(r.raw_index_keys_int8.scales.clone());
    }
    Ok(QsaLayerChunk {
        pre_rope_k: first.pre_rope_k.clone(),
        values: first.values.clone(),
        raw_index_keys: first.raw_index_keys.clone(),
        compressed: Some(QsaCompressed::RopeSplitTq4(RopeSplitTq4Payload {
            k_rope_int8: QuantizedInt8 {
                data: concat_tree(backend, rope_q, 2)?,
                scales: concat_tree(backend, rope_s, 2)?,
            },
            k_nope_tq4: Tq4Tensor {
                codes: concat_tree(backend, static_c, 2)?,
                scales: concat_tree(backend, static_s, 2)?,
            },
            values_tq4: Tq4Tensor {
                codes: concat_tree(backend, val_c, 2)?,
                scales: concat_tree(backend, val_s, 2)?,
            },
            raw_index_keys_int8: QuantizedInt8 {
                data: concat_tree(backend, idx_q, 1)?,
                scales: concat_tree(backend, idx_s, 1)?,
            },
            rotary_dim: head.rotary_dim,
        })),
    })
}

fn concat_int8(
    backend: &MlxBackend,
    first: &QsaLayerChunk,
    parts: &[QsaLayerChunk],
    head: &CompressedQsaPayload,
) -> Result<QsaLayerChunk, KvError> {
    let n = parts.len();
    let (mut k_q, mut k_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut v_q, mut v_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut ix_q, mut ix_s) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for p in parts {
        let Some(QsaCompressed::Int8(c)) = p.compressed.as_ref() else {
            return Err(KvError::InvalidRange("mixed QSA formats in concat".into()));
        };
        k_q.push(c.pre_rope_k_int8.data.clone());
        k_s.push(c.pre_rope_k_int8.scales.clone());
        v_q.push(c.values_int8.data.clone());
        v_s.push(c.values_int8.scales.clone());
        ix_q.push(c.raw_index_keys_int8.data.clone());
        ix_s.push(c.raw_index_keys_int8.scales.clone());
    }
    Ok(QsaLayerChunk {
        pre_rope_k: first.pre_rope_k.clone(),
        values: first.values.clone(),
        raw_index_keys: first.raw_index_keys.clone(),
        compressed: Some(QsaCompressed::Int8(CompressedQsaPayload {
            pre_rope_k_int8: QuantizedInt8 {
                data: concat_tree(backend, k_q, 2)?,
                scales: concat_tree(backend, k_s, 2)?,
            },
            values_int8: QuantizedInt8 {
                data: concat_tree(backend, v_q, 2)?,
                scales: concat_tree(backend, v_s, 2)?,
            },
            raw_index_keys_int8: QuantizedInt8 {
                data: concat_tree(backend, ix_q, 1)?,
                scales: concat_tree(backend, ix_s, 1)?,
            },
            rotary_dim: head.rotary_dim,
        })),
    })
}

fn slice_uncompressed(
    backend: &MlxBackend,
    layer: &QsaLayerChunk,
    s: i32,
    e: i32,
) -> Result<QsaLayerChunk, KvError> {
    let ks = layer.pre_rope_k.shape();
    let is = layer.raw_index_keys.shape();
    let b = to_i32(ks.first().copied().unwrap_or(1))?;
    let n_kv = to_i32(ks.get(1).copied().unwrap_or(1))?;
    let hd = to_i32(ks.get(3).copied().unwrap_or(1))?;
    let id = to_i32(is.get(2).copied().unwrap_or(1))?;
    Ok(QsaLayerChunk {
        pre_rope_k: backend.slice(&layer.pre_rope_k, &[0, 0, s, 0], &[b, n_kv, e, hd])?,
        values: backend.slice(&layer.values, &[0, 0, s, 0], &[b, n_kv, e, hd])?,
        raw_index_keys: backend.slice(&layer.raw_index_keys, &[0, s, 0], &[b, e, id])?,
        compressed: None,
    })
}

fn slice_int8_axis2(
    backend: &MlxBackend,
    q: &QuantizedInt8,
    start: i32,
    end: i32,
) -> Result<QuantizedInt8, KvError> {
    let ds = q.data.shape();
    let ss = q.scales.shape();
    let b = to_i32(ds.first().copied().unwrap_or(1))?;
    let h = to_i32(ds.get(1).copied().unwrap_or(1))?;
    let dd = to_i32(ds.get(3).copied().unwrap_or(1))?;
    let sd = to_i32(ss.get(3).copied().unwrap_or(1))?;
    Ok(QuantizedInt8 {
        data: backend.slice(&q.data, &[0, 0, start, 0], &[b, h, end, dd])?,
        scales: backend.slice(&q.scales, &[0, 0, start, 0], &[b, h, end, sd])?,
    })
}

fn slice_int8_axis1(
    backend: &MlxBackend,
    q: &QuantizedInt8,
    start: i32,
    end: i32,
) -> Result<QuantizedInt8, KvError> {
    let ds = q.data.shape();
    let ss = q.scales.shape();
    let b = to_i32(ds.first().copied().unwrap_or(1))?;
    let dd = to_i32(ds.get(2).copied().unwrap_or(1))?;
    let sd = to_i32(ss.get(2).copied().unwrap_or(1))?;
    Ok(QuantizedInt8 {
        data: backend.slice(&q.data, &[0, start, 0], &[b, end, dd])?,
        scales: backend.slice(&q.scales, &[0, start, 0], &[b, end, sd])?,
    })
}

fn slice_tq4_axis2(
    backend: &MlxBackend,
    tq: &Tq4Tensor,
    start: i32,
    end: i32,
) -> Result<Tq4Tensor, KvError> {
    let cs = tq.codes.shape();
    let ss = tq.scales.shape();
    let b = to_i32(cs.first().copied().unwrap_or(1))?;
    let h = to_i32(cs.get(1).copied().unwrap_or(1))?;
    let cd = to_i32(cs.get(3).copied().unwrap_or(1))?;
    let sd = to_i32(ss.get(3).copied().unwrap_or(1))?;
    Ok(Tq4Tensor {
        codes: backend.slice(&tq.codes, &[0, 0, start, 0], &[b, h, end, cd])?,
        scales: backend.slice(&tq.scales, &[0, 0, start, 0], &[b, h, end, sd])?,
    })
}

fn concat_tree(backend: &MlxBackend, mut items: Vec<Tensor>, axis: i32) -> Result<Tensor, KvError> {
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut iter = items.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(backend.concat2(&a, &b, axis)?);
            } else {
                next.push(a);
            }
        }
        items = next;
    }
    items
        .into_iter()
        .next()
        .ok_or_else(|| KvError::InvalidRange("empty concat".into()))
}

fn to_i32(v: usize) -> Result<i32, KvError> {
    i32::try_from(v).map_err(|_| KvError::InvalidRange(format!("index {v} overflows i32")))
}
