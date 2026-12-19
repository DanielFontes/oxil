//! O(1) hot-session cache state snapshots and batched graph materialization (zero MLX graph leaks).

use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::decode::{AttnRollbackSnap, restore_attn_cache_exact, snapshot_attn_cache};
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::hot_mtp::HotMtpState;

struct GdnHotSnap {
    conv_state: Option<Tensor>,
    recurrent_state: Option<Tensor>,
    ple_conv_state: Option<Tensor>,
    ple_token_history: Vec<i64>,
}

enum LayerHotSnap {
    Gdn(GdnHotSnap),
    Attention(AttnRollbackSnap),
}

/// Lightweight (`~62-72 MiB` GDN states + `0` KV copy) snapshot enabling `< 1 ms` exact rewind
/// of a live [`Qwen4Cache`] back to a previous turn or prefill boundary.
pub struct HotSessionSnapshot {
    layers: Vec<LayerHotSnap>,
}

impl HotSessionSnapshot {
    /// Returns the total device bytes held by recurrent GDN states and QSA tails in this snapshot.
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|slot| match slot {
                LayerHotSnap::Gdn(g) => {
                    opt_nbytes(g.conv_state.as_ref())
                        + opt_nbytes(g.recurrent_state.as_ref())
                        + opt_nbytes(g.ple_conv_state.as_ref())
                }
                LayerHotSnap::Attention(a) => a.nbytes(),
            })
            .sum()
    }
}

fn opt_nbytes(t: Option<&Tensor>) -> u64 {
    t.map_or(0, |arr| arr.nbytes().as_bytes())
}

impl Qwen4Cache {
    /// Appends every live tensor in this cache to `batch`, returning the number of tensors queued.
    pub(crate) fn push_to_eval_batch(&self, batch: &mut oxil_backend::EvalBatch) -> usize {
        let mut count = 0usize;
        for slot in &self.layers {
            match slot {
                LayerCache::Gdn(g) => {
                    let gdn_tensors = [
                        g.conv_state.as_ref(),
                        g.recurrent_state.as_ref(),
                        g.ple_conv_state.as_ref(),
                    ];
                    for t in gdn_tensors.into_iter().flatten() {
                        batch.push(t);
                        count += 1;
                    }
                }
                LayerCache::Attention(a) => {
                    let attn_tensors = [
                        a.keys.as_ref(),
                        a.values.as_ref(),
                        a.raw_index_tail.as_ref(),
                        a.pooled_index_keys.as_ref(),
                        a.quest_bounds.as_ref(),
                    ];
                    for t in attn_tensors.into_iter().flatten() {
                        batch.push(t);
                        count += 1;
                    }
                    for tq in [a.k_tq4.as_ref(), a.v_tq4.as_ref()].into_iter().flatten() {
                        batch.push(&tq.codes);
                        batch.push(&tq.scales);
                        count += 2;
                    }
                }
            }
        }
        count
    }

    /// Materializes every live tensor in this cache (GDN states, KV, pooled keys, `quest_bounds`,
    /// and `raw_index_tail`) in one batched MLX eval, detaching all lazy ancestor computation
    /// graphs so multi-turn hot sessions never leak GPU active memory.
    pub fn materialize(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        let mut batch = backend.eval_batch();
        if self.push_to_eval_batch(&mut batch) > 0 {
            batch.eval()?;
        }
        Ok(())
    }

    /// Returns `true` if any QSA attention layer currently owns a `quest_bounds` tensor.
    #[must_use]
    pub fn has_quest_bounds(&self) -> bool {
        self.layers
            .iter()
            .any(|slot| matches!(slot, LayerCache::Attention(a) if a.quest_bounds.is_some()))
    }

    /// Materializes lazy `quest_bounds` across all QSA layers so long `< 131K` decodes never
    /// accumulate unevaluated super-page update chains while direct exact scoring is active.
    pub fn materialize_quest(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        let mut batch = backend.eval_batch();
        let mut count = 0usize;
        for slot in &self.layers {
            if let LayerCache::Attention(a) = slot
                && let Some(q) = a.quest_bounds.as_ref()
            {
                batch.push(q);
                count += 1;
            }
        }
        if count > 0 {
            oxil_backend::oxil_metal::clear_transient_residency();
            oxil_backend::oxil_metal::qwen4_clear_batch_residency();
            batch.eval()?;
        }
        Ok(())
    }

    /// Captures an O(1) snapshot of recurrent GDN states and QSA metadata pointers (`0` KV copy).
    #[must_use]
    pub fn snapshot_hot(&self) -> HotSessionSnapshot {
        let layers = self
            .layers
            .iter()
            .map(|slot| match slot {
                LayerCache::Gdn(g) => LayerHotSnap::Gdn(GdnHotSnap {
                    conv_state: g.conv_state.clone(),
                    recurrent_state: g.recurrent_state.clone(),
                    ple_conv_state: g.ple_conv_state.clone(),
                    ple_token_history: g.ple_token_history.clone(),
                }),
                LayerCache::Attention(a) => LayerHotSnap::Attention(snapshot_attn_cache(a)),
            })
            .collect();
        HotSessionSnapshot { layers }
    }

    /// Rewinds this live cache back to `snap` in `< 1 ms` without reallocating KV buffers.
    pub fn restore_hot(&mut self, snap: &HotSessionSnapshot) {
        for (slot, saved) in self.layers.iter_mut().zip(&snap.layers) {
            match (slot, saved) {
                (LayerCache::Gdn(g), LayerHotSnap::Gdn(s)) => {
                    g.conv_state.clone_from(&s.conv_state);
                    g.recurrent_state.clone_from(&s.recurrent_state);
                    g.ple_conv_state.clone_from(&s.ple_conv_state);
                    g.ple_token_history.clone_from(&s.ple_token_history);
                }
                (LayerCache::Attention(a), LayerHotSnap::Attention(s)) => {
                    restore_attn_cache_exact(a, s.clone());
                }
                _ => {}
            }
        }
    }

    /// Sets the 3D `M-RoPE` position delta on every softmax attention layer in this cache.
    pub fn set_mrope_position_delta(&mut self, delta: i32) {
        for slot in &mut self.layers {
            if let LayerCache::Attention(a) = slot {
                a.mrope_position_delta = delta;
            }
        }
    }

    /// Returns the active 3D `M-RoPE` position delta (`0` for pure-text caches).
    #[must_use]
    pub fn mrope_position_delta(&self) -> i32 {
        self.layers
            .iter()
            .find_map(|slot| match slot {
                LayerCache::Attention(a) => Some(a.mrope_position_delta),
                LayerCache::Gdn(_) => None,
            })
            .unwrap_or(0)
    }
}

/// Materializes target `Qwen4Cache`, `HotMtpState`, and `DFlashKvRing` together.
pub(super) fn materialize_hot_states(
    backend: &MlxBackend,
    cache: &Qwen4Cache,
    mtp_state: Option<&HotMtpState>,
    dflash_ring: Option<&DFlashKvRing>,
) -> Result<(), ModelError> {
    cache.materialize(backend)?;
    if let Some(ms) = mtp_state {
        ms.materialize(backend)?;
    }
    if let Some(ring) = dflash_ring {
        ring.materialize(backend)?;
    }
    Ok(())
}
