//! Decay-sparse deduplicated hybrid BF16/INT8 affine `GatedDeltaNet` chunk transitions (`HYPIC-Qwen4` Pillar C).
//!
//! Because `GatedDeltaNet` is strictly affine in its initial state `S_0`:
//! `S_end = S_0 @ M_j + U_j`, and `||M_j||_2 <= Gamma_h = prod_t g_{t, h}`,
//! ~75–85% of Qwen4 heads decay below `1e-3` over a file chunk (`U_j[h] == S_end[h]`).
//! We store `s_end` ONCE per chunk in BF16 (eliminating triple-`S_end` duplication), keep
//! active-head transition matrices `m_active` in BF16 so repeated compositions never compound
//! quantization error, and store additive `u_active` + probe `s_seam_reference` in group-32 INT8.

use oxil_backend::{GdnAffineInt8, MlxBackend, QuantizedInt8, Tensor};

use crate::KvError;

/// Deduplicated hybrid BF16/INT8 affine transition operators and boundary state for one GDN layer.
pub struct GdnLayerTransition {
    /// Single deduplicated BF16 recurrent state `[1, Hv, Dv, Dk]` at chunk end.
    ///
    /// Shared by `full` compose (inactive heads), `body` compose (inactive heads), and
    /// exact prefix boundary restoration.
    pub s_end: Tensor,
    /// Full-chunk active-head affine map (`None` on prefix-only Chunk 0 or short queries).
    pub full: Option<GdnAffineInt8>,
    /// Post-seam active-head affine map (`None` if chunk has no recorded body).
    pub body: Option<GdnAffineInt8>,
    /// Seam length used when extracting `body` (`0` if `body` is `None`).
    pub seam_tokens: usize,
    /// Trailing `conv1d` frame state `[1, K-1, conv_dim]` at the end of this chunk.
    pub conv_state_end: Tensor,
    /// Group-32 INT8 GDN state right after `[0..seam_tokens]` (probe layers only) for `DeltaS`.
    pub s_seam_reference: Option<QuantizedInt8>,
}

impl GdnLayerTransition {
    /// Composes `s_in` across this chunk (full or post-seam body) in `O(1)` GPU time.
    pub fn compose(
        &self,
        backend: &MlxBackend,
        s_in: &Tensor,
        use_body: bool,
    ) -> Result<Tensor, KvError> {
        let affine = if use_body {
            self.body.as_ref().ok_or_else(|| {
                KvError::InvalidRange("requested body affine compose on chunk without body".into())
            })?
        } else {
            self.full.as_ref().ok_or_else(|| {
                KvError::InvalidRange("requested full affine compose on prefix-only chunk".into())
            })?
        };
        Ok(backend.gdn_compose_affine_hybrid(s_in, &self.s_end, affine)?)
    }

    /// Restores this layer's end-of-chunk recurrent state (BF16) for exact prefix resume.
    #[must_use]
    pub fn restore_s_end(&self) -> Tensor {
        self.s_end.clone()
    }

    /// Returns device memory footprint of this layer's deduplicated transition tensors in bytes.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        let full_bytes = self.full.as_ref().map_or(0, GdnAffineInt8::nbytes);
        let body_bytes = self.body.as_ref().map_or(0, GdnAffineInt8::nbytes);
        let seam_ref_bytes = self
            .s_seam_reference
            .as_ref()
            .map_or(0, QuantizedInt8::nbytes);
        self.s_end.nbytes().as_bytes()
            + full_bytes
            + body_bytes
            + self.conv_state_end.nbytes().as_bytes()
            + seam_ref_bytes
    }
}

/// Complete `GatedDeltaNet` + Layer-1 `PLE` transition summary for one semantic prompt chunk.
pub struct GdnFileTransition {
    /// Number of tokens in this chunk.
    pub token_len: usize,
    /// One [`GdnLayerTransition`] per `GatedDeltaNet` layer in model order (30 layers on Qwen4-35B).
    pub layers: Vec<GdnLayerTransition>,
    /// Layer-1 PLE dilated `conv1d` trailing state at the end of this chunk, if present.
    pub ple_conv_state_end: Option<Tensor>,
    /// Layer-1 PLE trailing `ngram_size - 1` token IDs at the end of this chunk.
    pub ple_token_history_end: Vec<i64>,
}

impl GdnFileTransition {
    /// Total active long-memory value heads across all 30 GDN layers for `full` transitions.
    #[must_use]
    pub fn active_heads_full(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.full.as_ref().map_or(0, |f| f.active_v_heads.len()))
            .sum()
    }

    /// Total active long-memory value heads across all 30 GDN layers for `body` transitions.
    #[must_use]
    pub fn active_heads_body(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.body.as_ref().map_or(0, |b| b.active_v_heads.len()))
            .sum()
    }

    /// Total device memory footprint across all 30 GDN layers and PLE state in bytes.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        let gdn_bytes: u64 = self.layers.iter().map(GdnLayerTransition::nbytes).sum();
        let ple_bytes = self
            .ple_conv_state_end
            .as_ref()
            .map_or(0, |t| t.nbytes().as_bytes());
        gdn_bytes + ple_bytes
    }
}
