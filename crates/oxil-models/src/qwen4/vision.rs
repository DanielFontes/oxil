//! Native `Qwen4VisionTower` (27-layer `ViT`, bilinear 2D `pos_embed`, 2D Axial `RoPE`, `PatchMerger`).

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape};

use crate::ModelError;
use crate::config::QuantizationMap;
use crate::qwen4::mrope::build_vit_2d_axial_rope;
use crate::vision_config::VisionConfig;
use crate::weights::{EmbeddingWeights, LinearWeights, WeightStore};

const VIT_LN_EPS: f32 = 1e-6;

/// Resolves the vision tower tensor prefix across MLX (`vision_tower`), HF/FITQ (`model.visual`),
/// and flat (`visual`) checkpoint layouts.
pub(crate) fn resolve_vision_prefix(store: &WeightStore) -> Option<&'static str> {
    ["vision_tower", "model.visual", "visual"]
        .into_iter()
        .find(|prefix| store.contains(&format!("{prefix}.patch_embed.proj.weight")))
}

struct AffineLinear {
    weight: LinearWeights,
    bias: Tensor,
}

impl AffineLinear {
    fn load(
        store: &mut WeightStore,
        prefix: &str,
        quant: &QuantizationMap,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            weight: store.take_linear(prefix, quant)?,
            bias: store.take_tensor(&format!("{prefix}.bias"))?,
        })
    }

    fn forward(&self, backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
        let y = self.weight.forward(backend, x)?;
        Ok(backend.add(&y, &self.bias)?)
    }

    fn push_eval(&self, ev: &mut oxil_backend::EvalBatch) {
        self.weight.push_eval(ev);
        ev.push(&self.bias);
    }
}

struct AffineNorm {
    weight: Tensor,
    bias: Tensor,
}

impl AffineNorm {
    fn load(store: &mut WeightStore, prefix: &str) -> Result<Self, ModelError> {
        Ok(Self {
            weight: store.take_tensor(&format!("{prefix}.weight"))?,
            bias: store.take_tensor(&format!("{prefix}.bias"))?,
        })
    }

    fn forward(&self, backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
        Ok(backend.layer_norm(x, &self.weight, &self.bias, VIT_LN_EPS)?)
    }

    fn push_eval(&self, ev: &mut oxil_backend::EvalBatch) {
        ev.push(&self.weight);
        ev.push(&self.bias);
    }
}

struct VisionBlock {
    norm1: AffineNorm,
    qkv: AffineLinear,
    proj: AffineLinear,
    norm2: AffineNorm,
    fc1: AffineLinear,
    fc2: AffineLinear,
}

#[derive(Clone, Copy)]
struct VitGeometry {
    grid_t: i32,
    frame_tokens: i32,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    approx_gelu: bool,
}

impl VisionBlock {
    fn load(
        store: &mut WeightStore,
        prefix: &str,
        quant: &QuantizationMap,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            norm1: AffineNorm::load(store, &format!("{prefix}.norm1"))?,
            qkv: AffineLinear::load(store, &format!("{prefix}.attn.qkv"), quant)?,
            proj: AffineLinear::load(store, &format!("{prefix}.attn.proj"), quant)?,
            norm2: AffineNorm::load(store, &format!("{prefix}.norm2"))?,
            fc1: AffineLinear::load(store, &format!("{prefix}.mlp.linear_fc1"), quant)?,
            fc2: AffineLinear::load(store, &format!("{prefix}.mlp.linear_fc2"), quant)?,
        })
    }

    fn push_eval(&self, ev: &mut oxil_backend::EvalBatch) {
        self.norm1.push_eval(ev);
        self.qkv.push_eval(ev);
        self.proj.push_eval(ev);
        self.norm2.push_eval(ev);
        self.fc1.push_eval(ev);
        self.fc2.push_eval(ev);
    }

    fn forward(
        &self,
        backend: &MlxBackend,
        hidden: &Tensor,
        g: VitGeometry,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, ModelError> {
        let total = g.grid_t * g.frame_tokens;
        let dim = g.num_heads * g.head_dim;
        let n1 = self.norm1.forward(backend, hidden)?;
        let qkv4 = backend.reshape(
            &self.qkv.forward(backend, &n1)?,
            &[total, 3, g.num_heads, g.head_dim],
        )?;
        let extract = |slot: i32| -> Result<Tensor, ModelError> {
            let s = backend.squeeze(
                &backend.slice(
                    &qkv4,
                    &[0, slot, 0, 0],
                    &[total, slot + 1, g.num_heads, g.head_dim],
                )?,
                1,
            )?;
            let b = backend.reshape(&s, &[g.grid_t, g.frame_tokens, g.num_heads, g.head_dim])?;
            Ok(backend.transpose(&b, &[0, 2, 1, 3])?)
        };
        let (q_b, k_b, v_b) = (extract(0)?, extract(1)?, extract(2)?);
        let q_rot = backend.apply_cos_sin_rope(&q_b, cos, sin)?;
        let k_rot = backend.apply_cos_sin_rope(&k_b, cos, sin)?;
        let attn = backend.sdpa(&q_rot, &k_rot, &v_b, g.scale, false)?;
        let attn_flat =
            backend.reshape(&backend.transpose(&attn, &[0, 2, 1, 3])?, &[total, dim])?;
        let h1 = backend.add(hidden, &self.proj.forward(backend, &attn_flat)?)?;

        let n2 = self.norm2.forward(backend, &h1)?;
        let m1 = backend.gelu(&self.fc1.forward(backend, &n2)?, g.approx_gelu)?;
        let m2 = self.fc2.forward(backend, &m1)?;
        Ok(backend.add(&h1, &m2)?)
    }
}

/// Complete `Qwen4` Vision Transformer tower (`333` BF16 tensors, `893 MB`).
pub struct Qwen4VisionTower {
    config: VisionConfig,
    pos_grid_side: usize,
    patch_weight: Tensor,
    patch_bias: Tensor,
    pos_embed: Tensor,
    blocks: Vec<VisionBlock>,
    merger_norm: AffineNorm,
    merger_fc1: AffineLinear,
    merger_fc2: AffineLinear,
}

impl Qwen4VisionTower {
    /// Loads `vision_tower.*` / `model.visual.*` weights (BF16 or FITQ `int8row`/`plain8`/`packed`)
    /// when present in `store`; returns `Ok(None)` on text-only models.
    pub fn load_optional(
        backend: &MlxBackend,
        store: &mut WeightStore,
        config: Option<&VisionConfig>,
    ) -> Result<Option<Self>, ModelError> {
        Self::load_optional_with_quant(backend, store, config, &QuantizationMap::default())
    }

    /// Loads `vision_tower.*` / `model.visual.*` weights using `quant` for any quantized safetensors
    /// linear layers and native FITQ `int8row`/`plain8`/`packed` paths on `.fitq` containers.
    pub fn load_optional_with_quant(
        backend: &MlxBackend,
        store: &mut WeightStore,
        config: Option<&VisionConfig>,
        quant: &QuantizationMap,
    ) -> Result<Option<Self>, ModelError> {
        let Some(cfg) = config else {
            return Ok(None);
        };
        let Some(v_prefix) = resolve_vision_prefix(store) else {
            return Ok(None);
        };
        let raw_proj = store.take_tensor(&format!("{v_prefix}.patch_embed.proj.weight"))?;
        let ordered_proj = if raw_proj.shape().as_slice()
            == [
                cfg.hidden_size,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ] {
            backend.transpose(&raw_proj, &[0, 2, 3, 4, 1])?
        } else {
            raw_proj
        };
        let patch_weight = backend.reshape(
            &ordered_proj,
            &[to_i32(cfg.hidden_size)?, to_i32(cfg.patch_elements())?],
        )?;
        let patch_bias = store.take_tensor(&format!("{v_prefix}.patch_embed.proj.bias"))?;
        let pos_embed = match store.take_embedding(&format!("{v_prefix}.pos_embed"), quant)? {
            EmbeddingWeights::Dense(t) => t,
            emb => {
                let rows = emb.row_count();
                let all_rows: Vec<i32> = (0..rows).map(to_i32).collect::<Result<_, _>>()?;
                let idx = backend.tensor_from_i32(&all_rows, &TensorShape::new(vec![rows]))?;
                emb.forward(backend, &idx)?
            }
        };

        let mut blocks = Vec::with_capacity(cfg.depth);
        let mut ev = backend.eval_batch();
        ev.push(&patch_weight);
        ev.push(&patch_bias);
        ev.push(&pos_embed);
        for idx in 0..cfg.depth {
            let blk = VisionBlock::load(store, &format!("{v_prefix}.blocks.{idx}"), quant)?;
            blk.push_eval(&mut ev);
            blocks.push(blk);
            if (idx + 1) % 9 == 0 {
                ev.eval()?;
                ev = backend.eval_batch();
            }
        }
        let merger_norm = AffineNorm::load(store, &format!("{v_prefix}.merger.norm"))?;
        let merger_fc1 =
            AffineLinear::load(store, &format!("{v_prefix}.merger.linear_fc1"), quant)?;
        let merger_fc2 =
            AffineLinear::load(store, &format!("{v_prefix}.merger.linear_fc2"), quant)?;
        merger_norm.push_eval(&mut ev);
        merger_fc1.push_eval(&mut ev);
        merger_fc2.push_eval(&mut ev);
        ev.eval()?;
        backend.clear_cache();

        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let pos_grid_side = (cfg.num_position_embeddings as f64).sqrt().round() as usize;
        if pos_grid_side * pos_grid_side != cfg.num_position_embeddings {
            return Err(ModelError::InvalidShape(format!(
                "non-square num_position_embeddings: {}",
                cfg.num_position_embeddings
            )));
        }

        Ok(Some(Self {
            config: cfg.clone(),
            pos_grid_side,
            patch_weight,
            patch_bias,
            pos_embed,
            blocks,
            merger_norm,
            merger_fc1,
            merger_fc2,
        }))
    }

    /// Returns this vision tower's configuration.
    #[must_use]
    pub const fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Encodes pre-packed patches `[N, patch_elements]` (in `(t, bh, bw, mh, mw)` order) for
    /// `grid_thw = [grid_t, grid_h, grid_w]` into `[N / merge^2, out_hidden_size]` BF16 embeddings.
    #[allow(clippy::cast_precision_loss)]
    pub fn encode_patches(
        &self,
        backend: &MlxBackend,
        patches_f32: &[f32],
        grid_thw: [usize; 3],
    ) -> Result<Tensor, ModelError> {
        let (grid_t, grid_h, grid_w) = (grid_thw[0], grid_thw[1], grid_thw[2]);
        let merge = self.config.spatial_merge_size;
        if grid_t == 0 || grid_h == 0 || grid_w == 0 || grid_h % merge != 0 || grid_w % merge != 0 {
            return Err(ModelError::InvalidShape(format!(
                "invalid vision grid_thw {grid_thw:?} for merge_size={merge}"
            )));
        }
        let (frame_tokens, patch_elems) = (grid_h * grid_w, self.config.patch_elements());
        let total_patches = grid_t * frame_tokens;
        if patches_f32.len() != total_patches * patch_elems {
            return Err(ModelError::InvalidShape(format!(
                "expected {} floats for grid {grid_thw:?}, got {}",
                total_patches * patch_elems,
                patches_f32.len()
            )));
        }
        let x_f32 = backend.tensor_from_f32(
            patches_f32,
            &TensorShape::new(vec![total_patches, patch_elems]),
        )?;
        let x_bf16 = backend.cast_like(&x_f32, &self.patch_weight)?;
        let mut hidden = backend.add(
            &backend.linear_dense(&x_bf16, &self.patch_weight)?,
            &self.patch_bias,
        )?;
        hidden = backend.add(
            &hidden,
            &self.interpolate_pos_embed(backend, grid_t, grid_h, grid_w)?,
        )?;

        let head_dim = self.config.head_dim();
        let (cos, sin) = build_vit_2d_axial_rope(backend, grid_h, grid_w, head_dim, merge)?;
        let geom = VitGeometry {
            grid_t: to_i32(grid_t)?,
            frame_tokens: to_i32(frame_tokens)?,
            num_heads: to_i32(self.config.num_heads)?,
            head_dim: to_i32(head_dim)?,
            scale: (head_dim as f32).powf(-0.5),
            approx_gelu: self.config.uses_tanh_gelu(),
        };
        for (idx, block) in self.blocks.iter().enumerate() {
            hidden = block.forward(backend, &hidden, geom, &cos, &sin)?;
            if (idx + 1) % 9 == 0 {
                backend.eval(&hidden)?;
            }
        }

        // PatchMerger (`use_postshuffle_norm = false`): LayerNorm[1152] -> [N/4, 4608] -> FC1 -> exact GELU -> FC2.
        let normed = self.merger_norm.forward(backend, &hidden)?;
        let merged_n = total_patches / (merge * merge);
        let merged_w = self.config.hidden_size * merge * merge;
        let flat = backend.reshape(&normed, &[to_i32(merged_n)?, to_i32(merged_w)?])?;
        let h_m = backend.gelu(&self.merger_fc1.forward(backend, &flat)?, false)?;
        let out = self.merger_fc2.forward(backend, &h_m)?;
        backend.eval(&out)?;
        Ok(out)
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn interpolate_pos_embed(
        &self,
        backend: &MlxBackend,
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor, ModelError> {
        let side = self.pos_grid_side;
        let max_coord = (side - 1) as f32;
        let merge = self.config.spatial_merge_size;
        let frame_n = grid_h * grid_w;
        let mut idx_vecs: [Vec<i32>; 4] = std::array::from_fn(|_| Vec::with_capacity(frame_n));
        let mut w_vecs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(frame_n));
        for bh in 0..(grid_h / merge) {
            for bw in 0..(grid_w / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let (y, x) = (bh * merge + mh, bw * merge + mw);
                        let hy = if grid_h > 1 {
                            (y as f32) * max_coord / ((grid_h - 1) as f32)
                        } else {
                            0.0
                        };
                        let wx = if grid_w > 1 {
                            (x as f32) * max_coord / ((grid_w - 1) as f32)
                        } else {
                            0.0
                        };
                        let h0 = (hy.floor() as usize).min(side - 1);
                        let h1 = (h0 + 1).min(side - 1);
                        let w0 = (wx.floor() as usize).min(side - 1);
                        let w1 = (w0 + 1).min(side - 1);
                        let (dh, dw) = (hy - (h0 as f32), wx - (w0 as f32));
                        let corners = [
                            (h0 * side + w0, (1.0 - dh) * (1.0 - dw)),
                            (h0 * side + w1, (1.0 - dh) * dw),
                            (h1 * side + w0, dh * (1.0 - dw)),
                            (h1 * side + w1, dh * dw),
                        ];
                        for (c, (row, weight)) in corners.into_iter().enumerate() {
                            idx_vecs[c].push(to_i32(row)?);
                            w_vecs[c].push(weight);
                        }
                    }
                }
            }
        }

        let idx_shape = TensorShape::new(vec![frame_n]);
        let w_shape = TensorShape::new(vec![frame_n, 1]);
        let mut acc: Option<Tensor> = None;
        for c in 0..4 {
            let idx_t = backend.tensor_from_i32(&idx_vecs[c], &idx_shape)?;
            let w_t = backend.cast_like(
                &backend.tensor_from_f32(&w_vecs[c], &w_shape)?,
                &self.pos_embed,
            )?;
            let gathered = backend.take_axis(&self.pos_embed, &idx_t, 0)?;
            let term = backend.mul(&gathered, &w_t)?;
            acc = Some(match acc {
                Some(prev) => backend.add(&prev, &term)?,
                None => term,
            });
        }
        let frame_pos = acc.ok_or_else(|| ModelError::InvalidShape("empty pos_embed".into()))?;
        if grid_t == 1 {
            Ok(frame_pos)
        } else {
            Ok(backend.tile(&frame_pos, &[to_i32(grid_t)?, 1])?)
        }
    }
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
