//! Online acceptance calibrator (`VerifyBudget`) and measured step-latency model (`StepCosts`)
//! driving the adaptive `L <= 16` speculative tree (`DFlash2` + `SAM`).

const EDGE_RING_CAP: usize = 512;
const REFIT_INTERVAL: usize = 8;
const NEWTON_RIDGE: f64 = 2.0;

/// Provenance of a speculative tree edge used for online acceptance calibration.
#[derive(Debug, Clone, Copy)]
pub(super) enum EdgeSource {
    DFlash { depth_bucket: u8, raw_logit: f32 },
    Sam { match_bucket: u8 },
}

/// Observed verification outcome for one reached edge (`prob_y in [0.0, 1.0]`).
#[derive(Debug, Clone, Copy)]
pub(super) struct EdgeObs {
    pub(super) source: EdgeSource,
    pub(super) prob_y: f32,
}

#[derive(Debug, Clone, Copy)]
struct DFlashEdgeSample {
    depth_bucket: u8,
    raw_logit: f32,
    prob_y: f32,
}

/// Online damped-Newton logistic calibrator (`DFlash2`) + conjugate Beta calibrator (`SAM`).
#[derive(Debug, Clone)]
pub(super) struct VerifyBudget {
    is_stochastic: bool,
    prior: [f64; 5],
    weights: [f64; 5],
    ring: Vec<DFlashEdgeSample>,
    ring_pos: usize,
    steps_since_fit: usize,
    sam_alpha: [f64; 4],
    sam_beta: [f64; 4],
}

impl VerifyBudget {
    /// Creates a calibrator initialized with mode-appropriate priors (`greedy` vs `stochastic`).
    #[must_use]
    pub(super) fn new(is_stochastic: bool) -> Self {
        let prior = if is_stochastic {
            [0.35, 1.05, 0.85, 0.65, 0.45]
        } else {
            [0.85, 0.20, 0.05, -0.10, -0.25]
        };
        let (sam_alpha, sam_beta) = if is_stochastic {
            ([1.8, 3.0, 4.5, 6.0], [3.2, 2.0, 1.5, 1.2])
        } else {
            ([2.5, 4.0, 5.5, 7.0], [2.5, 1.5, 1.0, 0.8])
        };
        Self {
            is_stochastic,
            prior,
            weights: prior,
            ring: Vec::with_capacity(EDGE_RING_CAP),
            ring_pos: 0,
            steps_since_fit: 0,
            sam_alpha,
            sam_beta,
        }
    }

    #[must_use]
    pub(super) fn predict_dflash(&self, depth_bucket: u8, raw_prob: f32) -> f32 {
        let logit_q = f64::from(prob_to_logit(raw_prob));
        let b = usize::from(depth_bucket.min(3));
        let z = self.weights[0] * logit_q + self.weights[1 + b];
        #[allow(clippy::cast_possible_truncation)]
        {
            sigmoid_f64(z).clamp(0.005, 0.995) as f32
        }
    }

    #[must_use]
    pub(super) fn predict_sam(&self, match_bucket: u8) -> f32 {
        let b = usize::from(match_bucket.min(3));
        let a = self.sam_alpha[b];
        let denom = a + self.sam_beta[b];
        #[allow(clippy::cast_possible_truncation)]
        let p = if denom > 0.0 { a / denom } else { 0.5 } as f32;
        p.clamp(0.05, 0.97)
    }

    /// Incorporates observed edge outcomes from one verify step and periodically refits via Newton.
    pub(super) fn observe_step(&mut self, obs: &[EdgeObs]) {
        if obs.is_empty() {
            return;
        }
        let mut added_df = false;
        for &o in obs {
            if !o.prob_y.is_finite() {
                continue;
            }
            let y = o.prob_y.clamp(0.0, 1.0);
            match o.source {
                EdgeSource::DFlash {
                    depth_bucket,
                    raw_logit,
                } => {
                    if !raw_logit.is_finite() {
                        continue;
                    }
                    let sample = DFlashEdgeSample {
                        depth_bucket: depth_bucket.min(3),
                        raw_logit: raw_logit.clamp(-9.0, 9.0),
                        prob_y: y,
                    };
                    if self.ring.len() < EDGE_RING_CAP {
                        self.ring.push(sample);
                    } else {
                        self.ring[self.ring_pos] = sample;
                        self.ring_pos = (self.ring_pos + 1) % EDGE_RING_CAP;
                    }
                    added_df = true;
                }
                EdgeSource::Sam { match_bucket } => {
                    let b = usize::from(match_bucket.min(3));
                    if self.sam_alpha[b] + self.sam_beta[b] > 40.0 {
                        self.sam_alpha[b] *= 0.95;
                        self.sam_beta[b] *= 0.95;
                    }
                    self.sam_alpha[b] += f64::from(y);
                    self.sam_beta[b] += f64::from(1.0 - y);
                }
            }
        }
        if added_df {
            self.steps_since_fit += 1;
            if self.steps_since_fit >= REFIT_INTERVAL && self.ring.len() >= 12 {
                self.steps_since_fit = 0;
                self.refit_newton();
            }
        }
    }

    fn refit_newton(&mut self) {
        let mut w = self.weights;
        for _ in 0..4 {
            let mut grad = [0.0_f64; 5];
            let mut hess = [[0.0_f64; 5]; 5];
            for i in 0..5 {
                grad[i] = NEWTON_RIDGE * (w[i] - self.prior[i]);
                hess[i][i] = NEWTON_RIDGE;
            }
            for s in &self.ring {
                let x = f64::from(s.raw_logit);
                let b = 1 + usize::from(s.depth_bucket);
                let p = sigmoid_f64(w[0] * x + w[b]);
                let err = p - f64::from(s.prob_y);
                let var = (p * (1.0 - p)).max(1e-6);
                grad[0] += err * x;
                grad[b] += err;
                hess[0][0] += var * x * x;
                hess[0][b] += var * x;
                hess[b][0] += var * x;
                hess[b][b] += var;
            }
            let Some(delta) = solve_spd_5x5(&hess, &grad) else {
                break;
            };
            let max_step = delta.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));
            let scale = if max_step > 1.0 { 1.0 / max_step } else { 1.0 };
            for i in 0..5 {
                w[i] -= delta[i] * scale;
            }
            let slope_min = if self.is_stochastic { 0.0 } else { 0.20 };
            w[0] = w[0].clamp(slope_min, 2.50);
            for wi in w.iter_mut().skip(1) {
                *wi = wi.clamp(-3.0, 3.0);
            }
            if max_step < 1e-4 {
                break;
            }
        }
        if w.iter().all(|v| v.is_finite()) {
            self.weights = w;
        }
    }
}

/// Online hardware step-latency estimator separating `BM = 8` (`L <= 8`) and `L >= 9`
/// (`2x BM = 8` weight reads on Apple7/8 vs 2-acc `BM = 16` on Apple9/10+).
#[derive(Debug, Clone)]
pub(super) struct StepCosts {
    draft_ms: f64,
    narrow_verify_ms: f64,
    wide_verify_ms: f64,
    wide_prior_ratio: f64,
    wide_floor_ratio: f64,
    draft_samples: u32,
    narrow_samples: u32,
    wide_samples: u32,
}

impl StepCosts {
    #[must_use]
    pub(super) fn new() -> Self {
        Self::for_context(0)
    }

    #[must_use]
    pub(super) fn for_context(kv_len: usize) -> Self {
        let has_bf16_l16 = oxil_backend::oxil_metal::probe_caps().has_metal32_bfloat;
        let long_ctx = kv_len > 2_048;
        let (wide_prior_ratio, wide_floor_ratio) = match (has_bf16_l16, long_ctx) {
            (true, true) => (1.18, 1.10),
            (false, true) => (1.35, 1.24),
            (true, false) => (1.16, 1.08),
            (false, false) => (1.30, 1.24),
        };
        Self {
            draft_ms: 4.5,
            narrow_verify_ms: 32.0,
            wide_verify_ms: 32.0 * wide_prior_ratio,
            wide_prior_ratio,
            wide_floor_ratio,
            draft_samples: 0,
            narrow_samples: 0,
            wide_samples: 0,
        }
    }

    pub(super) fn observe_draft(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let c = ms.clamp(0.2, 100.0);
        if self.draft_samples == 0 {
            self.draft_ms = c;
        } else {
            self.draft_ms = 0.80 * self.draft_ms + 0.20 * c;
        }
        self.draft_samples = self.draft_samples.saturating_add(1);
    }

    pub(super) fn observe_verify(&mut self, tree_len: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 || tree_len == 0 {
            return;
        }
        let c = ms.clamp(1.0, 500.0);
        if tree_len <= 8 {
            let norm = c / narrow_scale(tree_len);
            if self.narrow_samples == 0 {
                self.narrow_verify_ms = norm;
            } else {
                self.narrow_verify_ms = 0.80 * self.narrow_verify_ms + 0.20 * norm;
            }
            self.narrow_samples = self.narrow_samples.saturating_add(1);
            if self.wide_samples == 0 {
                self.wide_verify_ms = self.narrow_verify_ms * self.wide_prior_ratio;
            }
        } else {
            let norm = c / wide_scale(tree_len);
            if self.wide_samples == 0 {
                self.wide_verify_ms = norm;
            } else {
                self.wide_verify_ms = 0.80 * self.wide_verify_ms + 0.20 * norm;
            }
            self.wide_samples = self.wide_samples.saturating_add(1);
            if self.narrow_samples == 0 {
                self.narrow_verify_ms = (self.wide_verify_ms / self.wide_prior_ratio).max(1.0);
            }
        }
    }

    /// Predicted total step latency (`draft_ms + verify_ms(T)`) in milliseconds.
    #[must_use]
    pub(super) fn cost_ms(&self, tree_len: usize) -> f64 {
        let verify = if tree_len <= 8 {
            self.narrow_verify_ms * narrow_scale(tree_len)
        } else {
            // `wide_scale(9) == 1.0`, so `wide_floor_ratio` guarantees `cost(9)` never undercuts
            // `cost(8)` across growing KV contexts or 2x `BM=8` MMA tiling on Apple7/8.
            let eff_wide = self
                .wide_verify_ms
                .max(self.narrow_verify_ms * self.wide_floor_ratio);
            eff_wide * wide_scale(tree_len)
        };
        (self.draft_ms + verify).max(0.5)
    }
}

#[inline]
pub(super) fn prob_to_logit(p: f32) -> f32 {
    if !p.is_finite() {
        return 0.0;
    }
    let c = p.clamp(1e-4, 1.0 - 1e-4);
    (c / (1.0 - c)).ln()
}

#[inline]
pub(super) fn sigmoid_f64(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn unique_experts(l: usize) -> f64 {
    let miss = (248.0_f64 / 256.0_f64).powi(i32::try_from(l).unwrap_or(16));
    256.0_f64 * (1.0_f64 - miss)
}

fn narrow_scale(l: usize) -> f64 {
    let u8 = unique_experts(8);
    // Dense MMA (`BM=8`: HC, GDN, QSA, router, lm_head, shared expert) is ~80% of verify latency;
    // only routed MoE (~20%) scales with unique experts across `L = 1..=8`.
    0.80_f64 + 0.20_f64 * (unique_experts(l.clamp(1, 8)) / u8)
}

fn wide_scale(l: usize) -> f64 {
    let u9 = unique_experts(9);
    let u16 = unique_experts(16);
    let frac = ((unique_experts(l.clamp(9, 16)) - u9) / (u16 - u9)).clamp(0.0, 1.0);
    1.0_f64 + 0.18_f64 * frac
}

/// Solves 5x5 symmetric positive-definite system `mat * sol = rhs` via exact Cholesky decomposition.
fn solve_spd_5x5(mat: &[[f64; 5]; 5], rhs: &[f64; 5]) -> Option<[f64; 5]> {
    let mut chol = [[0.0_f64; 5]; 5];
    for row in 0..5 {
        for col in 0..=row {
            let mut sum = mat[row][col];
            for (&a, &b) in chol[row][..col].iter().zip(&chol[col]) {
                sum -= a * b;
            }
            if row == col {
                if sum <= 1e-12 || !sum.is_finite() {
                    return None;
                }
                chol[row][col] = sum.sqrt();
            } else {
                chol[row][col] = sum / chol[col][col];
            }
        }
    }
    let mut fwd = [0.0_f64; 5];
    for row in 0..5 {
        let mut sum = rhs[row];
        for k in 0..row {
            sum -= chol[row][k] * fwd[k];
        }
        fwd[row] = sum / chol[row][row];
    }
    let mut sol = [0.0_f64; 5];
    for row in (0..5).rev() {
        let mut sum = fwd[row];
        for k in (row + 1)..5 {
            sum -= chol[k][row] * sol[k];
        }
        sol[row] = sum / chol[row][row];
    }
    sol.iter().all(|v| v.is_finite()).then_some(sol)
}
