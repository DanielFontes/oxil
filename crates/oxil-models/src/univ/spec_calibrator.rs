//! Online acceptance calibrator (`UnivVerifyBudget`), Dense-Transformer latency model
//! (`UnivStepCosts`), and 3-tier narrow vocab window (`UnivVocabWindow`) for Universal `L <= 16` trees.

const EDGE_RING_CAP: usize = 512;
const REFIT_INTERVAL: usize = 8;
const NEWTON_RIDGE: f64 = 2.0;

/// Edge provenance: `DFlash(depth_bucket 0..=4, raw_logit)` or `Sam(match_bucket 0..=3)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum UnivEdgeSource {
    DFlash(u8, f32),
    Sam(u8),
}

/// Observed verification outcome for one reached edge (`prob_y in [0.0, 1.0]`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnivEdgeObs {
    pub(crate) source: UnivEdgeSource,
    pub(crate) prob_y: f32,
}

/// Maps `0`-based draft slot (`0..15`) into `5` buckets: `{0, 1, 2..=3, 4..=7, 8..=14}`.
pub(crate) const fn univ_dflash_depth_bucket(slot: usize) -> u8 {
    let lut = [0, 1, 2, 2, 3, 3, 3, 3];
    if slot < 8 { lut[slot] } else { 4 }
}

/// Maps `SAM` suffix match length (`>= 3`) into `4` buckets: `{3..=4, 5..=7, 8..=11, 12+}`.
pub(crate) const fn univ_sam_match_bucket(match_len: usize) -> u8 {
    let lut = [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2];
    if match_len < 12 { lut[match_len] } else { 3 }
}

/// Damped-Newton logistic calibrator (`DFlash2`, 5 depth buckets, 6x6 Cholesky SPD, ridge `2.0`,
/// 512-sample ring, refit every 8 steps) + conjugate Beta `SAM` calibrator (4 match buckets).
#[derive(Debug, Clone)]
pub(crate) struct UnivVerifyBudget {
    w: [[f64; 6]; 2],
    ring: Vec<(u8, f32, f32)>,
    sam: [(f64, f64); 4],
    meta: (bool, usize, usize),
}

impl UnivVerifyBudget {
    pub(crate) fn new(is_stoch: bool) -> Self {
        let pg = [0.85, 0.20, 0.05, -0.10, -0.25, -0.40];
        let ps = [0.35, 1.05, 0.85, 0.65, 0.45, 0.25];
        let sg = [(2.5, 2.5), (4.0, 1.5), (5.5, 1.0), (7.0, 0.8)];
        let ss = [(1.8, 3.2), (3.0, 2.0), (4.5, 1.5), (6.0, 1.2)];
        let (p, sam) = if is_stoch { (ps, ss) } else { (pg, sg) };
        let (w, ring, meta) = ([p, p], Vec::with_capacity(EDGE_RING_CAP), (is_stoch, 0, 0));
        Self { w, ring, sam, meta }
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn predict_dflash(&self, depth_bucket: u8, raw_prob: f32) -> f32 {
        let bk = 1 + usize::from(depth_bucket.min(4));
        let z = self.w[1][0] * f64::from(prob_to_logit(raw_prob)) + self.w[1][bk];
        sigmoid_f64(z).clamp(0.005, 0.995) as f32
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn predict_sam(&self, match_bucket: u8) -> f32 {
        let (a, b) = self.sam[usize::from(match_bucket.min(3))];
        ((a / (a + b).max(1e-9)) as f32).clamp(0.05, 0.97)
    }

    pub(crate) fn observe_step(&mut self, obs: &[UnivEdgeObs]) {
        let mut added = false;
        for &ob in obs.iter().filter(|o| o.prob_y.is_finite()) {
            let y = ob.prob_y.clamp(0.0, 1.0);
            match ob.source {
                UnivEdgeSource::DFlash(db, x) if x.is_finite() => {
                    let s = (db.min(4), x.clamp(-9.0, 9.0), y);
                    let pos = self.meta.1;
                    if self.ring.len() < EDGE_RING_CAP {
                        self.ring.push(s);
                    } else {
                        (self.ring[pos], self.meta.1) = (s, (pos + 1) % EDGE_RING_CAP);
                    }
                    added = true;
                }
                UnivEdgeSource::Sam(mb) => {
                    let ab = &mut self.sam[usize::from(mb.min(3))];
                    let d = if ab.0 + ab.1 > 40.0 { 0.95 } else { 1.0 };
                    *ab = (ab.0 * d + f64::from(y), ab.1 * d + f64::from(1.0 - y));
                }
                UnivEdgeSource::DFlash(..) => {}
            }
        }
        self.meta.2 += usize::from(added);
        if added && self.meta.2 >= REFIT_INTERVAL && self.ring.len() >= 12 {
            self.meta.2 = 0;
            self.refit_newton();
        }
    }

    fn refit_newton(&mut self) {
        let (prior, mut wt, smin) = (self.w[0], self.w[1], if self.meta.0 { 0.0 } else { 0.20 });
        for _ in 0..6 {
            let (mut grad, mut hess) = ([0.0_f64; 6], [[0.0_f64; 6]; 6]);
            for i in 0..6 {
                (grad[i], hess[i][i]) = (NEWTON_RIDGE * (wt[i] - prior[i]), NEWTON_RIDGE);
            }
            for &(db, xl, yl) in &self.ring {
                let (xi, bk) = (f64::from(xl), 1 + usize::from(db));
                let pr = sigmoid_f64(wt[0] * xi + wt[bk]);
                let (err, var) = (pr - f64::from(yl), (pr * (1.0 - pr)).max(1e-6));
                (grad[0], grad[bk]) = (grad[0] + err * xi, grad[bk] + err);
                (hess[0][0], hess[bk][bk]) = (hess[0][0] + var * xi * xi, hess[bk][bk] + var);
                (hess[0][bk], hess[bk][0]) = (hess[0][bk] + var * xi, hess[bk][0] + var * xi);
            }
            let Some(delta) = solve_spd_6x6(&hess, &grad) else {
                break;
            };
            let max_s = delta.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));
            let sc = max_s.max(1.0).recip();
            wt[0] = (wt[0] - delta[0] * sc).clamp(smin, 2.50);
            for i in 1..6 {
                wt[i] = (wt[i] - delta[i] * sc).clamp(-3.0, 3.0);
            }
            if max_s < 1e-4 {
                break;
            }
        }
        if wt.iter().all(|v| v.is_finite()) {
            self.w[1] = wt;
        }
    }
}

/// Dense-Transformer latency model (`narrow_scale(l) = 0.94 + 0.06 * (l / 8.0)`,
/// `wide_prior_ratio = 1.08` on Apple9/10+ `has_metal32_bfloat`, `1.55` on Apple7/8 M1/M2).
#[derive(Debug, Clone)]
pub(crate) struct UnivStepCosts {
    ms: [f64; 3],
    ratios: [f64; 2],
    cnt: [u32; 3],
}

impl UnivStepCosts {
    pub(crate) fn new() -> Self {
        Self::for_context(0)
    }

    pub(crate) fn for_context(kv_len: usize) -> Self {
        Self::with_hardware(oxil_metal::probe_caps().has_metal32_bfloat, kv_len)
    }

    pub(crate) const fn with_hardware(has_metal32_bfloat: bool, kv_len: usize) -> Self {
        let ratios = match (has_metal32_bfloat, kv_len > 2_048) {
            (true, false) => [1.08, 1.04],
            (true, true) => [1.12, 1.06],
            (false, false) => [1.55, 1.45],
            (false, true) => [1.60, 1.48],
        };
        let (ms, cnt) = ([3.5, 32.0, 32.0 * ratios[0]], [0; 3]);
        Self { ms, ratios, cnt }
    }

    fn ema(&mut self, i: usize, val: f64) {
        let a = if self.cnt[i] == 0 { 1.0 } else { 0.20 };
        self.ms[i] = (1.0 - a) * self.ms[i] + a * val;
        self.cnt[i] = self.cnt[i].saturating_add(1);
    }

    pub(crate) fn observe_draft(&mut self, ms: f64) {
        if ms.is_finite() && ms > 0.0 {
            self.ema(0, ms.clamp(0.2, 100.0));
        }
    }

    pub(crate) fn observe_verify(&mut self, tree_len: usize, ms: f64) {
        if ms.is_finite() && ms > 0.0 && tree_len > 0 {
            let i = if tree_len <= 8 { 1 } else { 2 };
            self.ema(i, ms.clamp(1.0, 500.0) / tree_scale(tree_len));
            if self.cnt[3 - i] == 0 {
                let (m, r) = (self.ms, self.ratios[0]);
                self.ms[3 - i] = (if i == 1 { m[1] * r } else { m[2] / r }).max(1.0);
            }
        }
    }

    pub(crate) fn cost_ms(&self, tree_len: usize) -> f64 {
        let wide = self.ms[2].max(self.ms[1] * self.ratios[1]);
        let base = if tree_len <= 8 { self.ms[1] } else { wide };
        (self.ms[0] + base * tree_scale(tree_len)).max(0.5)
    }

    /// Selects `T* = argmax E[accepted(T)] / cost_ms(T)` from best-first node reach probabilities.
    pub(crate) fn select_optimal_tree_size(&self, reaches: &[f32]) -> usize {
        let nmax = reaches.len().min(8);
        let (mut exp, mut bn, mut fr, mut bw) = (1.0_f64, (-1.0, nmax), 0.0, (-1.0, 0));
        for (i, &r) in reaches.iter().enumerate().skip(1) {
            exp += f64::from(if r.is_finite() { r.max(0.0) } else { 0.0 });
            let (t, rate) = (i + 1, exp / self.cost_ms(i + 1));
            if t <= 8 {
                bn = if rate > bn.0 { (rate, t) } else { bn };
                fr = if t == nmax { rate } else { fr };
            } else {
                bw = if rate > bw.0 { (rate, t) } else { bw };
            }
        }
        let keep_n = bn.0 <= fr * 1.05;
        let pick = if keep_n { (fr, nmax) } else { bn };
        let use_w = bw.1 > 8 && bw.0 > pick.0 * 1.02;
        if use_w { bw.1 } else { pick.1 }
    }
}

/// 64-token sliding 3-tier narrow vocabulary window for `V in {202_048, 248_320, 151_936}`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnivVocabWindow {
    tiers: [u32; 4],
    masks: [u64; 2],
}

impl UnivVocabWindow {
    pub(crate) const fn new(vocab_size: usize) -> Self {
        let tiers = match vocab_size {
            202_048 => [81_920, 131_072, 200_000, 202_048],
            248_320 => [95_744, 148_288, 248_000, 248_320],
            151_936 => [65_536, 114_688, 151_616, 151_936],
            _ => [0; 4],
        };
        let masks = [0; 2];
        Self { tiers, masks }
    }

    pub(crate) fn reset(&mut self) {
        self.masks = [0; 2];
    }

    pub(crate) fn observe(&mut self, tokens: &[u32]) {
        for &id in tokens {
            let tail = id >= self.tiers[2] && id < self.tiers[3];
            for j in 0..2 {
                self.masks[j] = (self.masks[j] << 1) | u64::from(!(id < self.tiers[j] || tail));
            }
        }
    }

    /// Returns `(prefix_rows, tail_start, tail_rows)` for Tier 0/1, or `None` for full vocab.
    pub(crate) const fn active_subset(&self, anchor: u32) -> Option<(u32, u32, u32)> {
        let (t, mut j) = (self.tiers, 0);
        let tail = anchor >= t[2] && anchor < t[3];
        while t[0] > 0 && j < 2 {
            if self.masks[j] == 0 && (anchor < t[j] || tail) {
                return Some((t[j], t[2], t[3] - t[2]));
            }
            j += 1;
        }
        None
    }

    pub(crate) const fn active_tier(&self, anchor: u32) -> u8 {
        match self.active_subset(anchor) {
            Some((p, _, _)) if p == self.tiers[0] => 0,
            Some(_) => 1,
            None => 2,
        }
    }
}

pub(crate) fn prob_to_logit(p: f32) -> f32 {
    let c = (if p.is_finite() { p } else { 0.5 }).clamp(1e-4, 1.0 - 1e-4);
    (c / (1.0 - c)).ln()
}

pub(crate) fn sigmoid_f64(z: f64) -> f64 {
    (1.0 + (-z.clamp(-60.0, 60.0)).exp()).recip()
}

#[allow(clippy::cast_precision_loss)]
fn tree_scale(len: usize) -> f64 {
    let cap = if len <= 8 { 8 } else { 16 };
    0.94 + 0.06 * (len.clamp(1, cap) as f64 / cap as f64)
}

fn solve_spd_6x6(mat: &[[f64; 6]; 6], rhs: &[f64; 6]) -> Option<[f64; 6]> {
    let mut low = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..=r {
            let s = mat[r][c] - (0..c).map(|k| low[r][k] * low[c][k]).sum::<f64>();
            if r == c && (s <= 1e-12 || !s.is_finite()) {
                return None;
            }
            low[r][c] = if r == c { s.sqrt() } else { s / low[c][c] };
        }
    }
    let mut sol = *rhs;
    for r in 0..6 {
        sol[r] = (sol[r] - (0..r).map(|k| low[r][k] * sol[k]).sum::<f64>()) / low[r][r];
    }
    for r in (0..6).rev() {
        sol[r] = (sol[r] - ((r + 1)..6).map(|k| low[k][r] * sol[k]).sum::<f64>()) / low[r][r];
    }
    sol.iter().all(|v| v.is_finite()).then_some(sol)
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::UnivEdgeSource::{DFlash, Sam};
    use super::*;
    use crate::SplitMix64;

    #[test]
    fn cholesky_6x6_sam_beta_and_nan_safety() {
        let mk = |source, prob_y| UnivEdgeObs { source, prob_y };
        let (mut bud, mut rng) = (UnivVerifyBudget::new(false), SplitMix64::new(0x5EED_2026));
        let bias = [0.40_f64, 0.10, -0.20, -0.55, -0.95];
        let mut obs = Vec::with_capacity(10);
        for _ in 0..48 {
            obs.clear();
            for (db, &bi) in bias.iter().enumerate() {
                for _ in 0..2 {
                    let x = prob_to_logit(0.08 + 0.84 * rng.next_f32());
                    let y = sigmoid_f64(0.65 * f64::from(x) + bi) as f32;
                    obs.push(mk(DFlash(u8::try_from(db).unwrap_or(0), x), y));
                }
            }
            bud.observe_step(&obs);
        }
        for (db, &bi) in bias.iter().enumerate() {
            let got = bud.predict_dflash(u8::try_from(db).unwrap_or(0), 0.5);
            assert!((got - sigmoid_f64(bi) as f32).abs() < 0.08, "db={db}");
        }
        let hi = bud.predict_sam(3);
        assert!(hi > bud.predict_sam(0));
        bud.observe_step(&[mk(Sam(3), 0.0); 12]);
        assert!(bud.predict_sam(3) < hi - 0.25);
        bud.observe_step(&[mk(Sam(3), 1.0); 60]);
        assert!(bud.predict_sam(3) > 0.85);
        bud.observe_step(&[mk(DFlash(99, f32::NAN), f32::INFINITY)]);
        assert!(bud.predict_dflash(4, f32::NAN).is_finite());
    }

    #[test]
    fn apple78_vs_apple9_optimal_tree_size_and_vocab_tiers() {
        let a9 = UnivStepCosts::with_hardware(true, 0);
        let a78 = UnivStepCosts::with_hardware(false, 0);
        assert!((tree_scale(8) - 1.0).abs() < 1e-12 && (tree_scale(4) - 0.97).abs() < 1e-12);
        let (mut mid, mut big) = ([0.20_f32; 16], [0.40_f32; 16]);
        mid[..8].copy_from_slice(&[1.0, 0.70, 0.55, 0.45, 0.40, 0.35, 0.30, 0.25]);
        big[..6].copy_from_slice(&[1.0, 0.75, 0.65, 0.55, 0.50, 0.45]);
        assert!(a9.select_optimal_tree_size(&mid) == 16 && a78.select_optimal_tree_size(&mid) <= 8);
        assert_eq!(a78.select_optimal_tree_size(&big), 16);
        for (v, t0, t1, ts, tn) in [
            (202_048, 81_920, 131_072, 200_000, 2_048),
            (248_320, 95_744, 148_288, 248_000, 320),
            (151_936, 65_536, 114_688, 151_616, 320),
        ] {
            assert!((t0 | t1 | ts | tn) % 64 == 0 && ts + tn == v as u32);
            let mut w = UnivVocabWindow::new(v);
            assert!(w.active_subset(10) == Some((t0, ts, tn)) && w.active_tier(ts + 5) == 0);
            w.observe(&[t0 + 100]);
            assert_eq!(w.active_subset(10), Some((t1, ts, tn)));
            w.observe(&[t1 + 100]);
            assert_eq!(w.active_tier(10), 2);
            w.observe(&[42; 64]);
            assert_eq!(w.active_tier(10), 0);
        }
        assert_eq!(UnivVocabWindow::new(128_256).active_tier(10), 2);
    }
}
