//! Modular `Quest` query-aware page-level KV sparsity index (`arXiv:2406.10774`).
//!
//! Stores per-page `(k_min, k_max)` channel bounds so any query `q` can compute an exact
//! admissible upper bound on `max_{t in page} (q . k_t)`:
//! `score(q, page) = sum_d max(q_d * k_min[page, d], q_d * k_max[page, d])`.
//!
//! Used for coarse-to-fine QSA super-page pre-filtering at `>= 64K` context (16 blocks =
//! 64 tokens per super-page) and directly on non-QSA dense-attention models (Milestone 4).

/// Immutable configuration for [`QuestPageIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuestConfig {
    /// Number of key vectors aggregated into one `Quest` page (e.g., `16` or `64`).
    pub page_size: usize,
    /// Key vector dimensionality (`128` for QSA index keys, `head_dim` for dense attention).
    pub key_dim: usize,
}

/// Page-level `(k_min, k_max)` envelope store with admissible query-aware top-k pruning.
#[derive(Debug, Clone)]
pub struct QuestPageIndex {
    config: QuestConfig,
    /// Flattened `[num_pages * key_dim]` channel-wise page minima.
    page_min: Vec<f32>,
    /// Flattened `[num_pages * key_dim]` channel-wise page maxima.
    page_max: Vec<f32>,
    /// Total key vectors indexed (including any trailing partial page).
    total_keys: usize,
}

impl QuestPageIndex {
    /// Creates an empty `Quest` page index for `config`.
    #[must_use]
    pub const fn new(config: QuestConfig) -> Self {
        Self {
            config,
            page_min: Vec::new(),
            page_max: Vec::new(),
            total_keys: 0,
        }
    }

    /// Number of pages currently tracked (including a partial trailing page if any).
    #[must_use]
    pub fn num_pages(&self) -> usize {
        self.page_min
            .len()
            .checked_div(self.config.key_dim)
            .unwrap_or(0)
    }

    /// Total key vectors indexed across all pages.
    #[must_use]
    pub const fn total_keys(&self) -> usize {
        self.total_keys
    }

    /// Appends a single key vector `key` (`len == key_dim`) and updates its page envelope.
    pub fn push_key(&mut self, key: &[f32]) {
        let d = self.config.key_dim;
        if d == 0 || self.config.page_size == 0 || key.len() != d {
            return;
        }
        let page_idx = self.total_keys / self.config.page_size;
        if page_idx >= self.num_pages() {
            self.page_min.extend_from_slice(key);
            self.page_max.extend_from_slice(key);
        } else {
            let base = page_idx * d;
            let mins = &mut self.page_min[base..base + d];
            let maxs = &mut self.page_max[base..base + d];
            for ((&v, lo), hi) in key.iter().zip(mins).zip(maxs) {
                if v < *lo {
                    *lo = v;
                }
                if v > *hi {
                    *hi = v;
                }
            }
        }
        self.total_keys += 1;
    }

    /// Appends a contiguous slice of `n` flattened `[n, key_dim]` keys.
    pub fn push_keys_batch(&mut self, keys_flat: &[f32]) {
        let d = self.config.key_dim;
        if d == 0 {
            return;
        }
        for chunk in keys_flat.chunks_exact(d) {
            self.push_key(chunk);
        }
    }

    /// Computes the exact admissible `Quest` upper bound `sum_d max(q_d * min_d, q_d * max_d)`
    /// for `page_idx` (`>= max_{t in page} dot(q, k_t)`).
    #[must_use]
    pub fn score_page(&self, query: &[f32], page_idx: usize) -> f32 {
        let d = self.config.key_dim;
        if query.len() != d || page_idx >= self.num_pages() {
            return f32::NEG_INFINITY;
        }
        let base = page_idx * d;
        let mut acc = 0.0_f32;
        let mins = &self.page_min[base..base + d];
        let maxs = &self.page_max[base..base + d];
        for ((&qv, &lo), &hi) in query.iter().zip(mins).zip(maxs) {
            acc += (qv * lo).max(qv * hi);
        }
        acc
    }

    /// Returns up to `top_k_pages` page indices with the highest admissible upper bounds,
    /// sorted in ascending page order for cache-friendly KV traversal.
    #[must_use]
    pub fn select_top_pages(&self, query: &[f32], top_k_pages: usize) -> Vec<usize> {
        let n_pages = self.num_pages();
        if n_pages == 0 || top_k_pages == 0 {
            return Vec::new();
        }
        if n_pages <= top_k_pages {
            return (0..n_pages).collect();
        }
        let mut scored: Vec<(usize, f32)> = (0..n_pages)
            .map(|p| (p, self.score_page(query, p)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        let mut chosen: Vec<usize> = scored
            .into_iter()
            .take(top_k_pages)
            .map(|(idx, _)| idx)
            .collect();
        chosen.sort_unstable();
        chosen
    }

    /// Host memory footprint of the `(k_min, k_max)` index buffers in bytes.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        let elems = (self.page_min.len() + self.page_max.len()) as u64;
        elems * 4
    }
}

#[cfg(test)]
mod tests {
    use super::{QuestConfig, QuestPageIndex};

    #[test]
    fn quest_upper_bound_is_admissible_and_recalls_true_argmax_page() {
        let cfg = QuestConfig {
            page_size: 16,
            key_dim: 8,
        };
        let mut index = QuestPageIndex::new(cfg);
        let mut all_keys = Vec::new();
        for t in 0..128_usize {
            #[allow(clippy::cast_precision_loss)]
            let mut k = [0.0_f32; 8];
            for (j, slot) in k.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let v = (((t * 17 + j * 31) % 23) as f32 - 11.0) * 0.1;
                *slot = v;
            }
            if t == 73 {
                k = [2.0, -1.5, 1.8, -1.2, 2.1, -1.7, 1.9, -1.4];
            }
            index.push_key(&k);
            all_keys.push(k);
        }
        let query = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];

        // Verify strict mathematical admissibility on every single key in every page.
        for (t, key) in all_keys.iter().enumerate() {
            let dot: f32 = key.iter().zip(query.iter()).map(|(a, b)| a * b).sum();
            let bound = index.score_page(&query, t / cfg.page_size);
            assert!(
                bound + 1e-5 >= dot,
                "Quest bound {bound} violated admissibility for dot {dot} at tok {t}"
            );
        }

        // Page 73 / 16 = 4 contains the planted high-dot key and must be selected in top-2.
        let selected = index.select_top_pages(&query, 2);
        assert_eq!(selected.len(), 2);
        assert!(selected.windows(2).all(|w| w[0] < w[1]));
        assert!(selected.contains(&(73 / 16)));
    }
}
