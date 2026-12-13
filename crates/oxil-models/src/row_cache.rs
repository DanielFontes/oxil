//! Bounded flat-slab O(1) LRU cache for compact quantized safetensors rows.
//!
//! Stores raw quantized row bytes (`[weight | scales | biases]`) in a single contiguous
//! slab to avoid per-row heap overhead while bounding resident RAM strictly.

use std::collections::HashMap;

const NONE: u32 = u32::MAX;

/// Unique key identifying one row inside a multi-shard quantized table set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowCacheKey {
    /// Zero-based table or shard index within the owning layer.
    pub table_id: u16,
    /// Zero-based row index within that table.
    pub row_idx: u32,
}

impl RowCacheKey {
    /// Creates a cache key from `(table_id, row_idx)`.
    #[must_use]
    pub const fn new(table_id: u16, row_idx: u32) -> Self {
        Self { table_id, row_idx }
    }
}

/// Snapshot of hit/miss/eviction counters and memory usage for [`QuantizedRowCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCacheStats {
    /// Total cache hits served from RAM.
    pub hits: u64,
    /// Total cache misses requiring an mmap read.
    pub misses: u64,
    /// Total LRU evictions triggered at capacity.
    pub evictions: u64,
    /// Current number of cached rows.
    pub entries: usize,
    /// Maximum number of rows fitting in the slab.
    pub capacity: usize,
    /// Current payload bytes allocated in the slab.
    pub slab_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    key: RowCacheKey,
    len: u16,
    prev: u32,
    next: u32,
}

/// Bounded O(1) LRU cache backed by a single flat byte slab.
pub struct QuantizedRowCache {
    slot_stride: usize,
    capacity: usize,
    slab: Vec<u8>,
    slots: Vec<SlotMeta>,
    index: HashMap<RowCacheKey, u32>,
    head: u32,
    tail: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl QuantizedRowCache {
    /// Creates a cache holding at most `max_bytes / slot_stride` rows in one contiguous slab.
    ///
    /// If `slot_stride == 0` or `max_bytes < slot_stride`, the cache operates in zero-capacity
    /// passthrough mode (every lookup misses cleanly).
    #[must_use]
    pub fn new(max_bytes: usize, slot_stride: usize) -> Self {
        let max_slots = usize::try_from(NONE - 1).unwrap_or(usize::MAX);
        let capacity = max_bytes
            .checked_div(slot_stride)
            .unwrap_or(0)
            .min(max_slots);
        Self {
            slot_stride,
            capacity,
            slab: Vec::new(),
            slots: Vec::new(),
            index: HashMap::new(),
            head: NONE,
            tail: NONE,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Maximum number of rows this cache can hold simultaneously.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of rows currently resident in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` when no rows are currently cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Returns current hit/miss/eviction and footprint statistics.
    #[must_use]
    pub fn stats(&self) -> RowCacheStats {
        RowCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.slots.len(),
            capacity: self.capacity,
            slab_bytes: self.slab.len(),
        }
    }

    /// Clears all cached rows while retaining the configured capacity.
    pub fn clear(&mut self) {
        self.slab.clear();
        self.slots.clear();
        self.index.clear();
        self.head = NONE;
        self.tail = NONE;
    }

    /// Looks up `key`, promoting it to most-recently-used on hit.
    pub fn get(&mut self, key: RowCacheKey) -> Option<&[u8]> {
        let Some(&slot_idx) = self.index.get(&key) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        self.hits = self.hits.saturating_add(1);
        self.promote_to_head(slot_idx);
        let idx = slot_idx as usize;
        let len = usize::from(self.slots[idx].len);
        let start = idx * self.slot_stride;
        Some(&self.slab[start..start + len])
    }

    /// Inserts or updates a row assembled from `(w, s, b)` slices.
    ///
    /// Returns `false` if the cache is disabled (`capacity == 0`) or the combined row
    /// exceeds `slot_stride` or `u16::MAX`.
    pub fn insert_parts(&mut self, key: RowCacheKey, w: &[u8], s: &[u8], b: &[u8]) -> bool {
        let total = w.len().saturating_add(s.len()).saturating_add(b.len());
        let Ok(len_u16) = u16::try_from(total) else {
            return false;
        };
        if self.capacity == 0 || total > self.slot_stride {
            return false;
        }

        if let Some(&slot_idx) = self.index.get(&key) {
            self.write_slot_parts(slot_idx as usize, w, s, b, len_u16);
            self.promote_to_head(slot_idx);
            return true;
        }

        let slot_idx = if self.slots.len() < self.capacity {
            let Ok(idx_u32) = u32::try_from(self.slots.len()) else {
                return false;
            };
            self.slab
                .resize((self.slots.len() + 1) * self.slot_stride, 0);
            self.slots.push(SlotMeta {
                key,
                len: len_u16,
                prev: NONE,
                next: NONE,
            });
            self.attach_new_head(idx_u32);
            idx_u32
        } else {
            let victim = self.tail;
            if victim == NONE {
                return false;
            }
            let old_key = self.slots[victim as usize].key;
            self.index.remove(&old_key);
            self.slots[victim as usize].key = key;
            self.evictions = self.evictions.saturating_add(1);
            self.promote_to_head(victim);
            victim
        };

        self.write_slot_parts(slot_idx as usize, w, s, b, len_u16);
        self.index.insert(key, slot_idx);
        true
    }

    fn write_slot_parts(&mut self, idx: usize, w: &[u8], s: &[u8], b: &[u8], len_u16: u16) {
        self.slots[idx].len = len_u16;
        let base = idx * self.slot_stride;
        let w_end = base + w.len();
        let s_end = w_end + s.len();
        let b_end = s_end + b.len();
        self.slab[base..w_end].copy_from_slice(w);
        self.slab[w_end..s_end].copy_from_slice(s);
        self.slab[s_end..b_end].copy_from_slice(b);
    }

    fn attach_new_head(&mut self, slot_idx: u32) {
        let old_head = self.head;
        let idx = slot_idx as usize;
        self.slots[idx].prev = NONE;
        self.slots[idx].next = old_head;
        if old_head == NONE {
            self.tail = slot_idx;
        } else {
            self.slots[old_head as usize].prev = slot_idx;
        }
        self.head = slot_idx;
    }

    fn promote_to_head(&mut self, slot_idx: u32) {
        if self.head == slot_idx {
            return;
        }
        let idx = slot_idx as usize;
        let prev = self.slots[idx].prev;
        let next = self.slots[idx].next;

        if prev != NONE {
            self.slots[prev as usize].next = next;
        }
        if next == NONE {
            self.tail = prev;
        } else {
            self.slots[next as usize].prev = prev;
        }

        let old_head = self.head;
        self.slots[idx].prev = NONE;
        self.slots[idx].next = old_head;
        if old_head != NONE {
            self.slots[old_head as usize].prev = slot_idx;
        }
        self.head = slot_idx;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_least_recently_used_and_tracks_stats() {
        let mut cache = QuantizedRowCache::new(3 * 8, 8);
        assert_eq!(cache.capacity(), 3);
        let k0 = RowCacheKey::new(0, 10);
        let k1 = RowCacheKey::new(0, 20);
        let k2 = RowCacheKey::new(1, 30);
        let k3 = RowCacheKey::new(2, 40);

        assert!(cache.insert_parts(k0, &[1, 2, 3, 4], &[5, 6], &[7, 8]));
        assert!(cache.insert_parts(k1, &[10, 11, 12, 13], &[14, 15], &[16, 17]));
        assert!(cache.insert_parts(k2, &[20, 21, 22, 23], &[24, 25], &[26, 27]));
        // Promote k0 so k1 becomes least-recently-used.
        assert_eq!(cache.get(k0), Some(&[1, 2, 3, 4, 5, 6, 7, 8][..]));

        assert!(cache.insert_parts(k3, &[30, 31, 32, 33], &[34, 35], &[36, 37]));
        assert_eq!(cache.get(k1), None);
        assert_eq!(cache.get(k0), Some(&[1, 2, 3, 4, 5, 6, 7, 8][..]));
        assert_eq!(cache.get(k2), Some(&[20, 21, 22, 23, 24, 25, 26, 27][..]));
        assert_eq!(cache.get(k3), Some(&[30, 31, 32, 33, 34, 35, 36, 37][..]));

        let stats = cache.stats();
        assert_eq!(stats.hits, 4);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.slab_bytes, 24);
    }

    #[test]
    fn single_slot_and_zero_capacity_edge_cases() {
        let mut disabled = QuantizedRowCache::new(0, 72);
        let k = RowCacheKey::new(0, 0);
        assert!(!disabled.insert_parts(k, &[1, 2], &[], &[]));
        assert_eq!(disabled.get(k), None);

        let mut single = QuantizedRowCache::new(8, 8);
        assert_eq!(single.capacity(), 1);
        let k0 = RowCacheKey::new(0, 0);
        let k1 = RowCacheKey::new(0, 1);
        assert!(single.insert_parts(k0, &[1, 2], &[3], &[4]));
        assert_eq!(single.get(k0), Some(&[1, 2, 3, 4][..]));
        assert!(single.insert_parts(k1, &[9, 8], &[7], &[6]));
        assert_eq!(single.get(k0), None);
        assert_eq!(single.get(k1), Some(&[9, 8, 7, 6][..]));
        // Oversized row is rejected cleanly without mutating existing entry.
        assert!(!single.insert_parts(k0, &[0u8; 9], &[], &[]));
        assert_eq!(single.get(k1), Some(&[9, 8, 7, 6][..]));
    }
}
