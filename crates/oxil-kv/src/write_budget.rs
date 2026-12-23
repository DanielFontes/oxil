//! SSD wear protection shared by `NvmeTier` (Qwen4) and `M5NvmeStore` (Mistral 5): write policy,
//! minimum-size admission thresholds, and a rolling 24-hour write-byte budget.

use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

const WINDOW: Duration = Duration::from_secs(24 * 3600);
/// Reservations closer together than this share one window entry (bounds the deque at ~1.4K).
const COALESCE: Duration = Duration::from_secs(60);
const WARN_EVERY: Duration = Duration::from_secs(600);

/// When KV cache payloads are allowed to reach the SSD (`OXIL_SSD_POLICY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SsdWritePolicy {
    /// Never write.
    Off,
    /// Write only when an eligible entry is evicted from RAM.
    #[default]
    Eviction,
    /// Write through as soon as an eligible entry is recorded.
    Always,
}

impl SsdWritePolicy {
    /// Parses `off` / `eviction` / `always` (case-insensitive).
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "eviction" => Some(Self::Eviction),
            "always" => Some(Self::Always),
            _ => None,
        }
    }
}

/// Admission thresholds applied to serving requests before anything is written.
#[derive(Debug, Clone, Copy)]
pub struct SsdWriteConfig {
    /// Active write policy.
    pub policy: SsdWritePolicy,
    /// Prompts shorter than this stay RAM-only (`OXIL_SSD_MIN_TOKENS`, default `16384`).
    pub min_prompt_tokens: usize,
    /// Individual Qwen4 chunks shorter than this are never written (~33 MB GDN state each).
    pub min_chunk_tokens: usize,
}

impl Default for SsdWriteConfig {
    fn default() -> Self {
        Self {
            policy: SsdWritePolicy::Eviction,
            min_prompt_tokens: 16_384,
            min_chunk_tokens: 2_048,
        }
    }
}

impl SsdWriteConfig {
    /// Reads `OXIL_SSD_POLICY` and `OXIL_SSD_MIN_TOKENS`, falling back to the defaults.
    #[must_use]
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Some(p) = std::env::var("OXIL_SSD_POLICY")
            .ok()
            .and_then(|v| SsdWritePolicy::from_label(&v))
        {
            cfg.policy = p;
        }
        if let Some(n) = env_u64("OXIL_SSD_MIN_TOKENS") {
            cfg.min_prompt_tokens = usize::try_from(n).unwrap_or(usize::MAX);
        }
        cfg
    }

    /// Whether a request of `prompt_tokens` may write anything at all.
    #[must_use]
    pub fn admits_prompt(&self, prompt_tokens: usize) -> bool {
        self.policy != SsdWritePolicy::Off && prompt_tokens >= self.min_prompt_tokens
    }
}

fn env_u64(key: &str) -> Option<u64> {
    std::env::var(key).ok()?.trim().parse().ok()
}

type Clock = Box<dyn Fn() -> Duration + Send + Sync>;

#[derive(Default)]
struct Window {
    entries: VecDeque<(Duration, u64)>,
    used: u64,
    warned_at: Option<Duration>,
    seeded: HashSet<PathBuf>,
}

impl Window {
    fn prune(&mut self, now: Duration) {
        while let Some(&(at, bytes)) = self.entries.front() {
            if now.saturating_sub(at) < WINDOW {
                break;
            }
            self.used = self.used.saturating_sub(bytes);
            self.entries.pop_front();
        }
    }
}

/// Rolling 24-hour write budget (`0` = unlimited). Exhaustion degrades callers to RAM-only.
pub struct WriteBudgetGuard {
    cap: u64,
    clock: Clock,
    window: Mutex<Window>,
}

impl WriteBudgetGuard {
    /// Creates a guard capped at `cap_bytes` per rolling 24 hours.
    #[must_use]
    pub fn new(cap_bytes: u64) -> Self {
        let origin = Instant::now();
        // Offset by one window so back-dated seed entries stay representable.
        Self::with_clock(cap_bytes, move || WINDOW + origin.elapsed())
    }

    /// Creates a guard reading monotonic time from `clock`.
    pub fn with_clock(
        cap_bytes: u64,
        clock: impl Fn() -> Duration + Send + Sync + 'static,
    ) -> Self {
        Self {
            cap: cap_bytes,
            clock: Box::new(clock),
            window: Mutex::new(Window::default()),
        }
    }

    /// Process-wide guard sized by `OXIL_SSD_WRITE_BUDGET_GB_DAY` (GiB, default `8`).
    #[must_use]
    pub fn global() -> Arc<Self> {
        static GLOBAL: OnceLock<Arc<WriteBudgetGuard>> = OnceLock::new();
        Arc::clone(GLOBAL.get_or_init(|| {
            let gib = env_u64("OXIL_SSD_WRITE_BUDGET_GB_DAY").unwrap_or(8);
            Arc::new(Self::new(gib.saturating_mul(1 << 30)))
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Window> {
        self.window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Atomically reserves `bytes`, returning `false` (and warning at most every 10 minutes)
    /// when the write would exceed the rolling cap.
    pub fn try_reserve(&self, bytes: u64) -> bool {
        let now = (self.clock)();
        let mut w = self.lock();
        w.prune(now);
        if self.cap > 0 && w.used.saturating_add(bytes) > self.cap {
            if w.warned_at
                .is_none_or(|t| now.saturating_sub(t) >= WARN_EVERY)
            {
                w.warned_at = Some(now);
                // `oxil-kv` has no `tracing` dependency.
                let _ = writeln!(
                    std::io::stderr(),
                    "WARN oxil-kv: 24h SSD write budget exhausted ({} of {} bytes); KV cache is \
                     RAM-only until it frees up (OXIL_SSD_WRITE_BUDGET_GB_DAY)",
                    w.used,
                    self.cap
                );
            }
            return false;
        }
        w.used = w.used.saturating_add(bytes);
        match w.entries.back_mut() {
            Some((at, b)) if now.saturating_sub(*at) < COALESCE => *b = b.saturating_add(bytes),
            _ => w.entries.push_back((now, bytes)),
        }
        true
    }

    /// Bytes reserved inside the current window.
    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        let now = (self.clock)();
        let mut w = self.lock();
        w.prune(now);
        w.used
    }

    /// Charges files already written under `root` within the last 24 hours (once per root), so
    /// restarting the process does not reset the budget. Reads metadata only.
    pub(crate) fn seed_from_dir(&self, root: &Path, files: &[(PathBuf, std::fs::Metadata)]) {
        let now = (self.clock)();
        let mut recent: Vec<(Duration, u64)> = files
            .iter()
            .filter_map(|(_, meta)| {
                let age = meta.modified().ok()?.elapsed().unwrap_or_default();
                (age < WINDOW).then(|| (now.saturating_sub(age), meta.len()))
            })
            .collect();
        let mut w = self.lock();
        if !w.seeded.insert(root.to_path_buf()) {
            return;
        }
        recent.extend(w.entries.drain(..));
        recent.sort_unstable_by_key(|&(at, _)| at);
        w.used = recent.iter().map(|&(_, b)| b).sum();
        w.entries = recent.into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn rolling_cap_rejects_then_resets_after_window() {
        let secs = Arc::new(AtomicU64::new(1));
        let tick = Arc::clone(&secs);
        let guard = WriteBudgetGuard::with_clock(100, move || {
            Duration::from_secs(tick.load(Ordering::Relaxed))
        });
        assert!(guard.try_reserve(60));
        assert!(!guard.try_reserve(41));
        assert_eq!(guard.used_bytes(), 60, "rejected bytes are not charged");
        secs.store(12 * 3600, Ordering::Relaxed);
        assert!(guard.try_reserve(40));
        assert!(!guard.try_reserve(1));
        secs.store(24 * 3600 + 2, Ordering::Relaxed);
        assert_eq!(guard.used_bytes(), 40, "first reservation aged out");
        assert!(guard.try_reserve(60));
        assert!(WriteBudgetGuard::new(0).try_reserve(u64::MAX));
    }

    #[test]
    fn policy_labels_and_prompt_threshold() {
        let cfg = SsdWriteConfig::default();
        assert_eq!(cfg.policy, SsdWritePolicy::Eviction);
        assert!(!cfg.admits_prompt(16_383));
        assert!(cfg.admits_prompt(16_384));
        let off =
            SsdWritePolicy::from_label(" Off ").map(|policy| SsdWriteConfig { policy, ..cfg });
        assert!(off.is_some_and(|c| !c.admits_prompt(1 << 20)));
    }
}
