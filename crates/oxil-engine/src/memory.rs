//! Darwin `phys_footprint` tracking and memory-pressure admission control.

use oxil_backend::ByteBudget;
use oxil_models::KvQuantMode;

use crate::EngineError;

/// Observed memory pressure state relative to the configured ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    /// Usage is safely below the soft threshold.
    Ok,
    /// Usage crossed the soft watermark (default 85 %): actively reclaim caches without rejecting admissions.
    Soft,
    /// Usage crossed the hard watermark (default 95 %): reject new work immediately.
    Hard,
}

/// Configuration for the process memory guard.
#[derive(Debug, Clone, Copy)]
pub struct MemoryGuardConfig {
    /// Maximum allowed resident footprint for this server process.
    pub ceiling: ByteBudget,
    /// Fraction of `ceiling` triggering soft eviction and admission pause.
    pub soft_threshold: f64,
    /// Fraction of `ceiling` triggering immediate hard rejection.
    pub hard_threshold: f64,
    /// `Retry-After` hint returned in HTTP 503 responses under pressure.
    pub retry_after_secs: u64,
}

impl MemoryGuardConfig {
    /// Creates a guard with standard 85 % soft / 95 % hard watermarks.
    #[must_use]
    pub const fn with_ceiling(ceiling: ByteBudget) -> Self {
        Self {
            ceiling,
            soft_threshold: 0.85,
            hard_threshold: 0.95,
            retry_after_secs: 2,
        }
    }
}

/// Evaluates macOS Jetsam footprint against soft and hard memory watermarks.
#[derive(Debug, Clone, Copy)]
pub struct MemoryGuard {
    config: MemoryGuardConfig,
    headroom_soft_bytes: u64,
    headroom_hard_bytes: u64,
}

impl MemoryGuard {
    /// Builds a new guard from the supplied watermarks, scaling the live-headroom thresholds to
    /// this host's physical RAM.
    #[must_use]
    pub fn new(config: MemoryGuardConfig) -> Self {
        // Unit tests default to the unscaled thresholds, independent of the host.
        let physical_bytes = if cfg!(test) {
            0
        } else {
            physical_memory_bytes()
        };
        Self::with_physical_ram(config, physical_bytes)
    }

    /// [`Self::new`] for an explicit physical RAM size (`0` = unknown, unscaled thresholds).
    ///
    /// Macs below 32 GiB use `Soft = min(6 GiB, RAM / 4)` and `Hard = min(3 GiB, RAM / 10)` so
    /// healthy model loads on 8-24 GB machines are not rejected.
    #[must_use]
    pub fn with_physical_ram(config: MemoryGuardConfig, physical_bytes: u64) -> Self {
        let (headroom_soft_bytes, headroom_hard_bytes) = if physical_bytes == 0 {
            (HEADROOM_SOFT_BYTES, HEADROOM_HARD_BYTES)
        } else {
            (
                HEADROOM_SOFT_BYTES.min(physical_bytes / 4),
                HEADROOM_HARD_BYTES.min(physical_bytes / 10),
            )
        };
        Self {
            config,
            headroom_soft_bytes,
            headroom_hard_bytes,
        }
    }

    /// Classifies system-wide free RAM headroom (`0` = unavailable -> `Ok`; a saturated host
    /// reports `1` -> `Hard`).
    #[must_use]
    pub(crate) const fn headroom_pressure(&self, free_bytes: u64) -> MemoryPressureLevel {
        if free_bytes == 0 || free_bytes >= self.headroom_soft_bytes {
            MemoryPressureLevel::Ok
        } else if free_bytes >= self.headroom_hard_bytes {
            MemoryPressureLevel::Soft
        } else {
            MemoryPressureLevel::Hard
        }
    }

    /// Returns the configured process memory ceiling.
    #[must_use]
    pub const fn ceiling(&self) -> ByteBudget {
        self.config.ceiling
    }

    /// Returns the soft watermark threshold in bytes (`u64::MAX` when ceiling is disabled).
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn soft_ceiling_bytes(&self) -> u64 {
        let c = self.config.ceiling.as_bytes();
        if c == 0 {
            return u64::MAX;
        }
        ((c as f64) * self.config.soft_threshold).round().max(0.0) as u64
    }

    /// Returns the configured `Retry-After` hint in seconds for HTTP 503 responses.
    #[must_use]
    pub const fn retry_after_secs(&self) -> u64 {
        self.config.retry_after_secs
    }

    /// Evaluates pressure using `max(gpu_active, phys_footprint)`, macOS kernel VM pressure
    /// (`kern.memorystatus_vm_pressure_level`: `2` = warn -> `Soft`, `4` = critical -> `Hard`), and
    /// live system-wide free RAM headroom (so peer VMs and apps count before macOS swaps).
    #[must_use]
    pub fn evaluate(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
    ) -> MemoryPressureLevel {
        self.evaluate_with_headroom(
            gpu_active,
            phys_footprint,
            macos_vm_pressure_level(),
            live_headroom_bytes(),
        )
    }

    /// [`Self::evaluate_with_kernel_pressure`] escalated by live-headroom pressure, regardless of
    /// how small OXIL's own footprint ratio is.
    #[must_use]
    pub fn evaluate_with_headroom(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
        kernel_pressure: u32,
        free_headroom_bytes: u64,
    ) -> MemoryPressureLevel {
        let own = self.evaluate_with_kernel_pressure(gpu_active, phys_footprint, kernel_pressure);
        if self.config.ceiling.as_bytes() == 0 {
            return own;
        }
        match (self.headroom_pressure(free_headroom_bytes), own) {
            (MemoryPressureLevel::Hard, _) | (_, MemoryPressureLevel::Hard) => {
                MemoryPressureLevel::Hard
            }
            (MemoryPressureLevel::Soft, _) => MemoryPressureLevel::Soft,
            (MemoryPressureLevel::Ok, own) => own,
        }
    }

    /// Pure threshold + kernel-pressure evaluator (`kernel_pressure`: `1`=normal, `2`=warn, `4`=critical).
    ///
    /// Kernel pressure escalation is gated on OXIL's own footprint ratio (`>= 0.70` for warn,
    /// `>= 0.75` for critical) so external apps on 64–512 GB Macs never trigger false 503s or
    /// cache-thrashing sweeps while OXIL itself uses a small fraction of RAM.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn evaluate_with_kernel_pressure(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
        kernel_pressure: u32,
    ) -> MemoryPressureLevel {
        let ceiling = self.config.ceiling.as_bytes();
        if ceiling == 0 {
            return MemoryPressureLevel::Ok;
        }
        let observed = gpu_active.as_bytes().max(phys_footprint.as_bytes());
        let ratio = observed as f64 / ceiling as f64;
        let base = if ratio >= self.config.hard_threshold {
            MemoryPressureLevel::Hard
        } else if ratio >= self.config.soft_threshold {
            MemoryPressureLevel::Soft
        } else {
            MemoryPressureLevel::Ok
        };
        if kernel_pressure >= 4 && ratio >= 0.75 {
            MemoryPressureLevel::Hard
        } else if kernel_pressure >= 2 && ratio >= 0.70 && base == MemoryPressureLevel::Ok {
            MemoryPressureLevel::Soft
        } else {
            base
        }
    }

    /// Evaluates pressure strictly against OXIL's configured byte watermarks (ignoring system-wide
    /// macOS kernel pressure hysteresis), used by destructive reclamation tiers so macOS Yellow
    /// (`level == 2`) only triggers non-destructive cache flushes when OXIL itself is under watermark.
    #[must_use]
    pub fn evaluate_footprint_only(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
    ) -> MemoryPressureLevel {
        self.evaluate_with_kernel_pressure(gpu_active, phys_footprint, 1)
    }

    /// Rejects incoming work with [`EngineError::MemoryPressure`] only on `Hard` saturation.
    ///
    /// `Soft` pressure (`85%..95%`) is intentionally admitted so the worker can actively reclaim
    /// caches before prefill instead of trapping the server in a permanent 503 deadlock.
    pub fn check_admission(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
    ) -> Result<(), EngineError> {
        match self.evaluate(gpu_active, phys_footprint) {
            MemoryPressureLevel::Ok | MemoryPressureLevel::Soft => Ok(()),
            MemoryPressureLevel::Hard => Err(EngineError::MemoryPressure {
                observed: ByteBudget(gpu_active.as_bytes().max(phys_footprint.as_bytes())),
                ceiling: self.config.ceiling,
                retry_after_secs: self.config.retry_after_secs,
            }),
        }
    }
}

/// Live free RAM below this is `Soft` pressure (scaled down below 32 GiB of physical RAM).
const HEADROOM_SOFT_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Live free RAM below this is `Hard` pressure (scaled down below 32 GiB of physical RAM).
const HEADROOM_HARD_BYTES: u64 = 3 * 1024 * 1024 * 1024;

/// Free headroom left after allocating `need_bytes`, keeping `0` reserved for "unavailable".
#[must_use]
pub(crate) fn projected_headroom_bytes(free_bytes: u64, need_bytes: u64) -> u64 {
    if free_bytes == 0 {
        0
    } else {
        free_bytes.saturating_sub(need_bytes).max(1)
    }
}

/// Live `host_statistics64` headroom (free RAM after wired, compressed, and anonymous pages).
#[cfg(not(test))]
pub(crate) fn live_headroom_bytes() -> u64 {
    oxil_backend::oxil_metal::free_ram_headroom_bytes()
}

#[cfg(test)]
thread_local! {
    /// Simulated headroom for this test thread, so results never depend on the host's load.
    pub(crate) static TEST_HEADROOM_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn live_headroom_bytes() -> u64 {
    TEST_HEADROOM_BYTES.get()
}

/// Reads the current process `phys_footprint` ledger from the Darwin kernel.
#[cfg(target_os = "macos")]
#[must_use]
#[allow(unsafe_code)]
pub fn current_phys_footprint() -> ByteBudget {
    use std::mem::MaybeUninit;

    let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: `proc_pid_rusage` initializes `info` for `RUSAGE_INFO_V4` when returning 0.
    let rc = unsafe {
        let pid = libc::getpid();
        libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast::<libc::rusage_info_t>(),
        )
    };
    if rc == 0 {
        // SAFETY: kernel returned 0, guaranteeing `rusage_info_v4` is fully initialized.
        let populated = unsafe { info.assume_init() };
        ByteBudget(populated.ri_phys_footprint)
    } else {
        ByteBudget(0)
    }
}

/// Fallback footprint reader on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn current_phys_footprint() -> ByteBudget {
    ByteBudget(0)
}

/// Reads cumulative process disk read bytes (`ri_diskio_bytesread`) from Darwin `proc_pid_rusage`.
/// Detects silent `mmap` weight page-cache thrashing even when macOS `vm.swapusage` stays `0 MB`.
#[cfg(target_os = "macos")]
#[must_use]
#[allow(unsafe_code)]
pub fn current_disk_read_bytes() -> u64 {
    use std::mem::MaybeUninit;

    let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: `proc_pid_rusage` initializes `info` for `RUSAGE_INFO_V4` when returning 0.
    let rc = unsafe {
        let pid = libc::getpid();
        libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast::<libc::rusage_info_t>(),
        )
    };
    if rc == 0 {
        // SAFETY: kernel returned 0, guaranteeing `rusage_info_v4` is fully initialized.
        unsafe { info.assume_init() }.ri_diskio_bytesread
    } else {
        0
    }
}

/// Fallback disk-read reader on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn current_disk_read_bytes() -> u64 {
    0
}

/// Reads total unified physical memory (`hw.memsize`) on macOS (`0` if unavailable).
#[cfg(target_os = "macos")]
#[must_use]
#[allow(unsafe_code)]
pub fn physical_memory_bytes() -> u64 {
    let mut mem: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `sysctlbyname` writes an 8-byte `u64` into `mem` when returning 0.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut mem).cast::<libc::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { mem } else { 0 }
}

/// Fallback physical memory query on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn physical_memory_bytes() -> u64 {
    0
}

/// Reads Darwin's live system-wide VM memory pressure level via `sysctlbyname`:
/// `1` = normal, `2` = warning, `4` = critical (`1` fallback if unavailable).
#[cfg(target_os = "macos")]
#[must_use]
#[allow(unsafe_code)]
pub fn macos_vm_pressure_level() -> u32 {
    let mut level: libc::c_int = 1;
    let mut size = std::mem::size_of::<libc::c_int>();
    // SAFETY: `sysctlbyname` writes a 4-byte `c_int` (`1`/`2`/`4`) into `level` when returning 0.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut level).cast::<libc::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<libc::c_int>() && level > 0 {
        u32::try_from(level).unwrap_or(1)
    } else {
        1
    }
}

/// Fallback VM memory pressure reader on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn macos_vm_pressure_level() -> u32 {
    1
}

/// Computes a safe default memory guard ceiling for a Mac with `physical_bytes` unified RAM.
///
/// On `<= 28 GiB` Macs (e.g. 24 GB M4/M5 where Metal's `recommendedMaxWorkingSetSize` is ~17 GiB),
/// reserves `7 GiB` (`ceiling = 17 GiB`, `soft = 14.45 GiB`, `hard = 16.15 GiB`) so OXIL stays
/// below Metal's working-set boundary. On `32-512 GiB` Macs, reserves `min(15% RAM, 16 GiB)`
/// (at least `6 GiB`).
#[must_use]
pub fn default_memory_ceiling(physical_bytes: u64) -> ByteBudget {
    const GIB: u64 = 1024 * 1024 * 1024;
    if physical_bytes == 0 {
        return ByteBudget::from_gib(56);
    }
    if physical_bytes <= 10 * GIB {
        return ByteBudget((physical_bytes * 70 / 100).max(4 * GIB));
    }
    if physical_bytes <= 20 * GIB {
        return ByteBudget(physical_bytes.saturating_sub(5 * GIB).max(8 * GIB));
    }
    if physical_bytes <= 28 * GIB {
        return ByteBudget(physical_bytes.saturating_sub(7 * GIB).max(12 * GIB));
    }
    let reserve_15_pct = physical_bytes.saturating_mul(15) / 100;
    let os_reserve = reserve_15_pct.clamp(6 * GIB, 16 * GIB);
    let ceiling = physical_bytes.saturating_sub(os_reserve).max(8 * GIB);
    ByteBudget(ceiling)
}

/// Computes the default [`crate::hot_pool::HotSessionPool`] RAM budget scaled by unified RAM tier.
///
/// Tightens the budget on 24–36 GiB Macs so hot session state + rewind checkpoints never crowd
/// out model weights or trigger macOS Jetsam, while preserving 4–32 GiB on 48–512 GiB Macs.
#[must_use]
pub fn default_hot_pool_bytes(physical_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    if physical_bytes == 0 {
        return 6 * GIB;
    }
    if physical_bytes <= 28 * GIB {
        1_536 * MIB
    } else if physical_bytes <= 34 * GIB {
        2 * GIB
    } else if physical_bytes <= 40 * GIB {
        3 * GIB
    } else if physical_bytes <= 56 * GIB {
        4 * GIB
    } else {
        (physical_bytes / 10).clamp(6 * GIB, 32 * GIB)
    }
}

/// Computes the default maximum concurrent hot session slots scaled by unified RAM tier.
#[must_use]
pub fn default_hot_pool_slots(physical_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if physical_bytes == 0 {
        return 4;
    }
    if physical_bytes <= 28 * GIB {
        1
    } else if physical_bytes <= 40 * GIB {
        2
    } else if physical_bytes <= 56 * GIB {
        3
    } else {
        4
    }
}

/// Computes the default maximum rewind checkpoints retained per hot session slot.
///
/// On `<= 40 GiB` Macs, `3` keeps the trailing live alias (`0` extra bytes) plus two unshared
/// checkpoints (`~144 MiB`), preserving both edit-last-message and regenerate-reply rewinds.
#[must_use]
pub fn default_hot_checkpoints(physical_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if physical_bytes > 0 && physical_bytes <= 40 * GIB {
        3
    } else {
        4
    }
}

/// Computes the default maximum continuous-batching stream concurrency scaled by unified RAM tier.
#[must_use]
pub fn default_max_batch_size(physical_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if physical_bytes == 0 {
        return 16;
    }
    if physical_bytes <= 28 * GIB {
        4
    } else if physical_bytes <= 40 * GIB {
        8
    } else if physical_bytes <= 56 * GIB {
        12
    } else if physical_bytes <= 80 * GIB {
        16
    } else if physical_bytes <= 160 * GIB {
        24
    } else {
        32
    }
}

/// Conservative GPU/RAM footprint estimate for admitting one additional continuous-batch stream
/// (`~72 MiB` fixed 30-layer GDN/PLE recurrent state + per-token 10-layer QSA KV + indexer).
#[must_use]
pub fn est_stream_cache_bytes(
    prompt_tokens: usize,
    max_tokens: usize,
    kv_mode: KvQuantMode,
) -> u64 {
    const FIXED_RECURRENT_BYTES: u64 = 72 * 1024 * 1024;
    let bytes_per_tok: u64 = match kv_mode {
        KvQuantMode::TurboQuant4 => 7_168,
        KvQuantMode::Bf16 => 22_528,
    };
    let reserved = (prompt_tokens.saturating_add(max_tokens.min(1_024))) as u64;
    FIXED_RECURRENT_BYTES.saturating_add(reserved.saturating_mul(bytes_per_tok))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_memory_ceiling_and_pool_scale_across_mac_sizes() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(default_memory_ceiling(24 * GIB).as_bytes() / GIB, 17);
        assert_eq!(default_memory_ceiling(32 * GIB).as_bytes() / GIB, 26);
        assert_eq!(default_memory_ceiling(36 * GIB).as_bytes() / GIB, 30);
        assert_eq!(default_memory_ceiling(48 * GIB).as_bytes() / GIB, 40);
        assert_eq!(default_memory_ceiling(64 * GIB).as_bytes() / GIB, 54);
        assert_eq!(default_memory_ceiling(128 * GIB).as_bytes() / GIB, 112);
        assert_eq!(default_memory_ceiling(192 * GIB).as_bytes() / GIB, 176);
        assert_eq!(default_memory_ceiling(512 * GIB).as_bytes() / GIB, 496);

        assert_eq!(default_hot_pool_bytes(24 * GIB) / MIB, 1_536);
        assert_eq!(default_hot_pool_bytes(32 * GIB) / GIB, 2);
        assert_eq!(default_hot_pool_bytes(36 * GIB) / GIB, 3);
        assert_eq!(default_hot_pool_bytes(48 * GIB) / GIB, 4);
        assert_eq!(default_hot_pool_bytes(64 * GIB) / GIB, 6);
        assert_eq!(default_hot_pool_bytes(192 * GIB) / GIB, 19);
        assert_eq!(default_hot_pool_bytes(512 * GIB) / GIB, 32);

        assert_eq!(default_hot_pool_slots(24 * GIB), 1);
        assert_eq!(default_hot_pool_slots(32 * GIB), 2);
        assert_eq!(default_hot_pool_slots(36 * GIB), 2);
        assert_eq!(default_hot_pool_slots(48 * GIB), 3);
        assert_eq!(default_hot_pool_slots(64 * GIB), 4);
        assert_eq!(default_hot_pool_slots(0), 4);

        assert_eq!(default_hot_checkpoints(24 * GIB), 3);
        assert_eq!(default_hot_checkpoints(36 * GIB), 3);
        assert_eq!(default_hot_checkpoints(48 * GIB), 4);
        assert_eq!(default_hot_checkpoints(64 * GIB), 4);
        assert_eq!(default_hot_checkpoints(0), 4);
    }

    #[test]
    fn low_live_headroom_escalates_even_when_footprint_is_small() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let guard = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget(54 * GIB)));
        let used = ByteBudget(20 * GIB); // ratio 0.37
        for (free, want) in [
            (8 * GIB, MemoryPressureLevel::Ok),
            (6 * GIB - 1, MemoryPressureLevel::Soft),
            (3 * GIB - 1, MemoryPressureLevel::Hard),
            (0, MemoryPressureLevel::Ok),
        ] {
            TEST_HEADROOM_BYTES.set(free);
            assert_eq!(guard.evaluate(used, used), want, "free={free}");
        }
        TEST_HEADROOM_BYTES.set(0);
        // Disabled ceiling stays disabled.
        let off = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget(0)));
        assert_eq!(
            off.evaluate_with_headroom(used, used, 1, GIB),
            MemoryPressureLevel::Ok
        );
    }

    #[test]
    fn saturated_ram_is_hard_pressure_on_every_mac_size() {
        const GIB: u64 = 1024 * 1024 * 1024;
        for phys in [0, 8, 16, 24, 32, 64, 512] {
            let config = MemoryGuardConfig::with_ceiling(ByteBudget(6 * GIB));
            let guard = MemoryGuard::with_physical_ram(config, phys * GIB);
            let used = ByteBudget(GIB);
            assert_eq!(
                guard.evaluate_with_headroom(used, used, 1, 1),
                MemoryPressureLevel::Hard,
                "phys={phys}"
            );
        }
        assert_eq!(projected_headroom_bytes(0, GIB), 0);
        assert_eq!(projected_headroom_bytes(GIB, 2 * GIB), 1);
        assert_eq!(projected_headroom_bytes(3 * GIB, GIB), 2 * GIB);
    }

    #[test]
    fn headroom_thresholds_scale_on_small_macs_only() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        use MemoryPressureLevel::{Hard, Ok, Soft};
        // (physical GiB, lowest `Ok` headroom MiB, lowest `Soft` headroom MiB)
        for (phys, soft_mib, hard_mib) in [
            (8, 2_048, 820),
            (16, 4_096, 1_639),
            (24, 6_144, 2_458),
            (32, 6_144, 3_072),
            (64, 6_144, 3_072),
        ] {
            let ceiling = default_memory_ceiling(phys * GIB);
            let config = MemoryGuardConfig::with_ceiling(ceiling);
            let guard = MemoryGuard::with_physical_ram(config, phys * GIB);
            let used = ByteBudget(ceiling.as_bytes() / 2 - GIB); // ratio < 0.50
            for (free, want) in [
                (soft_mib * MIB, Ok),
                ((soft_mib - 1) * MIB, Soft),
                (hard_mib * MIB, Soft),
                ((hard_mib - 1) * MIB, Hard),
            ] {
                assert_eq!(
                    guard.evaluate_with_headroom(used, used, 1, free),
                    want,
                    "phys={phys} free={free}"
                );
            }
        }
    }

    #[test]
    fn peer_vm_on_64_gb_mac_still_trips_headroom_watermarks() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let config = MemoryGuardConfig::with_ceiling(default_memory_ceiling(64 * GIB));
        let guard = MemoryGuard::with_physical_ram(config, 64 * GIB);
        // 64 GiB - 16 GiB VM - 24 GiB OXIL - other apps leaves only a few GiB free.
        let used = ByteBudget(24 * GIB);
        assert_eq!(
            guard.evaluate_with_headroom(used, used, 1, 5 * GIB),
            MemoryPressureLevel::Soft
        );
        assert_eq!(
            guard.evaluate_with_headroom(used, used, 1, 2 * GIB),
            MemoryPressureLevel::Hard
        );
    }

    #[test]
    fn kernel_vm_pressure_escalates_soft_and_hard_watermarks() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let guard = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget(18 * GIB)));
        // 17.08 GiB < 95% of 18 GiB (17.10 GiB): Soft under normal kernel, Hard under critical (4).
        let obs = ByteBudget(17 * GIB + 82 * 1024 * 1024);
        assert_eq!(
            guard.evaluate_with_kernel_pressure(ByteBudget(13 * GIB), obs, 1),
            MemoryPressureLevel::Soft
        );
        assert_eq!(
            guard.evaluate_with_kernel_pressure(ByteBudget(13 * GIB), obs, 4),
            MemoryPressureLevel::Hard
        );
        // Warning (2) escalates Ok -> Soft when OXIL itself is >= 70% of ceiling, without
        // false-triggering when OXIL uses a tiny fraction on a large Mac.
        assert_eq!(
            guard.evaluate_with_kernel_pressure(ByteBudget(13 * GIB), ByteBudget(13 * GIB), 2),
            MemoryPressureLevel::Soft
        );
        assert_eq!(
            guard.evaluate_with_kernel_pressure(ByteBudget(10 * GIB), ByteBudget(10 * GIB), 2),
            MemoryPressureLevel::Ok
        );
        assert_eq!(
            guard.evaluate_with_kernel_pressure(ByteBudget(10 * GIB), ByteBudget(10 * GIB), 4),
            MemoryPressureLevel::Ok
        );
        assert_eq!(
            guard.evaluate_with_kernel_pressure(ByteBudget(18 * GIB), ByteBudget(18 * GIB), 2),
            MemoryPressureLevel::Hard
        );
        // Disabled ceiling (0) always stays Ok.
        let disabled = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget(0)));
        assert_eq!(
            disabled.evaluate_with_kernel_pressure(obs, obs, 4),
            MemoryPressureLevel::Ok
        );
    }
}
