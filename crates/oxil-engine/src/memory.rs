//! Darwin `phys_footprint` tracking and memory-pressure admission control.

use oxil_backend::ByteBudget;

use crate::EngineError;

/// Observed memory pressure state relative to the configured ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    /// Usage is safely below the soft threshold.
    Ok,
    /// Usage crossed the soft watermark (default 85 %): evict idle cache and pause new admissions.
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
}

impl MemoryGuard {
    /// Builds a new guard from the supplied watermarks.
    #[must_use]
    pub const fn new(config: MemoryGuardConfig) -> Self {
        Self { config }
    }

    /// Evaluates pressure using `max(gpu_active, phys_footprint)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn evaluate(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
    ) -> MemoryPressureLevel {
        let ceiling = self.config.ceiling.as_bytes();
        if ceiling == 0 {
            return MemoryPressureLevel::Ok;
        }
        let observed = gpu_active.as_bytes().max(phys_footprint.as_bytes());
        let ratio = observed as f64 / ceiling as f64;
        if ratio >= self.config.hard_threshold {
            MemoryPressureLevel::Hard
        } else if ratio >= self.config.soft_threshold {
            MemoryPressureLevel::Soft
        } else {
            MemoryPressureLevel::Ok
        }
    }

    /// Rejects incoming work with [`EngineError::MemoryPressure`] when saturated.
    pub fn check_admission(
        &self,
        gpu_active: ByteBudget,
        phys_footprint: ByteBudget,
    ) -> Result<(), EngineError> {
        match self.evaluate(gpu_active, phys_footprint) {
            MemoryPressureLevel::Ok => Ok(()),
            MemoryPressureLevel::Soft | MemoryPressureLevel::Hard => {
                Err(EngineError::MemoryPressure {
                    observed: ByteBudget(gpu_active.as_bytes().max(phys_footprint.as_bytes())),
                    ceiling: self.config.ceiling,
                    retry_after_secs: self.config.retry_after_secs,
                })
            }
        }
    }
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

/// Computes a safe default memory guard ceiling for a Mac with `physical_bytes` unified RAM.
///
/// Reserves `min(15% RAM, 16 GiB)` (at least `6 GiB`) for macOS so 48 GB Macs stay protected
/// against Jetsam while 128-512 GB Mac Studios are never artificially throttled at 56 GiB.
#[must_use]
pub fn default_memory_ceiling(physical_bytes: u64) -> ByteBudget {
    const GIB: u64 = 1024 * 1024 * 1024;
    if physical_bytes == 0 {
        return ByteBudget::from_gib(56);
    }
    let reserve_15_pct = physical_bytes.saturating_mul(15) / 100;
    let os_reserve = reserve_15_pct.clamp(6 * GIB, 16 * GIB);
    let ceiling = physical_bytes.saturating_sub(os_reserve).max(8 * GIB);
    ByteBudget(ceiling)
}

/// Computes the default [`crate::hot_pool::HotSessionPool`] RAM budget (`10%` RAM, `[4..32] GiB`).
#[must_use]
pub fn default_hot_pool_bytes(physical_bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    if physical_bytes == 0 {
        return 6 * GIB;
    }
    (physical_bytes / 10).clamp(4 * GIB, 32 * GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_memory_ceiling_and_pool_scale_across_mac_sizes() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(default_memory_ceiling(36 * GIB).as_bytes() / GIB, 30);
        assert_eq!(default_memory_ceiling(48 * GIB).as_bytes() / GIB, 40);
        assert_eq!(default_memory_ceiling(64 * GIB).as_bytes() / GIB, 54);
        assert_eq!(default_memory_ceiling(128 * GIB).as_bytes() / GIB, 112);
        assert_eq!(default_memory_ceiling(192 * GIB).as_bytes() / GIB, 176);
        assert_eq!(default_memory_ceiling(512 * GIB).as_bytes() / GIB, 496);
        assert_eq!(default_hot_pool_bytes(48 * GIB) / GIB, 4);
        assert_eq!(default_hot_pool_bytes(64 * GIB) / GIB, 6);
        assert_eq!(default_hot_pool_bytes(192 * GIB) / GIB, 19);
        assert_eq!(default_hot_pool_bytes(512 * GIB) / GIB, 32);
    }
}
