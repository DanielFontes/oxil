//! Lazy, eager, and disabled loading policy for `Qwen4VisionTower` (`893 MB` BF16 ViT).

use std::fmt;

use crate::qwen4::ple_config::PLE_AUTO_MMAP_THRESHOLD_BYTES;

/// Conservative unified-memory footprint estimate for `Qwen4VisionTower` (`893 MB` BF16 + staging)
/// used to guard against OOM before lazy on-demand loading.
pub const VISION_TOWER_EST_BYTES: u64 = 940 * 1024 * 1024;

/// Default consecutive text-only turns before idle-evicting a lazily loaded `VisionTower` on `<= 52 GiB` Macs.
pub const COMPACT_VISION_IDLE_TURNS: usize = 4;

/// Policy controlling when `Qwen4VisionTower` weights (`~893 MB` BF16) reside in GPU memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionMode {
    /// Load on first image/video request on all Macs; idle-evict after 4 text turns on `<= 52 GiB`
    /// and evict on memory pressure on all Macs.
    #[default]
    Auto,
    /// Load `VisionTower` at server boot and keep resident permanently (lowest first-image latency).
    Eager,
    /// Load `VisionTower` on demand on first image/video miss and evict when idle or under pressure.
    Lazy,
    /// Disable `VisionTower` completely (`0 B` GPU RAM; rejects image/video inputs).
    Off,
}

/// Concrete resolved vision residency mode exposed in logs and `/health`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedVisionMode {
    /// Weights loaded eagerly at boot and pinned in GPU memory.
    Eager,
    /// Weights loaded on demand on first uncached image/video and evictable under idle/pressure.
    Lazy,
    /// Vision explicitly disabled.
    Off,
}

impl VisionMode {
    /// Resolves `Auto` into a concrete residency mode (`Lazy` on all Macs for zero text-only overhead).
    #[must_use]
    pub const fn resolve(self) -> ResolvedVisionMode {
        match self {
            Self::Auto | Self::Lazy => ResolvedVisionMode::Lazy,
            Self::Eager => ResolvedVisionMode::Eager,
            Self::Off => ResolvedVisionMode::Off,
        }
    }

    /// Number of consecutive text-only turns after which a resident lazy `VisionTower` is evicted.
    ///
    /// Returns `Some(4)` on `<= 52 GiB` Macs (reclaims `893 MB` quickly after an image turn) and
    /// `None` (pressure-only eviction) on `> 52 GiB` Macs or when `Eager`/`Off`.
    #[must_use]
    pub const fn idle_evict_text_turns(self, total_ram_bytes: u64) -> Option<usize> {
        match self {
            Self::Auto | Self::Lazy => {
                if total_ram_bytes > 0 && total_ram_bytes <= PLE_AUTO_MMAP_THRESHOLD_BYTES {
                    Some(COMPACT_VISION_IDLE_TURNS)
                } else {
                    None
                }
            }
            Self::Eager | Self::Off => None,
        }
    }

    /// Parses `"auto"`, `"eager"`, `"lazy"`, or `"off"` (case-insensitive).
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "eager" => Some(Self::Eager),
            "lazy" => Some(Self::Lazy),
            "off" | "none" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }

    /// Canonical lowercase label for CLI and config.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Eager => "eager",
            Self::Lazy => "lazy",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for VisionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_label())
    }
}

impl ResolvedVisionMode {
    /// Canonical lowercase label for logs and `/health`.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Eager => "eager",
            Self::Lazy => "lazy",
            Self::Off => "off",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_mode_resolves_and_sets_idle_eviction_by_ram_tier() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(VisionMode::Auto.resolve(), ResolvedVisionMode::Lazy);
        assert_eq!(VisionMode::Lazy.resolve(), ResolvedVisionMode::Lazy);
        assert_eq!(VisionMode::Eager.resolve(), ResolvedVisionMode::Eager);
        assert_eq!(VisionMode::Off.resolve(), ResolvedVisionMode::Off);

        assert_eq!(
            VisionMode::Auto.idle_evict_text_turns(24 * GIB),
            Some(COMPACT_VISION_IDLE_TURNS)
        );
        assert_eq!(
            VisionMode::Auto.idle_evict_text_turns(36 * GIB),
            Some(COMPACT_VISION_IDLE_TURNS)
        );
        assert_eq!(
            VisionMode::Auto.idle_evict_text_turns(48 * GIB),
            Some(COMPACT_VISION_IDLE_TURNS)
        );
        assert_eq!(VisionMode::Auto.idle_evict_text_turns(64 * GIB), None);
        assert_eq!(VisionMode::Eager.idle_evict_text_turns(24 * GIB), None);
        assert_eq!(VisionMode::Off.idle_evict_text_turns(24 * GIB), None);

        assert_eq!(VisionMode::from_label("AUTO"), Some(VisionMode::Auto));
        assert_eq!(VisionMode::from_label(" lazy "), Some(VisionMode::Lazy));
        assert_eq!(VisionMode::from_label("eager"), Some(VisionMode::Eager));
        assert_eq!(VisionMode::from_label("off"), Some(VisionMode::Off));
        assert_eq!(VisionMode::from_label("bogus"), None);
    }
}
