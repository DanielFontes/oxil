//! Compile-time vs runtime `libmlx` C++ ABI compatibility checks.
//!
//! `libmlx` (`0.x`) is a C++20 shared library whose `mlx::core::fast::metal_kernel` and internal
//! struct layouts can change across versions. Loading an older `libmlx.dylib` (e.g. `0.32.4`)
//! into a binary compiled against newer headers (e.g. `0.32.5`) causes an immediate `SIGSEGV`
//! during Metal shader warmup. Checking `mlx::core::version()` (plain C `const char* ()` ABI)
//! before touching any C++ MLX object turns silent segfaults into a clear upgrade message.

use std::fmt;
use std::sync::Once;

use crate::error::BackendError;
use crate::ffi;

static WARN_ONCE: Once = Once::new();

/// Parsed `major.minor.patch` `libmlx` version (ignoring optional `.devYYYYMMDD+hash` suffix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MlxVersion {
    /// Major version component.
    pub major: u32,
    /// Minor version component.
    pub minor: u32,
    /// Patch version component.
    pub patch: u32,
}

impl MlxVersion {
    /// Parses a `libmlx` version string such as `"0.32.5"` or `"0.32.5.dev20261214+abc1234"`.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let cleaned = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);
        let mut parts = cleaned.split('.');
        let major = parse_digits(parts.next()?)?;
        let minor = parse_digits(parts.next()?)?;
        let patch_raw = parts.next()?;
        let patch_len = patch_raw.bytes().take_while(u8::is_ascii_digit).count();
        let (patch_digits, tail) = patch_raw.split_at(patch_len);
        if !tail.is_empty() && !tail.starts_with('-') && !tail.starts_with('+') {
            return None;
        }
        let patch = parse_digits(patch_digits)?;
        Some(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for MlxVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_digits(part: &str) -> Option<u32> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    part.parse::<u32>().ok()
}

/// Compatibility classification between the loaded `libmlx.dylib` and compile-time `libmlx` headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlxAbiStatus {
    /// Exact `major.minor.patch` match.
    Match {
        /// Runtime version returned by `mlx::core::version()`.
        runtime: String,
        /// Compile-time version from `mlx/version.h`.
        compiled: String,
    },
    /// Same `major.minor` series with a newer patch release (`runtime.patch > compiled.patch`).
    NewerPatch {
        /// Runtime version returned by `mlx::core::version()`.
        runtime: String,
        /// Compile-time version from `mlx/version.h`.
        compiled: String,
    },
    /// Older runtime (`runtime < compiled`) or different `major.minor` series (high ABI crash risk).
    Incompatible {
        /// Runtime version returned by `mlx::core::version()`.
        runtime: String,
        /// Compile-time version from `mlx/version.h`.
        compiled: String,
        /// Actionable command to resolve the mismatch.
        fix_hint: String,
    },
    /// Compile-time or runtime version string could not be parsed cleanly.
    Unknown {
        /// Raw runtime version string.
        runtime: String,
        /// Raw compile-time version string.
        compiled: String,
    },
}

/// Compares a runtime `libmlx` version string against the compile-time version string.
#[must_use]
pub fn check_mlx_abi(runtime: &str, compiled: &str) -> MlxAbiStatus {
    let rt_clean = runtime.trim().to_owned();
    let cp_clean = compiled.trim().to_owned();
    let (Some(rt), Some(cp)) = (MlxVersion::parse(&rt_clean), MlxVersion::parse(&cp_clean)) else {
        return MlxAbiStatus::Unknown {
            runtime: rt_clean,
            compiled: cp_clean,
        };
    };

    if rt == cp {
        return MlxAbiStatus::Match {
            runtime: rt_clean,
            compiled: cp_clean,
        };
    }

    if rt < cp {
        return MlxAbiStatus::Incompatible {
            runtime: rt_clean,
            compiled: cp_clean,
            fix_hint: "run `brew update && brew upgrade mlx`".to_owned(),
        };
    }

    if rt.major != cp.major || rt.minor != cp.minor {
        return MlxAbiStatus::Incompatible {
            runtime: rt_clean,
            compiled: cp_clean,
            fix_hint: "run `oxil upgrade` (or rebuild from source) to match your newer libmlx"
                .to_owned(),
        };
    }

    MlxAbiStatus::NewerPatch {
        runtime: rt_clean,
        compiled: cp_clean,
    }
}

fn is_override_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn allow_mismatch_override() -> bool {
    std::env::var("OXIL_ALLOW_MLX_MISMATCH").is_ok_and(|raw| is_override_truthy(&raw))
}

/// Probes current process `libmlx` runtime vs compile-time headers without initializing Metal GPU.
#[must_use]
pub fn probe_current_mlx_abi() -> MlxAbiStatus {
    let runtime = ffi::raw::mlx_version();
    let compiled = ffi::raw::mlx_compiled_version();
    check_mlx_abi(&runtime, &compiled)
}

/// Enforces `libmlx` ABI compatibility before initializing Metal kernels.
pub fn enforce_mlx_abi() -> Result<MlxAbiStatus, BackendError> {
    let status = probe_current_mlx_abi();
    match &status {
        MlxAbiStatus::Match { .. } | MlxAbiStatus::Unknown { .. } => Ok(status),
        MlxAbiStatus::NewerPatch { runtime, compiled } => {
            WARN_ONCE.call_once(|| {
                eprintln!(
                    "Warning: loaded libmlx {runtime}, while oxil was compiled against libmlx {compiled}. \
                     If Metal shader warmup fails, run `oxil upgrade` (or rebuild from source)."
                );
            });
            Ok(status)
        }
        MlxAbiStatus::Incompatible {
            runtime,
            compiled,
            fix_hint,
        } => {
            if allow_mismatch_override() {
                WARN_ONCE.call_once(|| {
                    eprintln!(
                        "Warning: OXIL_ALLOW_MLX_MISMATCH=1 bypassing libmlx mismatch \
                         (runtime {runtime} vs compiled {compiled}; recommended fix: {fix_hint})."
                    );
                });
                return Ok(status);
            }
            Err(BackendError::IncompatibleMlxVersion {
                runtime: runtime.clone(),
                compiled: compiled.clone(),
                fix_hint: fix_hint.clone(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_release_and_dev_mlx_versions() {
        assert_eq!(
            MlxVersion::parse("0.32.5"),
            Some(MlxVersion {
                major: 0,
                minor: 32,
                patch: 5
            })
        );
        assert_eq!(
            MlxVersion::parse("0.32.5.dev20261214+a1b2c3"),
            Some(MlxVersion {
                major: 0,
                minor: 32,
                patch: 5
            })
        );
        assert_eq!(
            MlxVersion::parse("v0.32.4-rc1"),
            Some(MlxVersion {
                major: 0,
                minor: 32,
                patch: 4
            })
        );
        assert_eq!(MlxVersion::parse(""), None);
        assert_eq!(MlxVersion::parse("0.32"), None);
        assert_eq!(MlxVersion::parse("0.32.5foo"), None);
        assert_eq!(MlxVersion::parse("unknown"), None);
    }

    #[test]
    fn override_env_parser_accepts_only_explicit_truthy_values() {
        for truthy in ["1", "true", "TRUE", "yes", "on", " 1 "] {
            assert!(is_override_truthy(truthy), "expected truthy for {truthy}");
        }
        for falsy in ["", "0", "false", "no", "off", "maybe"] {
            assert!(!is_override_truthy(falsy), "expected falsy for {falsy}");
        }
    }

    #[test]
    fn classifies_exact_older_newer_patch_and_minor_bump() {
        assert_eq!(
            check_mlx_abi("0.32.5", "0.32.5"),
            MlxAbiStatus::Match {
                runtime: "0.32.5".to_owned(),
                compiled: "0.32.5".to_owned(),
            }
        );

        // Exact Craig Prescott scenario: Homebrew libmlx 0.32.4 with binary built on 0.32.5.
        match check_mlx_abi("0.32.4", "0.32.5") {
            MlxAbiStatus::Incompatible {
                runtime,
                compiled,
                fix_hint,
            } => {
                assert_eq!(runtime, "0.32.4");
                assert_eq!(compiled, "0.32.5");
                assert!(fix_hint.contains("brew upgrade mlx"));
            }
            other => unreachable!("expected Incompatible for 0.32.4 < 0.32.5, got {other:?}"),
        }

        // Same major.minor with newer patch -> non-blocking warning.
        assert_eq!(
            check_mlx_abi("0.32.6", "0.32.5"),
            MlxAbiStatus::NewerPatch {
                runtime: "0.32.6".to_owned(),
                compiled: "0.32.5".to_owned(),
            }
        );

        // Newer minor version -> incompatible, instruct oxil upgrade.
        match check_mlx_abi("0.33.0", "0.32.5") {
            MlxAbiStatus::Incompatible { fix_hint, .. } => {
                assert!(fix_hint.contains("oxil upgrade"));
            }
            other => unreachable!("expected Incompatible for 0.33.0 vs 0.32.5, got {other:?}"),
        }

        // Older minor version -> incompatible, instruct brew upgrade mlx.
        match check_mlx_abi("0.31.1", "0.32.5") {
            MlxAbiStatus::Incompatible { fix_hint, .. } => {
                assert!(fix_hint.contains("brew upgrade mlx"));
            }
            other => unreachable!("expected Incompatible for 0.31.1 vs 0.32.5, got {other:?}"),
        }

        // Unparseable version -> Unknown (never false-blocks).
        assert!(matches!(
            check_mlx_abi("0.32.5", ""),
            MlxAbiStatus::Unknown { .. }
        ));
    }

    #[test]
    fn current_host_compiled_and_runtime_mlx_match() {
        let compiled = ffi::raw::mlx_compiled_version();
        let runtime = ffi::raw::mlx_version();
        assert!(
            MlxVersion::parse(&compiled).is_some(),
            "compiled version should parse: {compiled}"
        );
        assert!(
            MlxVersion::parse(&runtime).is_some(),
            "runtime version should parse: {runtime}"
        );
        assert!(matches!(
            check_mlx_abi(&runtime, &compiled),
            MlxAbiStatus::Match { .. } | MlxAbiStatus::NewerPatch { .. }
        ));
    }
}
