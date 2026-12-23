//! Runtime `libmlx.dylib` resolution shared by `oxil doctor` and every
//! `oxil-server` launcher.
//!
//! Prebuilt binaries link `@rpath/libmlx.dylib` with rpaths for the standard
//! Homebrew prefixes only, so custom-prefix installs resolve the real library
//! location at launch time and pass it via `DYLD_FALLBACK_LIBRARY_PATH`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Returns the path to `libmlx.dylib`, if one can be found on this host:
/// `MLX_DIR` (as a prefix root or a flat directory), then `brew --prefix mlx`
/// — the package manager's source of truth, which resolves standard- and
/// custom-prefix Homebrew installs alike.
pub fn find_libmlx_dylib() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(dir) = std::env::var("MLX_DIR")
        && !dir.is_empty()
    {
        let d = PathBuf::from(dir);
        candidates.push(d.join("lib").join("libmlx.dylib"));
        candidates.push(d.join("libmlx.dylib"));
    }
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    // `brew --prefix` prints the expected prefix even when the formula is not
    // installed, so validate that the dylib actually exists there.
    let out = Command::new("brew")
        .args(["--prefix", "mlx"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let prefix = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    let dylib = prefix.join("lib").join("libmlx.dylib");
    dylib.is_file().then_some(dylib)
}

/// Prepends the resolved `libmlx.dylib` directory to `cmd`'s
/// `DYLD_FALLBACK_LIBRARY_PATH`, which dyld consults only when the binary's
/// own rpaths fail to resolve libmlx. A no-op when libmlx cannot be located.
pub fn inject_mlx_library_path(cmd: &mut Command) {
    let Some(dir) = find_libmlx_dylib().and_then(|p| p.parent().map(Path::to_path_buf)) else {
        return;
    };
    let mut paths = vec![dir];
    if let Some(existing) = std::env::var_os("DYLD_FALLBACK_LIBRARY_PATH")
        && !existing.is_empty()
    {
        paths.extend(std::env::split_paths(&existing).filter(|p| !p.as_os_str().is_empty()));
    }
    if let Ok(joined) = std::env::join_paths(&paths) {
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", joined);
    }
}

#[cfg(test)]
#[path = "mlx_tests.rs"]
mod tests;
