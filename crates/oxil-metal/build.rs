//! Build script compiling the pure Apple Metal 3/4 Objective-C++ runtime (`zero MLX headers`).

use std::io;
use std::path::{Path, PathBuf};

/// Recursively collects every file and directory under `dir`, sorted so builds are deterministic.
fn walk(dir: &Path) -> io::Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let mut files = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(next)? {
            let path = entry?.path();
            if path.is_dir() {
                dirs.push(path.clone());
                pending.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files.sort();
    dirs.sort();
    Ok((files, dirs))
}

fn has_extension(path: &Path, wanted: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| wanted.contains(&e))
}

/// `cxx` bridge sources are exactly the `ffi*.rs` files under `src/`.
fn is_bridge(path: &Path) -> bool {
    has_extension(path, &["rs"])
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("ffi"))
}

/// Files that declare submodules (`lib.rs`, `mod.rs`, `foo.rs` beside `foo/`). Watching them
/// picks up a new nested `ffi*.rs` when it is declared. A leaf `foo.rs` that gains its first
/// `foo/` child is not watched yet: touch this script once in that case.
fn declares_modules(path: &Path) -> bool {
    path.ends_with("lib.rs") || path.ends_with("mod.rs") || path.with_extension("").is_dir()
}

fn main() -> io::Result<()> {
    let (native, native_dirs) = walk(Path::new("cpp"))?;
    let (rust, _) = walk(Path::new("src"))?;
    let bridges: Vec<&PathBuf> = rust.iter().filter(|p| is_bridge(p)).collect();

    // Watching every directory under `cpp/` (including `cpp/shaders/`) catches added/removed files.
    // `src` is deliberately not watched as a whole: that would recompile all C++ on every Rust edit.
    for dir in &native_dirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    let module_files = rust.iter().filter(|p| is_bridge(p) || declares_modules(p));
    for file in native.iter().chain(module_files) {
        println!("cargo:rerun-if-changed={}", file.display());
    }

    cxx_build::bridges(bridges)
        .files(native.iter().filter(|p| has_extension(p, &["mm", "cpp"])))
        .include("cpp")
        .flag("-fobjc-arc")
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("oxil_metal_engine");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=IOSurface");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreFoundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-link-lib=framework=IOKit");
    Ok(())
}
