//! Build script locating `libmlx` headers/binaries and compiling the C++20 `cxx` bridge.

use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;

fn has_mlx_layout(root: &Path) -> bool {
    root.join("include/mlx/mlx.h").is_file() && root.join("lib/libmlx.dylib").is_file()
}

fn brew_prefix_mlx() -> Option<PathBuf> {
    let out = Command::new("brew")
        .args(["--prefix", "mlx"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let prefix = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    has_mlx_layout(&prefix).then_some(prefix)
}

fn locate_mlx_root() -> Result<PathBuf, Box<dyn Error>> {
    if let Ok(explicit) = env::var("MLX_DIR") {
        let root = PathBuf::from(&explicit);
        if has_mlx_layout(&root) {
            return Ok(root);
        }
        return Err(format!(
            "MLX_DIR={explicit} does not contain include/mlx/mlx.h and lib/libmlx.dylib"
        )
        .into());
    }

    let static_candidates = [
        PathBuf::from("/opt/homebrew/opt/mlx"),
        PathBuf::from("/usr/local/opt/mlx"),
    ];
    for candidate in static_candidates {
        if has_mlx_layout(&candidate) {
            return Ok(candidate);
        }
    }

    if let Some(prefix) = brew_prefix_mlx() {
        return Ok(prefix);
    }

    Err("Could not locate libmlx. Install via `brew install mlx` or set MLX_DIR.".into())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-env-changed=MLX_DIR");
    println!("cargo:rerun-if-changed=src/ffi.rs");
    println!("cargo:rerun-if-changed=src/ffi_direct.rs");
    println!("cargo:rerun-if-changed=src/ffi_extra.rs");
    println!("cargo:rerun-if-changed=src/ffi_fitq.rs");
    println!("cargo:rerun-if-changed=cpp/bridge.hpp");
    println!("cargo:rerun-if-changed=cpp/metal_direct.hpp");
    println!("cargo:rerun-if-changed=cpp/metal_residency.hpp");
    println!("cargo:rerun-if-changed=cpp/metal_direct_shaders.hpp");
    println!("cargo:rerun-if-changed=cpp/metal_direct.mm");
    println!("cargo:rerun-if-changed=cpp/kernels.hpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq.hpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq_common.hpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qmv.hpp");
    println!("cargo:rerun-if-changed=cpp/kernels_moe_common.hpp");
    println!("cargo:rerun-if-changed=cpp/kernels_pillar_c.hpp");
    println!("cargo:rerun-if-changed=cpp/kernels_tq4_common.hpp");
    println!("cargo:rerun-if-changed=cpp/bridge.cpp");
    println!("cargo:rerun-if-changed=cpp/ops_nn.cpp");
    println!("cargo:rerun-if-changed=cpp/ops_hypic.cpp");
    println!("cargo:rerun-if-changed=cpp/ops_gdn_int8.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qwen4.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_moe.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_hc.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_hc_l8.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_topk.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_attn.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_tq4_pack.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_tq4_attn.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_decode.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_quest.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_pool.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_quest_prefill.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qsa_mma.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_prefill_fused.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_sampling.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_gdn_verify.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_qmv_fast.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_moe_slab.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_dflash.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq_rot_repack.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq_qmv.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq_gemm.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq_moe.cpp");
    println!("cargo:rerun-if-changed=cpp/kernels_fitq_moe_prefill.cpp");

    let mlx_root = locate_mlx_root()?;
    let include_dir = mlx_root.join("include");
    let lib_dir = mlx_root.join("lib");
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("mlx/version.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        lib_dir.join("libmlx.dylib").display()
    );

    cxx_build::bridges(["src/ffi.rs", "src/ffi_extra.rs", "src/ffi_fitq.rs"])
        .file("cpp/bridge.cpp")
        .file("cpp/ops_nn.cpp")
        .file("cpp/ops_hypic.cpp")
        .file("cpp/ops_gdn_int8.cpp")
        .file("cpp/kernels_qwen4.cpp")
        .file("cpp/kernels_moe.cpp")
        .file("cpp/kernels_hc.cpp")
        .file("cpp/kernels_hc_l8.cpp")
        .file("cpp/kernels_dflash.cpp")
        .file("cpp/kernels_qsa_topk.cpp")
        .file("cpp/kernels_qsa_attn.cpp")
        .file("cpp/kernels_tq4_pack.cpp")
        .file("cpp/kernels_tq4_attn.cpp")
        .file("cpp/kernels_qsa_decode.cpp")
        .file("cpp/kernels_qsa_quest.cpp")
        .file("cpp/kernels_qsa_pool.cpp")
        .file("cpp/kernels_qsa_quest_prefill.cpp")
        .file("cpp/kernels_qsa_mma.cpp")
        .file("cpp/kernels_prefill_fused.cpp")
        .file("cpp/kernels_sampling.cpp")
        .file("cpp/kernels_gdn_verify.cpp")
        .file("cpp/kernels_qmv_fast.cpp")
        .file("cpp/kernels_moe_slab.cpp")
        .file("cpp/kernels_fitq_rot_repack.cpp")
        .file("cpp/kernels_fitq_qmv.cpp")
        .file("cpp/kernels_fitq_gemm.cpp")
        .file("cpp/kernels_fitq_moe.cpp")
        .file("cpp/kernels_fitq_moe_prefill.cpp")
        .include("cpp")
        .flag("-isystem")
        .flag(include_dir.to_string_lossy().as_ref())
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("oxil_mlx_bridge");

    cxx_build::bridge("src/ffi_direct.rs")
        .file("cpp/metal_direct.mm")
        .include("cpp")
        .flag("-isystem")
        .flag(include_dir.to_string_lossy().as_ref())
        .flag("-fobjc-arc")
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("oxil_metal_direct");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreFoundation");
    println!("cargo:rustc-link-lib=framework=IOKit");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:lib_dir={}", lib_dir.display());

    Ok(())
}
