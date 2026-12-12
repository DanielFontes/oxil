//! Propagates libmlx runtime search path (`rpath`) from `oxil-backend` to benchmark binaries.

fn main() {
    if let Ok(lib_dir) = std::env::var("DEP_MLX_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    }
}
