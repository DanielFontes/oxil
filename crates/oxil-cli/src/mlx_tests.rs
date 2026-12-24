//! Unit tests for `mlx.rs` libmlx lookup.

use std::fs;

use super::*;

#[test]
fn find_libmlx_dylib_accepts_mlx_dir_prefix_root() {
    let _guard = crate::tests::ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = std::env::temp_dir().join(format!("oxil-mlx-test-root-{}", std::process::id()));
    let lib = root.join("lib");
    let _ = fs::remove_dir_all(&root);
    assert!(fs::create_dir_all(&lib).is_ok());
    assert!(fs::write(lib.join("libmlx.dylib"), b"").is_ok());
    // SAFETY: Serialized by `ENV_LOCK` for the whole test.
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("MLX_DIR", &root);
    }
    let found = find_libmlx_dylib();
    // SAFETY: Serialized by `ENV_LOCK` for the whole test.
    #[allow(unsafe_code)]
    unsafe {
        std::env::remove_var("MLX_DIR");
    }
    let _ = fs::remove_dir_all(&root);
    assert_eq!(found, Some(lib.join("libmlx.dylib")));
}

#[test]
fn find_libmlx_dylib_accepts_flat_mlx_dir_layout() {
    let _guard = crate::tests::ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = std::env::temp_dir().join(format!("oxil-mlx-test-flat-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    assert!(fs::create_dir_all(&root).is_ok());
    assert!(fs::write(root.join("libmlx.dylib"), b"").is_ok());
    // SAFETY: Serialized by `ENV_LOCK` for the whole test.
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("MLX_DIR", &root);
    }
    let found = find_libmlx_dylib();
    // SAFETY: Serialized by `ENV_LOCK` for the whole test.
    #[allow(unsafe_code)]
    unsafe {
        std::env::remove_var("MLX_DIR");
    }
    let _ = fs::remove_dir_all(&root);
    assert_eq!(found, Some(root.join("libmlx.dylib")));
}
