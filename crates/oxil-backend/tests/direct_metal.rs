//! GPU integration tests for OXIL's multi-generation Direct Metal 3 / Metal 4 runtime
//! (`Apple7/8` Metal 3.1, `Apple9` native BF16 + INT-pipe, `Apple10/11` Metal 4 MPP / NAX),
//! detached `MTLResidencySet` heartbeat, `MTLBinaryArchive` cache, and zero-copy linear dispatch.

use oxil_backend::{BackendError, ComputeBackend, QuantArgs, TensorShape};

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let bits = f32::from(u16::try_from((s >> 33) & 0xFFFF).unwrap_or(0)) / 65_535.0;
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn direct_metal_capabilities_and_selftest() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let caps = backend.gpu_capabilities();
    println!("Direct Metal caps: {}", caps.summary_line());

    let is_paravirtual = caps.device_name.contains("Paravirtual");
    assert_ne!(caps.device_name, "");
    if !is_paravirtual {
        assert!(
            caps.apple_gpu_family >= 7,
            "expected Apple7+ GPU family, got {}",
            caps.apple_gpu_family
        );
        assert!(caps.gpu_core_count > 0, "expected positive GPU core count");
    }
    assert!(caps.physical_memory_bytes > 0);
    assert!(caps.recommended_working_set_bytes > 0);
    assert!(
        backend.direct_metal_selftest(),
        "Direct Metal selftest failed (device/queue/pipelines)"
    );
    if caps.macos_version.0 >= 15 && !is_paravirtual {
        assert!(
            caps.has_detached_residency,
            "expected detached MTLResidencySet active on macOS 15+"
        );
    }
    assert!(
        caps.binary_archive_active,
        "expected persistent MTLBinaryArchive cache active"
    );
    Ok(())
}

#[test]
fn direct_metal_detached_residency_lifecycle() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let caps = backend.gpu_capabilities();
    if !caps.has_detached_residency {
        return Ok(());
    }

    backend.clear_residency();
    assert_eq!(backend.resident_weight_buffer_count(), 0);

    // 128 KiB standalone MTLBuffer (above MLX's 256-byte MTLHeap sub-allocator threshold).
    let raw = backend.tensor_from_f32(
        &deterministic_vec(65_536, 17, 0.25),
        &TensorShape::new(vec![256, 256]),
    )?;
    let w = backend.cast_bf16(&raw)?;
    backend.eval(&w)?;

    backend.register_resident_weight(&w);
    let count_first = backend.resident_weight_buffer_count();
    assert_eq!(count_first, 1);

    // Duplicate registration of the same MTLBuffer must deduplicate cleanly.
    backend.register_resident_weight(&w);
    assert_eq!(backend.resident_weight_buffer_count(), 1);

    backend.touch_residency();
    backend.clear_residency();
    assert_eq!(backend.resident_weight_buffer_count(), 0);
    Ok(())
}

#[test]
fn direct_metal_affine_linear_q4_and_q8_parity() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let k = 256usize;
    let n = 130usize; // Deliberately non-multiple of 8 to exercise row-tail guard.

    for (bits, gs) in [(4_i32, 64_i32), (8_i32, 64_i32), (8_i32, 128_i32)] {
        let w_f32 = backend.tensor_from_f32(
            &deterministic_vec(n * k, 100 + u64::try_from(bits).unwrap_or(0), 0.35),
            &TensorShape::new(vec![n, k]),
        )?;
        let w_bf16 = backend.cast_bf16(&w_f32)?;
        let q = backend.quantize_affine(&w_bf16, gs, bits)?;

        for m in [1usize, 5, 8, 12] {
            let x_f32 = backend.tensor_from_f32(
                &deterministic_vec(m * k, 500 + m as u64, 0.5),
                &TensorShape::new(vec![1, m, k]),
            )?;
            let x_bf16 = backend.cast_bf16(&x_f32)?;

            let reference = backend.quantized_matmul(
                &x_bf16,
                &q.weight,
                &q.scales,
                Some(&q.biases),
                QuantArgs {
                    group_size: gs,
                    bits,
                    mode: "affine",
                },
            )?;
            let direct =
                backend.direct_affine_linear(&x_bf16, &q.weight, &q.scales, &q.biases, gs, bits)?;
            assert_eq!(direct.shape(), vec![1, m, n]);

            let rel_l2 = backend.rel_l2_diff(&direct, &reference)?;
            assert!(
                rel_l2 < 5e-3,
                "Direct Metal Q{bits} gs={gs} M={m} diverged from MLX: rel_l2={rel_l2}"
            );
        }
    }
    Ok(())
}
