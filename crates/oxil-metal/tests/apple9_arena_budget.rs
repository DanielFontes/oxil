//! Regression bounds for Apple9 (`table16` + `sums32`) reusable scratch sizing across
//! `oxil_dflash.mm`, `oxil_dflash_batch.mm`, `oxil_qwen4.mm`, `oxil_qwen4_batch.mm`,
//! `oxil_qwen4_batch_spec.mm`, and `oxil_qwen4_prefill.mm` (issue #56).

const fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

const fn table16_bytes(m: u32, k: u32) -> u64 {
    16 * ((m as u64 + 7) >> 3) * (k as u64)
}

const fn sums32_bytes(m: u32, k: u32) -> u64 {
    ((m as u64 + 7) >> 3) * (k as u64)
}

#[test]
fn qwen4_and_dflash_reusable_x_mma_buffers_fit_apple9_table16_and_sums32() {
    // Swift-Qwen4-35B-A3B geometry (H=2048, HC=4, I=6144, DFlash fc in_features = 5*2048 = 10240).
    let max_k_qwen4 = 8_192u32;
    let max_k_dflash = 10_240u32;

    // `oxil_qwen4.mm`, `oxil_qwen4_batch.mm`, `oxil_qwen4_batch_spec.mm` pre-allocate
    // `32 * max_k * 2` for `x_mma` and `4 * max_k` for `x_unscale`.
    let qwen4_x_mma = 32 * u64::from(max_k_qwen4) * 2;
    let qwen4_x_unscale = 4 * u64::from(max_k_qwen4);
    for m in 3..=32u32 {
        assert!(
            qwen4_x_mma >= table16_bytes(m, max_k_qwen4),
            "qwen4 x_mma too small for m={m}"
        );
        assert!(
            qwen4_x_unscale >= sums32_bytes(m, max_k_qwen4),
            "qwen4 x_unscale too small for m={m}"
        );
    }

    // `oxil_dflash_batch.mm` supports up to `max_m = 64` while `M_ctx` or `S_tot` can be `<= 32`
    // (taking the Apple9 `table16` path); `std::min(max_m, 32)` ensures `x_unscale` never shrinks
    // below `sums32_bytes(32, max_k_df)` when `max_m > 32`.
    for max_m in [1u32, 3, 7, 8, 16, 24, 32, 48, 64] {
        let m_pad = u64::from((max_m + 7) & !7);
        let capped = max_m.min(32);
        let x_mma_b =
            (m_pad * u64::from(max_k_dflash) * 2).max(table16_bytes(capped, max_k_dflash));
        let x_un_b = (m_pad * 4 + 128).max(sums32_bytes(capped, max_k_dflash));
        for sub_m in 3..=capped {
            assert!(
                x_mma_b >= table16_bytes(sub_m, max_k_dflash),
                "dflash_batch x_mma too small for max_m={max_m} sub_m={sub_m}"
            );
            assert!(
                x_un_b >= sums32_bytes(sub_m, max_k_dflash),
                "dflash_batch x_unscale too small for max_m={max_m} sub_m={sub_m}"
            );
        }
    }
}

#[test]
fn dflash_single_stream_priv_need_covers_all_allocations_with_headroom() {
    // Exact Swift-Qwen4-35B-A3B DFlash2 parameters (`oxil_dflash.mm`).
    let (block, n_layers) = (8u64, 5u64);
    let slots = block - 1;
    let (hidden, inter, n_q, n_kv, rank, v_sub) =
        (2_048u64, 6_144u64, 16u64, 2u64, 512u64, 248_320u64);
    let max_k_df = 10_240u32;

    for n_ctx in [8u64, 32, 512, 2_048] {
        let max_bm = block.max(n_ctx);
        let m_pad = (max_bm + 7) & !7;
        let t16_m = u32::try_from(max_bm.min(32)).unwrap_or(32);
        for bf16_hw in [false, true] {
            for splits in [1u64, 4, 8] {
                let logits_bytes = slots * v_sub * 2;
                let ctx_kv_stride = align256(n_ctx.max(1) * 2 * n_kv * 128 * 2);
                let x_mma_bytes = if bf16_hw {
                    (8 * u64::from(max_k_df) * 2).max(table16_bytes(t16_m, max_k_df))
                } else {
                    (8 * u64::from(max_k_df) * 2).max(m_pad * u64::from(max_k_df) * 2)
                };
                let x_unscale_bytes = if bf16_hw {
                    128u64.max(sums32_bytes(t16_m, max_k_df))
                } else {
                    128u64.max(m_pad * 4)
                };

                let act_bytes = max_bm * (2 * hidden) * 2
                    + block * (5 * hidden + 3 * inter + 4 * (n_q + 2 * n_kv) * 128) * 2
                    + n_q * block * splits * 130 * 4
                    + slots * (rank * 2 + 2 * 64 * 16 * 4)
                    + n_layers * ctx_kv_stride
                    + x_mma_bytes
                    + x_unscale_bytes;
                let priv_need = logits_bytes + act_bytes + 4 * 1024 * 1024;

                // Exact sum of every `arena.alloc_scratch(...)` call in `oxil_dflash.mm` (256-byte aligned).
                let alloc_sum = align256(block * hidden * 2)
                    + 2 * align256(max_bm * hidden * 2)
                    + 4 * align256(block * hidden * 2)
                    + align256(block * (n_q + 2 * n_kv) * 128 * 2)
                    + align256(n_q * block * 128 * 2)
                    + 2 * align256(n_kv * block * 128 * 2)
                    + align256(block * n_q * 128 * 2)
                    + align256(block * 2 * inter * 2)
                    + align256(block * inter * 2)
                    + align256(n_q * block * splits * 128 * 4)
                    + 2 * align256(n_q * block * splits * 4)
                    + align256(logits_bytes)
                    + align256(slots * rank * 2)
                    + 2 * align256(slots * 64 * 16 * 4)
                    + align256(x_mma_bytes)
                    + align256(x_unscale_bytes)
                    + align256(n_layers * ctx_kv_stride);

                assert!(
                    priv_need >= alloc_sum + 3 * 1024 * 1024,
                    "n_ctx={n_ctx} bf16={bf16_hw} splits={splits}: priv_need={priv_need} too tight for alloc_sum={alloc_sum}"
                );
                if bf16_hw && n_ctx == 2_048 {
                    assert!(
                        priv_need < 48 * 1024 * 1024,
                        "Apple9/10 DFlash arena should stay compact (<48 MiB) at n_ctx=2048, got {priv_need}"
                    );
                }
            }
        }
    }
}
