#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

//! Permanent `> 1 MiB` MoE slab regression test covering `one_expert_view_nd` slicing
//! (both 1D flat mixed-code slabs and 3D homogeneous slabs) + multi-block `rot_in = 512` FWHT
//! against `FitqFile::decode_tensor_cpu` and 0-ULP `L=8 == L=1` parity on Metal GPU.

mod fitq_oracle_common;

use oxil_backend::{ComputeBackend, FitqMoeDecodeParams, TensorShape, require_metal_backend};
use oxil_models::WeightStore;
use oxil_models::fitq::{DecodedFitqTensor, FitqFile, TrellisCode};

use fitq_oracle_common::{MiniFitq, Rng, TempDir, cpu_matmul_nt, default_names, rel_l2_and_max};

const ONE_MIB_BYTES: usize = 1 << 20;

#[test]
#[allow(clippy::float_cmp, reason = "Require zero ULP difference")]
fn fitq_moe_large_slab_exceeds_1mb_view_slicing_zero_ulp_l8()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0x1B10_0512_0128);

    // NE=24 (3 full cycles of all 8 FITQ codes), K=512, NI=256 -> `gate_up` & `down` both strictly > 1 MiB,
    // guaranteeing both 1D flat-slab and 3D `[:1]` `one_expert_view_nd` branches run on every CI pass.
    let (ne, top_k, k, ni) = (24usize, 4usize, 512usize, 256usize);
    for (label, is_mixed) in [("mixed_t2_t6_gt1mb", true), ("homo_t4_gt1mb", false)] {
        let dir = TempDir::new(label)?;
        let path = dir.path().join("moe_gt1mb.fitq");
        let mut fb = MiniFitq::new();
        fb.push_signs("S512", k, k, &mut rng);
        fb.push_signs("S256", ni, ni, &mut rng);
        for e in 0..ne {
            let code = if is_mixed {
                TrellisCode::ALL[e % TrellisCode::ALL.len()]
            } else {
                TrellisCode::T4
            };
            fb.push_packed(
                &format!("mlp.experts.{e}.gate_up"),
                code,
                2 * ni,
                k,
                k,
                128,
                Some("S512"),
                0,
                "mlp_gate_up",
                &mut rng,
            );
            fb.push_packed(
                &format!("mlp.experts.{e}.down"),
                code,
                k,
                ni,
                ni,
                128,
                Some("S256"),
                0,
                "mlp_down",
                &mut rng,
            );
        }
        fb.write_to(&path, &default_names())?;

        let mut store = WeightStore::open(&path)?;
        let (gate_up, down) = store.take_fitq_routed_experts("mlp.experts", ne)?;
        drop(store);

        let (_, gu_proj) = gate_up.as_trellis_switch_proj().ok_or("missing gu_proj")?;
        let (_, dn_proj) = down.as_trellis_switch_proj().ok_or("missing dn_proj")?;
        let gu_bytes: usize = gu_proj.words.shape().iter().product::<usize>() * 4;
        let dn_bytes: usize = dn_proj.words.shape().iter().product::<usize>() * 4;
        assert!(
            gu_bytes > ONE_MIB_BYTES && dn_bytes > ONE_MIB_BYTES,
            "{label}: expected both slabs > 1 MiB to exercise one_expert_view_nd, got gu={gu_bytes} dn={dn_bytes}"
        );

        let x8_vals: Vec<f32> = (0..8 * k).map(|_| rng.next_f32() * 0.25).collect();
        let x8 = backend
            .cast_bf16(&backend.tensor_from_f32(&x8_vals, &TensorShape::new(vec![1, 8, k]))?)?;
        let rl8_vals: Vec<f32> = (0..8 * ne).map(|_| rng.next_f32() * 6.0).collect();
        let rl8 = backend.tensor_from_f32(&rl8_vals, &TensorShape::new(vec![1, 8, ne]))?;
        let sh8 = backend.cast_bf16(
            &backend.tensor_from_f32(&vec![0.0; 8 * k], &TensorShape::new(vec![1, 8, k]))?,
        )?;
        let sg8 = backend
            .cast_bf16(&backend.tensor_from_f32(&[0.0; 8], &TensorShape::new(vec![1, 8, 1]))?)?;

        let y8 = backend
            .fitq_trellis_moe_routed_decode(
                &x8,
                &FitqMoeDecodeParams {
                    num_experts: ne,
                    top_k,
                    norm_topk_prob: true,
                    router_logits: &rl8,
                    shared_out: &sh8,
                    shared_gate_logit: &sg8,
                    gate_up: gu_proj,
                    down: dn_proj,
                },
            )?
            .to_vec_f32()?;

        // 1. Exact 0-ULP `L=8 == 8x L=1` parity across `one_expert_view_nd > 1 MiB` slicing.
        for s in 0..8usize {
            let si = i32::try_from(s)?;
            let xs = backend.slice(&x8, &[0, si, 0], &[1, si + 1, i32::try_from(k)?])?;
            let rls = backend.slice(&rl8, &[0, si, 0], &[1, si + 1, i32::try_from(ne)?])?;
            let shs = backend.slice(&sh8, &[0, si, 0], &[1, si + 1, i32::try_from(k)?])?;
            let sgs = backend.slice(&sg8, &[0, si, 0], &[1, si + 1, 1])?;
            let ys = backend
                .fitq_trellis_moe_routed_decode(
                    &xs,
                    &FitqMoeDecodeParams {
                        num_experts: ne,
                        top_k,
                        norm_topk_prob: true,
                        router_logits: &rls,
                        shared_out: &shs,
                        shared_gate_logit: &sgs,
                        gate_up: gu_proj,
                        down: dn_proj,
                    },
                )?
                .to_vec_f32()?;
            let (_, max_d) = rel_l2_and_max(&y8[s * k..(s + 1) * k], &ys);
            assert_eq!(max_d, 0.0, "{label} step {s}: L=8 vs L=1 must be 0-ULP");
        }

        // 2. Sorted prefill (`op_trellis_moe_prefill`) and CPU oracle parity.
        let gates = backend.softmax(&rl8, -1, true)?;
        let indices = backend.topk_indices(&gates, i32::try_from(top_k)?)?;
        let raw_scores = backend.take_along_axis(&gates, &indices, -1)?;
        let denom = backend.sum_axis(&raw_scores, -1, true)?;
        let scores = backend.div(&raw_scores, &denom)?;
        let (sx, sidx, inv) = backend.moe_sort_tokens_with_inv(&x8, &indices)?;
        let gu_p = gate_up.forward(&backend, &sx, &sidx, true)?;
        let act_p = backend.swiglu_split(&gu_p)?;
        let dn_p = down.forward(&backend, &act_p, &sidx, true)?;
        let y_prefill = backend
            .moe_unsort_combine_prefill(&dn_p, &inv, &scores, &sh8, &sg8)?
            .to_vec_f32()?;

        let cpu = FitqFile::open(&path, false)?;
        let x0 = backend
            .slice(&x8, &[0, 0, 0], &[1, 1, i32::try_from(k)?])?
            .to_vec_f32()?;
        let idx0 = backend
            .slice(&indices, &[0, 0, 0], &[1, 1, i32::try_from(top_k)?])?
            .to_vec_i64()?;
        let sc0 = backend
            .slice(&scores, &[0, 0, 0], &[1, 1, i32::try_from(top_k)?])?
            .to_vec_f32()?;
        let mut ref0 = vec![0.0_f32; k];
        for (slot, &e_i64) in idx0.iter().enumerate() {
            let e = usize::try_from(e_i64)?;
            let DecodedFitqTensor::Matrix { orig: w_gu, .. } =
                cpu.decode_tensor_cpu(&format!("mlp.experts.{e}.gate_up"))?
            else {
                return Err("expected gate_up Matrix".into());
            };
            let DecodedFitqTensor::Matrix { orig: w_dn, .. } =
                cpu.decode_tensor_cpu(&format!("mlp.experts.{e}.down"))?
            else {
                return Err("expected down Matrix".into());
            };
            let gu = cpu_matmul_nt(&x0, &w_gu, 1, 2 * ni, k);
            let mut act = vec![0.0_f32; ni];
            for i in 0..ni {
                let g = gu[i];
                act[i] = (g / (1.0 + (-g).exp())) * gu[ni + i];
            }
            let dn = cpu_matmul_nt(&act, &w_dn, 1, k, ni);
            for i in 0..k {
                ref0[i] += dn[i] * sc0[slot];
            }
        }
        let (rel_dec_cpu, _) = rel_l2_and_max(&y8[..k], &ref0);
        let (rel_pre_cpu, _) = rel_l2_and_max(&y_prefill[..k], &ref0);
        let (rel_dec_pre, _) = rel_l2_and_max(&y8, &y_prefill);
        assert!(
            rel_dec_cpu < 1.5e-2 && rel_pre_cpu < 1.5e-2 && rel_dec_pre < 1.5e-2,
            "{label}: dec_cpu={rel_dec_cpu} pre_cpu={rel_pre_cpu} dec_pre={rel_dec_pre}"
        );
        backend.clear_cache();
    }
    Ok(())
}
