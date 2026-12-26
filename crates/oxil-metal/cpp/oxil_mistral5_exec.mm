#include "oxil_mistral5_runtime.hpp"
#include "oxil_mistral5_state.hpp"

#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

inline std::size_t align64_exec(std::size_t n) {
  return (n + 63u) & ~std::size_t(63u);
}

struct M5WideReadParamsHost {
  std::uint32_t T, D, num_streams, has_read2;
  float eps, pad0;
};

struct M5WideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

struct M5GdpCommitParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5MoeParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t pad0, pad1;
};

}  // namespace

M5StepOut m5_forward_core(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    const std::uint32_t* mm_pos,
    const std::uint16_t* mm_bf16,
    std::size_t mm_count,
    std::size_t mm_bf16_len,
    bool copy_last_logits,
    bool copy_all_logits,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    bool skip_lm_head,
    rust::Slice<float> out_logits) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (mm_bf16_len != mm_count * std::size_t(eng->dim)) {
      throw std::runtime_error("oxil-metal m5: mm_embeds_bf16 count mismatch vs img_token_id count");
    }
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0u || T > 2048u) {
      throw std::runtime_error("oxil-metal m5: forward token chunk must be in 1..=2048");
    }
    if (save_spec_snapshots && T > 4u) {
      throw std::runtime_error("oxil-metal m5: save_spec_snapshots requires T <= 4");
    }

    auto& slot = eng->active_slot();
    const std::uint32_t pos_start = slot.kv_pos;
    const std::uint32_t total_kv = pos_start + T;
    if (sync_mtp_prefill && eng->mtp.enabled && !save_spec_snapshots &&
        pos_start > 0u && slot.mtp_kv_pos + 1u != pos_start) {
      throw std::runtime_error("oxil-metal m5: sync_mtp_prefill requires mtp_kv_pos + 1 == pos_start");
    }
    const std::uint32_t mtp_end =
        (sync_mtp_prefill && eng->mtp.enabled && !save_spec_snapshots && pos_start > 0u)
            ? (slot.mtp_kv_pos + T)
            : total_kv;
    const std::uint32_t max_kv = std::max<std::uint32_t>(total_kv, mtp_end);
    eng->ensure_slot_kv_capacity(slot, max_kv + 4u, eng->mtp.enabled);

    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, T, max_kv, L);

    std::memcpy(eng->tok_id_buf.contents, tokens.data(), std::size_t(T) * sizeof(std::uint32_t));
    if (sync_mtp_prefill && eng->mtp.enabled && pos_start > 0u) {
      std::memcpy(
          static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.final_h_prev,
          slot.saved_hidden_buf.contents,
          std::size_t(eng->dim) * 2u);
    }

    // Zero-copy CPU embedding fill directly from mmap_ptr -> scratch L.streams [T, 3, D] BF16,
    // with optional multimodal BF16 row injection at `mm_pos`.
    m5_fill_cpu_embeds(
        *eng, tokens.data(), T, 0u, mm_pos, mm_bf16, mm_count, eng->num_residuals,
        static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.streams);

    const auto t0 = std::chrono::steady_clock::now();
    auto& s = *eng->stream;
    const char* cal_dir = (T >= 16u && !save_spec_snapshots) ? m5_cal_dump_dir() : nullptr;
    const char* act_dir = (T >= 16u && !save_spec_snapshots) ? m5_act_dump_dir() : nullptr;
    const char* w2_dir = (T >= 16u && !save_spec_snapshots) ? m5_w2_diag_dir() : nullptr;
    const bool any_probe = (cal_dir != nullptr) || (act_dir != nullptr) || (w2_dir != nullptr);
    static const bool prof = []() {
      const char* p = std::getenv("OXIL_M5_PROFILE");
      return p && p[0] != '0' && p[0] != '\0';
    }();
    static const bool dbg_on = []() {
      const char* d = std::getenv("OXIL_M5_DEBUG");
      return d && d[0] != '0' && d[0] != '\0';
    }();
    double prof_gdp = 0.0, prof_dsa = 0.0, prof_dense = 0.0;
    double prof_moe_rs = 0.0, prof_moe_rt = 0.0, prof_head = 0.0;
    auto prof_t = std::chrono::steady_clock::now();
    auto prof_sync = [&](double& bucket, std::size_t si) {
      if (!prof) return;
      s.commit_and_wait();
      const auto now = std::chrono::steady_clock::now();
      bucket += std::chrono::duration<double, std::milli>(now - prof_t).count();
      prof_t = now;
      s.begin();
      eng->sync_residency_and_attach_stage(s, si);
    };
    const auto& psos = mistral5_psos();
    id<MTLBuffer> sc = eng->scratch_buf;
    const bool score_all = (T <= 4u) && (save_spec_snapshots || copy_all_logits);
    const std::uint32_t T_lm = score_all ? T : 1u;

    const bool need_logits_buf =
        (copy_last_logits || copy_all_logits) && !out_logits.empty();
    // Sampled MTP verify (`copy_all_logits && save_spec_snapshots`) consumes `out_logits` directly
    // on CPU and never reads `argmax_tokens` -> skip redundant 4.2 MB argmax scan + 2 barriers!
    const bool skip_argmax = need_logits_buf && copy_all_logits && save_spec_snapshots;

    for (std::size_t si = 0u; si < eng->stages.size(); ++si) {
      const auto& st = eng->stages[si];
      s.begin();
      eng->sync_residency_and_attach_stage(s, si);

      if (st.block_begin < st.block_end) {
        const auto& b0 = eng->blocks[st.block_begin];
        const bool has_sc0 = (b0.ffn_kind == 2u);
        const M5WideReadParamsHost wrp0{
            T, eng->dim, eng->num_residuals, has_sc0 ? 1u : 0u, eng->norm_eps,
            (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
        s.set_pipeline(psos.wide_read_norm);
        s.set_buffer(mk_buf(sc, L.streams), 0u);
        s.set_buffer(mk_ref(b0.attn_read_logit), 1u);
        s.set_buffer(mk_ref(b0.attn_norm), 2u);
        s.set_buffer(mk_buf(sc, L.norm1), 3u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_read_logit) : mk_ref(b0.attn_read_logit), 4u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_norm) : mk_ref(b0.attn_norm), 5u);
        s.set_buffer(mk_buf(sc, L.norm2), 6u);
        s.set_bytes(&wrp0, sizeof(wrp0), 7u);
        s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        s.barrier();
      }

      for (std::uint32_t bi = st.block_begin; bi < st.block_end; ++bi) {
        const auto& b = eng->blocks[bi];
        const bool hypic_active_here =
            eng->hypic_recording && eng->active_slot_id == eng->hypic_slot_id;
        if (!prof && T <= 4u && b.ffn_kind == 2u && !b.stream_experts_ondemand &&
            !hypic_active_here) {
          if (!b.is_dsa) {
            if (b.expert_format == 2u) {
              m5_encode_gdp_and_fitq_moe_concurrent(
                  s, psos, *eng, b, slot.gdp_states[b.gdp_idx], L, T, save_spec_snapshots);
            } else {
              m5_encode_gdp_and_moe_concurrent(
                  s, psos, *eng, b, slot.gdp_states[b.gdp_idx], L, T, save_spec_snapshots);
            }
          } else {
            const M5DsaMoeConcDesc desc{
                false, b.has_indexer, b.use_sparse,
                b.dsa_wq, b.dsa_wk, b.dsa_wv, b.dsa_wo,
                b.idx_q_ln_w, b.idx_q_ln_b, b.idx_k_ln_w, b.idx_k_ln_b,
                b.idx_wq_b, b.idx_wk, b.idx_w_proj,
                slot.dsa_caches[b.dsa_idx],
                b.attn_write_logit, b.attn_ret_logit, b.ffn_read_logit, b.ffn_norm,
                b.moe_gate, b.moe_router_bias_f32, b.moe_down, b.moe_up, b.moe_latent_norm,
                b.shared_w1, b.shared_w2, b.expert_ptrs_buf, b.expert_format,
                b.fitq_w1_code, b.fitq_w2_code, b.fitq_shared_w1_isign};
            m5_encode_dsa_and_moe_concurrent(s, psos, *eng, desc, L, T, pos_start);
          }
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, true, T, bi, st);
          continue;
        }

        if (!b.is_dsa) {
          m5_encode_gdp_core(
              s, psos, *eng, b, slot.gdp_states[b.gdp_idx],
              sc, L.norm1, sc, L.upd1, L, T, save_spec_snapshots);
          prof_sync(prof_gdp, si);
        } else {
          m5_encode_dsa_core(
              s, psos, *eng,
              b.dsa_wq, b.dsa_wk, b.dsa_wv, b.dsa_wo,
              b.has_indexer, b.use_sparse,
              b.idx_q_ln_w, b.idx_q_ln_b, b.idx_k_ln_w, b.idx_k_ln_b,
              b.idx_wq_b, b.idx_wk, b.idx_w_proj,
              slot.dsa_caches[b.dsa_idx],
              sc, L.norm1, sc, L.upd1, L, T, pos_start);
          prof_sync(prof_dsa, si);
        }

        if (b.ffn_kind == 0u) {
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.attn_write_logit, b.attn_ret_logit, false, T, bi, st);
          continue;
        }

        {
          const M5WideFusedParamsHost wfp{
              T, eng->dim, eng->num_residuals, 0u, 0u, 0u, eng->wide_max_forget, eng->norm_eps};
          s.set_pipeline(psos.wide_write_read_norm);
          s.set_buffer(mk_buf(sc, L.streams), 0u);
          s.set_buffer(mk_buf(sc, L.upd1), 1u);
          s.set_buffer(mk_buf(sc, L.upd1), 2u);
          s.set_buffer(mk_ref(b.attn_write_logit), 3u);
          s.set_buffer(mk_ref(b.attn_ret_logit), 4u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 5u);
          s.set_buffer(mk_ref(b.ffn_norm), 6u);
          s.set_buffer(mk_buf(sc, L.norm1), 7u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 8u);
          s.set_buffer(mk_ref(b.ffn_norm), 9u);
          s.set_buffer(mk_buf(sc, L.upd2), 10u);
          s.set_bytes(&wfp, sizeof(wfp), 11u);
          s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }

        if (b.ffn_kind == 1u) {
          m5_encode_linear(s, psos, sc, L.norm1, b.dense_w1, sc, L.ws1, T, true, false, eng->relu2_clamp);
          s.barrier();
          m5_encode_linear(s, psos, sc, L.ws1, b.dense_w2, sc, L.upd1, T, false, false, eng->relu2_clamp);
          s.barrier();
          prof_sync(prof_dense, si);
        } else if (!b.stream_experts_ondemand) {
          if (prof || any_probe) {
            m5_encode_moe_router_and_shared(
                s, psos, *eng,
                b.moe_gate, b.moe_router_bias_f32, b.moe_down,
                b.shared_w1, b.shared_w2,
                sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
            if (any_probe) {
              s.commit_and_wait();
              m5_cal_record_pre_moe(b.block_idx, b.shared_w1.out_dim, *eng, L, T);
              s.begin();
              eng->sync_residency_and_attach_stage(s, si);
            } else {
              prof_sync(prof_moe_rs, si);
            }
            m5_encode_moe_routed_tail(
                s, psos, *eng,
                b.moe_up, b.moe_latent_norm,
                b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
                b.fitq_shared_w1_isign,
                sc, L.upd1, L, T);
            if (any_probe) {
              s.commit_and_wait();
              m5_cal_record_post_moe(b.block_idx, b.expert_format, *eng, L, T);
              s.begin();
              eng->sync_residency_and_attach_stage(s, si);
            } else {
              prof_sync(prof_moe_rt, si);
            }
          } else {
            m5_encode_moe_core(
                s, psos, *eng,
                b.moe_gate, b.moe_router_bias_f32,
                b.moe_down, b.moe_up, b.moe_latent_norm,
                b.shared_w1, b.shared_w2,
                b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
                b.fitq_shared_w1_isign,
                sc, L.norm1, sc, L.norm2,
                sc, L.upd1, sc, L.upd2,
                L, T);
          }
        } else {
          // On-demand expert streaming for overflow MXFP4 blocks on 64 GB Mac:
          // runs router + shared expert on GPU, stages ONLY the unique active top-10 experts (~33 MB),
          // and resumes Metal 4 execution with ZERO 29+29 GB IOGPU eviction!
          m5_encode_moe_router_and_shared(
              s, psos, *eng,
              b.moe_gate, b.moe_router_bias_f32, b.moe_down,
              b.shared_w1, b.shared_w2,
              sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
          s.commit_and_wait();
          if (any_probe) m5_cal_record_pre_moe(b.block_idx, b.shared_w1.out_dim, *eng, L, T);

          const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
              static_cast<const std::uint8_t*>(sc.contents) + L.ws9);
          const std::size_t total_slots = std::size_t(T) * eng->moe_top_k;
          std::uint8_t seen[512] = {};
          std::uint32_t uniq[512];
          std::size_t u_cnt = 0u;
          for (std::size_t i = 0u; i < total_slots; ++i) {
            const std::uint32_t eid = topk_ids[i];
            if (eid < eng->moe_num_experts && !seen[eid]) {
              seen[eid] = 1u;
              uniq[u_cnt++] = eid;
            }
          }
          m5_ensure_staged_experts(*eng, u_cnt);

          struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
          const std::size_t w1_b = std::size_t(eng->moe_inter_dim) * (eng->moe_latent_dim / 2u);
          const std::size_t s1_b = std::size_t(eng->moe_inter_dim) * (eng->moe_latent_dim / 32u);
          const std::size_t w2_b = std::size_t(eng->moe_latent_dim) * (eng->moe_inter_dim / 2u);
          const std::size_t s2_b = std::size_t(eng->moe_latent_dim) * (eng->moe_inter_dim / 32u);
          const std::size_t o_s1 = align64_exec(w1_b);
          const std::size_t o_w2 = o_s1 + align64_exec(s1_b);
          const std::size_t o_s2 = o_w2 + align64_exec(w2_b);
          const std::size_t stride = o_s2 + align64_exec(s2_b);
          auto* dst_base = static_cast<std::uint8_t*>(eng->staged_experts_buf.contents);
          const std::uint64_t gpu_base = eng->staged_experts_buf.gpuAddress;
          auto* eptrs = static_cast<GpuMxfp4*>(eng->staged_eptrs_buf.contents);
          for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
            const std::uint32_t eid = uniq[ui];
            const auto& hloc = b.host_mxfp4_experts[eid];
            const std::size_t off = ui * stride;
            auto* dp = dst_base + off;
            std::memcpy(dp, hloc.w1, w1_b);
            std::memcpy(dp + o_s1, hloc.s1, s1_b);
            std::memcpy(dp + o_w2, hloc.w2, w2_b);
            std::memcpy(dp + o_s2, hloc.s2, s2_b);
            eptrs[eid] = GpuMxfp4{
                gpu_base + off,
                gpu_base + off + o_s1,
                gpu_base + off + o_w2,
                gpu_base + off + o_s2,
            };
          }

          s.begin();
          eng->sync_residency_and_attach_stage(s, si);
          m5_encode_moe_routed_tail(
              s, psos, *eng,
              b.moe_up, b.moe_latent_norm,
              eng->staged_eptrs_buf, 0u, -1, -1, false,
              sc, L.upd1, L, T);
          if (any_probe) {
            s.commit_and_wait();
            m5_cal_record_post_moe(b.block_idx, b.expert_format, *eng, L, T);
            s.begin();
            eng->sync_residency_and_attach_stage(s, si);
          }
        }

        m5_encode_wide_write_read_next(
            s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, (b.ffn_kind == 2u), T, bi, st);
      }

      if (st.includes_head) {
        if (st.block_begin == st.block_end) {
          const M5WideReadParamsHost wrp_out{
              T, eng->dim, eng->num_residuals, 0u, eng->norm_eps,
              (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
          s.set_pipeline(psos.wide_read_norm);
          s.set_buffer(mk_buf(sc, L.streams), 0u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 1u);
          s.set_buffer(mk_ref(eng->final_norm), 2u);
          s.set_buffer(mk_buf(sc, L.final_h), 3u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 4u);
          s.set_buffer(mk_ref(eng->final_norm), 5u);
          s.set_buffer(mk_buf(sc, L.upd2), 6u);
          s.set_bytes(&wrp_out, sizeof(wrp_out), 7u);
          s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }

        if (!skip_lm_head) {
          const std::size_t lm_x_off =
              score_all ? L.final_h : (L.final_h + std::size_t(T - 1u) * eng->dim * 2u);
          if (!need_logits_buf) {
            m5_encode_lm_head_argmax(
                s, psos, sc, lm_x_off, eng->lm_head,
                eng->argmax_v_buf, eng->argmax_i_buf, eng->argmax_out_buf, 0u,
                T_lm, eng->vocab_size);
          } else {
            m5_encode_linear(s, psos, sc, lm_x_off, eng->lm_head, eng->logits_buf, 0u, T_lm, false, true, eng->relu2_clamp);
            if (!skip_argmax) {
              s.barrier();
              m5_encode_argmax(
                  s, psos, eng->logits_buf, eng->argmax_v_buf, eng->argmax_i_buf,
                  eng->argmax_out_buf, 0u, T_lm, eng->vocab_size);
            }
          }
        }
      }

      s.commit_and_wait();
      if (act_dir && st.includes_head) {
        m5_cal_record_final_h(*eng, L, T);
      }
      if (prof && st.includes_head) {
        const auto now = std::chrono::steady_clock::now();
        prof_head += std::chrono::duration<double, std::milli>(now - prof_t).count();
        prof_t = now;
      }
    }
    if (any_probe) m5_cal_flush_to_disk(cal_dir, act_dir, w2_dir);
    if (prof) {
      std::fprintf(stderr,
          "[M5_PROF] T=%u gdp=%.2f dsa=%.2f dense=%.2f moe_rs=%.2f moe_rt=%.2f head=%.2f sum=%.2fms\n",
          T, prof_gdp, prof_dsa, prof_dense, prof_moe_rs, prof_moe_rt, prof_head,
          prof_gdp + prof_dsa + prof_dense + prof_moe_rs + prof_moe_rt + prof_head);
    }

    if (sync_mtp_prefill && eng->mtp.enabled && !save_spec_snapshots) {
      if ((pos_start == 0u && T >= 2u) || pos_start > 0u) {
        auto* ws3_ptr = static_cast<std::uint8_t*>(sc.contents) + L.ws3;
        s.begin();
        eng->sync_residency_and_attach_mtp(s);
        if (pos_start == 0u && T >= 2u) {
          m5_fill_cpu_embeds(
              *eng, tokens.data() + 1u, T - 1u, 1u, mm_pos, mm_bf16, mm_count, 1u, ws3_ptr);
          m5_encode_mtp_layer(
              s, psos, *eng,
              sc, L.ws3,
              sc, L.final_h,
              sc, L.upd1, L, T - 1u, 0u);
        } else {
          m5_fill_cpu_embeds(
              *eng, tokens.data(), T, 0u, mm_pos, mm_bf16, mm_count, 1u, ws3_ptr);
          m5_encode_mtp_layer(
              s, psos, *eng,
              sc, L.ws3,
              sc, L.final_h_prev,
              sc, L.upd1, L, T, slot.mtp_kv_pos);
        }
        s.commit_and_wait();
      }
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    if (dbg_on) {
      auto rms_bf16 = [](const void* ptr, std::size_t n) {
        const auto* p = static_cast<const std::uint16_t*>(ptr);
        double ss = 0.0;
        std::size_t nans = 0, zeros = 0;
        for (std::size_t i = 0; i < n; ++i) {
          std::uint32_t u = std::uint32_t(p[i]) << 16u;
          float f = 0.0f;
          std::memcpy(&f, &u, 4u);
          if (!std::isfinite(f)) ++nans;
          if (f == 0.0f) ++zeros;
          ss += double(f) * double(f);
        }
        return std::make_tuple(std::sqrt(ss / std::max<std::size_t>(n, 1u)), nans, zeros);
      };
      const auto* base = static_cast<const std::uint8_t*>(sc.contents);
      auto [s_rms, s_nan, s_z] = rms_bf16(base + L.streams, eng->dim);
      auto [f_rms, f_nan, f_z] = rms_bf16(base + L.final_h, eng->dim);
      std::size_t streamed_cnt = 0u;
      for (const auto& b : eng->blocks) {
        if (b.stream_experts_ondemand) ++streamed_cnt;
      }
      std::fprintf(stderr,
          "[M5_DBG] m4=%d stages=%zu streamed=%zu T=%u wall=%.1fms streams=(rms=%.4g nan=%zu z=%zu) final_h=(rms=%.4g nan=%zu z=%zu) st0_gb=%.2f\n",
          int(eng->use_metal4), eng->stages.size(), streamed_cnt, T, wall_ms, s_rms, s_nan, s_z, f_rms, f_nan, f_z,
          (!eng->stages.empty() && eng->stages[0].res_set)
              ? double(eng->stages[0].res_set.allocatedSize) / 1e9 : 0.0);
    }

    const auto* fh_ptr = static_cast<const std::uint8_t*>(sc.contents) + L.final_h;
    const std::size_t row_bytes = std::size_t(eng->dim) * 2u;
    if (save_spec_snapshots) {
      std::memcpy(slot.last_hidden_buf.contents, fh_ptr, std::size_t(T) * row_bytes);
      slot.last_spec_len = T;
    } else {
      std::memcpy(slot.last_hidden_buf.contents, fh_ptr + std::size_t(T - 1u) * row_bytes, row_bytes);
      std::memcpy(slot.saved_hidden_buf.contents, fh_ptr + std::size_t(T - 1u) * row_bytes, row_bytes);
      slot.kv_pos = total_kv;
      if (sync_mtp_prefill && eng->mtp.enabled) {
        slot.mtp_kv_pos = (total_kv > 0u) ? (total_kv - 1u) : 0u;
      }
      slot.last_spec_len = 0u;
      slot.mtp_step0_synced = false;
      if (eng->hypic_recording && eng->active_slot_id == eng->hypic_slot_id) {
        if (eng->hypic_skip_remaining > 0u && T >= eng->hypic_skip_remaining &&
            T >= 16u && eng->gdp_hh <= 3u) {
          eng->hypic_seam_probe_captured = true;
        }
        eng->hypic_skip_remaining =
            (eng->hypic_skip_remaining > T) ? (eng->hypic_skip_remaining - T) : 0u;
      }
    }

    rust::Vec<std::uint32_t> argmax_out;
    if (!skip_lm_head) {
      bool saw_high = false;
      if (!skip_argmax) {
        argmax_out.reserve(T_lm);
        const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
        for (std::uint32_t i = 0u; i < T_lm; ++i) {
          argmax_out.push_back(am[i]);
          if (am[i] >= 65536u) saw_high = true;
        }
      } else {
        for (std::uint32_t i = 0u; i < T; ++i) {
          if (tokens[i] >= 65536u) saw_high = true;
        }
      }
      if (saw_high) {
        eng->mtp_recent_high_tok = 8u;
      } else if (eng->mtp_recent_high_tok > 0u) {
        eng->mtp_recent_high_tok -= 1u;
      }

      if (!out_logits.empty()) {
        const auto* lg = static_cast<const float*>(eng->logits_buf.contents);
        if (copy_all_logits && out_logits.size() >= std::size_t(T_lm) * eng->vocab_size) {
          std::memcpy(out_logits.data(), lg, std::size_t(T_lm) * eng->vocab_size * sizeof(float));
        } else if (copy_last_logits && out_logits.size() >= eng->vocab_size) {
          std::memcpy(
              out_logits.data(),
              lg + std::size_t(T_lm - 1u) * eng->vocab_size,
              std::size_t(eng->vocab_size) * sizeof(float));
        }
      }
    }

    return M5StepOut{
        .argmax_tokens = std::move(argmax_out),
        .kv_pos = slot.kv_pos,
        .gpu_ms = wall_ms,
    };
  }
}

M5StepOut oxil_metal_m5_forward(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool copy_last_logits,
    bool copy_all_logits,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits) {
  return m5_forward_core(
      handle, tokens, nullptr, nullptr, 0u, 0u, copy_last_logits, copy_all_logits,
      save_spec_snapshots, sync_mtp_prefill, false, out_logits);
}

void oxil_metal_m5_forward_no_head(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool sync_mtp_prefill) {
  rust::Slice<float> empty_logits;
  (void)m5_forward_core(
      handle, tokens, nullptr, nullptr, 0u, 0u, false, false,
      false, sync_mtp_prefill, true, empty_logits);
}

std::uint32_t oxil_metal_m5_forward_mm(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    std::uint32_t img_token_id,
    rust::Slice<const std::uint16_t> mm_embeds_bf16,
    bool copy_last_logits,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits) {
  std::vector<std::uint32_t> mm_pos;
  for (std::size_t i = 0u; i < tokens.size(); ++i) {
    if (tokens[i] == img_token_id) {
      mm_pos.push_back(static_cast<std::uint32_t>(i));
    }
  }
  const std::size_t m = mm_pos.size();
  M5StepOut out = m5_forward_core(
      handle, tokens, m > 0u ? mm_pos.data() : nullptr,
      m > 0u ? mm_embeds_bf16.data() : nullptr, m, mm_embeds_bf16.size(),
      copy_last_logits, false, false, sync_mtp_prefill, false, out_logits);
  return out.argmax_tokens.empty() ? 0u : out.argmax_tokens.back();
}

}  // namespace oxil::metal
