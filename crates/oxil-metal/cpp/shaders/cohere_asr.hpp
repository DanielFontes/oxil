#pragma once

namespace oxil::metal {

// Pure Apple Metal 3.1/4.0 compute shaders for Cohere Transcribe 2.0 Nano (`cohere_asr_v2`).
// 100% BF16 weights decoded to FP32 via bit-shift (`as_type<float>(uint(h) << 16)`), compatible
// with Apple7 (M1) through Apple11 (M6) with zero `libmlx` or Python dependencies.
static constexpr const char* kCohereAsrShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// 1. Subsampler Conv2d Stage 0: in [T0, F0=128], w [256, 1, 3, 3], b [256], s=2, p=1 + SiLU -> [256, T1, F1=64]
kernel void cohere_conv2d_in(
    device const float* in_mel [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]], // [T0, F0, T1, F1, C_out, w_off, b_off]
    uint3 gid [[thread_position_in_grid]])
{
    uint f1 = gid.x;
    uint t1 = gid.y;
    uint oc = gid.z;
    uint T0 = p[0], F0 = p[1], T1 = p[2], F1 = p[3], C_out = p[4];
    if (f1 >= F1 || t1 >= T1 || oc >= C_out) return;

    device const ushort* weight = weights_base + p[5];
    device const ushort* bias = weights_base + p[6];
    float acc = bf16_to_f32(bias[oc]);
    device const ushort* w = weight + oc * 9u;
    int t_base = int(t1) * 2 - 1;
    int f_base = int(f1) * 2 - 1;
    for (int kh = 0; kh < 3; ++kh) {
        int ti = t_base + kh;
        if (ti < 0 || ti >= int(T0)) continue;
        device const float* row = in_mel + uint(ti) * F0;
        for (int kw = 0; kw < 3; ++kw) {
            int fi = f_base + kw;
            if (fi < 0 || fi >= int(F0)) continue;
            acc += row[uint(fi)] * bf16_to_f32(w[uint(kh * 3 + kw)]);
        }
    }
    out[(oc * T1 + t1) * F1 + f1] = silu_f32(acc);
}

// 2. Subsampler Depthwise Conv2d: in [C, Ti, Fi], w [C, 1, 3, 3], b [C], s=2, p=1 -> [C, To, Fo]
kernel void cohere_dw_conv2d(
    device const float* inp [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]], // [Ti, Fi, To, Fo, C, w_off, b_off]
    uint3 gid [[thread_position_in_grid]])
{
    uint fo = gid.x;
    uint to = gid.y;
    uint c = gid.z;
    uint Ti = p[0], Fi = p[1], To = p[2], Fo = p[3], C = p[4];
    if (fo >= Fo || to >= To || c >= C) return;

    device const ushort* weight = weights_base + p[5];
    device const ushort* bias = weights_base + p[6];
    float acc = bf16_to_f32(bias[c]);
    device const ushort* w = weight + c * 9u;
    device const float* plane = inp + c * (Ti * Fi);
    int t_base = int(to) * 2 - 1;
    int f_base = int(fo) * 2 - 1;
    for (int kh = 0; kh < 3; ++kh) {
        int ti = t_base + kh;
        if (ti < 0 || ti >= int(Ti)) continue;
        device const float* row = plane + uint(ti) * Fi;
        for (int kw = 0; kw < 3; ++kw) {
            int fi = f_base + kw;
            if (fi < 0 || fi >= int(Fi)) continue;
            acc += row[uint(fi)] * bf16_to_f32(w[uint(kh * 3 + kw)]);
        }
    }
    out[(c * To + to) * Fo + fo] = acc;
}

// 3. Subsampler Pointwise Conv2d (1x1) + SiLU: in [C, T, F], w [C, C, 1, 1], b [C] -> [C, T, F]
kernel void cohere_pw_conv2d_silu(
    device const float* inp [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]], // [T, F, C, w_off, b_off]
    uint3 gid [[thread_position_in_grid]])
{
    uint f = gid.x;
    uint t = gid.y;
    uint oc = gid.z;
    uint T = p[0], F = p[1], C = p[2];
    if (f >= F || t >= T || oc >= C) return;

    device const ushort* weight = weights_base + p[3];
    device const ushort* bias = weights_base + p[4];
    uint spatial = T * F;
    uint pos = t * F + f;
    device const ushort* w_row = weight + oc * C;
    float acc = bf16_to_f32(bias[oc]);
    for (uint ic = 0; ic < C; ++ic) {
        acc += inp[ic * spatial + pos] * bf16_to_f32(w_row[ic]);
    }
    out[oc * spatial + pos] = silu_f32(acc);
}

// 4. Subsampler Transpose+Flatten: [C=256, T3, F3=16] -> [T3, C*F3=4096]
kernel void cohere_subsampler_flatten(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint* p [[buffer(2)]], // [T3, F3, C]
    uint3 gid [[thread_position_in_grid]])
{
    uint f = gid.x;
    uint c = gid.y;
    uint t = gid.z;
    uint T3 = p[0], F3 = p[1], C = p[2];
    if (f >= F3 || c >= C || t >= T3) return;
    out[t * (C * F3) + c * F3 + f] = inp[(c * T3 + t) * F3 + f];
}

// 5. BF16 Linear (M x K) @ (N x K)^T + optional bias + optional scaled residual add
// Uses 2-byte-aligned scalar ushort loads from page-aligned `weights_base + elem_off` so
// arbitrary safetensors offsets (`abs_offset % 8 != 0`) never fault!
kernel void cohere_bf16_linear(
    device const float* x [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device const float* residual [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* p [[buffer(4)]],     // [M, N, K, has_bias, has_res, w_off, b_off]
    constant float* scale [[buffer(5)]], // residual scale (1.0 or 0.5)
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint M = p[0], N = p[1], K = p[2], has_bias = p[3], has_res = p[4];
    uint n = tgp.x * 4u + sgid;
    uint m = tgp.y;
    if (n >= N || m >= M) return;

    device const float* x_row = x + size_t(m) * K;
    device const ushort* w_row = weights_base + size_t(p[5]) + size_t(n) * K;
    float acc = 0.0f;
    uint k4 = K / 4u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        uint j = i * 4u;
        float4 wv = float4(bf16_to_f32(w_row[j]), bf16_to_f32(w_row[j + 1u]),
                           bf16_to_f32(w_row[j + 2u]), bf16_to_f32(w_row[j + 3u]));
        acc += dot(xv, wv);
    }
    for (uint i = k4 * 4u + lane; i < K; i += 32u) {
        acc += x_row[i] * bf16_to_f32(w_row[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(weights_base[size_t(p[6]) + n]);
        if (has_res != 0u) {
            out[size_t(m) * N + n] = residual[size_t(m) * N + n] + (*scale) * acc;
        } else {
            out[size_t(m) * N + n] = acc;
        }
    }
}

// 6. FP32 RMSNorm with BF16 weight: [M, D] -> [M, D]
kernel void cohere_rmsnorm(
    device const float* x [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]],   // [M, D, w_off]
    constant float* eps [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint M = p[0], D = p[1];
    if (tgp >= M) return;
    device const float* row = x + size_t(tgp) * D;
    device const ushort* w = weights_base + size_t(p[2]);
    device float* dst = out + size_t(tgp) * D;

    threadgroup float scratch[8];
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = row[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) scratch[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) / 32u;
    float total = 0.0f;
    if (tid < n_sg) total = scratch[tid];
    total = simd_sum(total);
    if (tid == 0u) scratch[0] = rsqrt(total / float(D) + (*eps));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = scratch[0];
    for (uint i = tid; i < D; i += tg_size) {
        dst[i] = row[i] * inv * bf16_to_f32(w[i]);
    }
}

// 7. Fused Per-Head QK-RMSNorm + optional split-half RoPE: [M, H, D] in-place
kernel void cohere_head_norm_rope(
    device float* buf [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    constant uint* p [[buffer(2)]],   // [M, H, D, pos_offset, apply_rope, w_off]
    constant float* fp [[buffer(3)]], // [eps, rope_theta]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint M = p[0], H = p[1], D = p[2], pos_off = p[3], apply_rope = p[4];
    uint h = tgp.x;
    uint m = tgp.y;
    if (h >= H || m >= M) return;

    device const ushort* w = weights_base + size_t(p[5]);
    device float* vec = buf + (size_t(m) * H + h) * D;
    float ss = 0.0f;
    for (uint i = lane; i < D; i += 32u) {
        float v = vec[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(D) + fp[0]);

    if (apply_rope == 0u) {
        for (uint i = lane; i < D; i += 32u) {
            vec[i] = vec[i] * inv * bf16_to_f32(w[i]);
        }
        return;
    }
    uint half_d = D / 2u;
    float pos = float(pos_off + m);
    float theta = fp[1];
    for (uint i = lane; i < half_d; i += 32u) {
        float a = vec[i] * inv * bf16_to_f32(w[i]);
        float b = vec[i + half_d] * inv * bf16_to_f32(w[i + half_d]);
        float freq = pos * pow(theta, -2.0f * float(i) / float(D));
        float c = cos(freq);
        float s = sin(freq);
        vec[i] = a * c - b * s;
        vec[i + half_d] = b * c + a * s;
    }
}

// 8. SwiGLU: out[i] = silu(gate[i]) * up[i]
kernel void cohere_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total) return;
    out[gid] = silu_f32(gate[gid]) * up[gid];
}

// 9. Conformer GLU: in [T, 2*C] -> out [T, C]
kernel void cohere_glu(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint* p [[buffer(2)]], // [T, C]
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    uint T = p[0], C = p[1];
    if (c >= C || t >= T) return;
    float a = inp[t * (2u * C) + c];
    float b = inp[t * (2u * C) + C + c];
    out[t * C + c] = a / (1.0f + exp(-b));
}

// 10. Conformer Depthwise Conv1d (k=9, pad=4) + BatchNorm1d (eps=1e-5) + SiLU
kernel void cohere_dw_conv1d_bn_silu(
    device const float* inp [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]], // [T, C, K, dw_w, dw_b, bn_w, bn_b, bn_mean, bn_var]
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    uint T = p[0], C = p[1], K = p[2];
    if (c >= C || t >= T) return;

    device const ushort* dw_w = weights_base + size_t(p[3]);
    device const ushort* dw_b = weights_base + size_t(p[4]);
    device const ushort* bn_w = weights_base + size_t(p[5]);
    device const ushort* bn_b = weights_base + size_t(p[6]);
    device const ushort* bn_mean = weights_base + size_t(p[7]);
    device const ushort* bn_var = weights_base + size_t(p[8]);
    int pad = int(K) / 2;
    device const ushort* w = dw_w + c * K;
    float acc = bf16_to_f32(dw_b[c]);
    for (uint k = 0; k < K; ++k) {
        int ti = int(t) + int(k) - pad;
        if (ti >= 0 && ti < int(T)) {
            acc += inp[uint(ti) * C + c] * bf16_to_f32(w[k]);
        }
    }
    float mean = bf16_to_f32(bn_mean[c]);
    float var = bf16_to_f32(bn_var[c]);
    float bn = (acc - mean) * rsqrt(var + 1e-5f) * bf16_to_f32(bn_w[c]) + bf16_to_f32(bn_b[c]);
    out[t * C + c] = silu_f32(bn);
}

// 11. Copy new decoder self-attn K,V [M, n_kv, D] into cache [max_pos, n_kv, D] at pos_off
kernel void cohere_kv_write(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant uint* p [[buffer(4)]], // [M, stride_row, pos_off]
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint m = gid.y;
    uint M = p[0], stride = p[1], pos_off = p[2];
    if (i >= stride || m >= M) return;
    k_cache[(pos_off + m) * stride + i] = k_in[m * stride + i];
    v_cache[(pos_off + m) * stride + i] = v_in[m * stride + i];
}

// 12. Universal Online-Softmax SDPA (bidirectional encoder, causal GQA decoder, & cross-attn)
// 1 simdgroup (32 lanes) per (q_pos, head).
kernel void cohere_sdpa(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint* p [[buffer(4)]], // [q_len, kv_len, n_q, n_kv, D, pos_off, is_causal]
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_len = p[0], kv_len = p[1], n_q = p[2], n_kv = p[3];
    uint D = p[4], pos_off = p[5], is_causal = p[6];
    uint h = tgp.x;
    uint qi = tgp.y;
    if (h >= n_q || qi >= q_len) return;

    uint kvh = h / (n_q / n_kv);
    uint limit = (is_causal != 0u) ? min(kv_len, pos_off + qi + 1u) : kv_len;
    float scale = rsqrt(float(D));

    device const float* q_vec = Q + (qi * n_q + h) * D;
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint elems = (D + 31u) / 32u;
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32u;
        q_reg[e] = (d < D) ? q_vec[d] : 0.0f;
    }

    float max_s = -1e30f;
    float sum_exp = 0.0f;
    for (uint ki = 0; ki < limit; ++ki) {
        device const float* k_vec = K + (ki * n_kv + kvh) * D;
        device const float* v_vec = V + (ki * n_kv + kvh) * D;
        float dot_qk = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32u;
            if (d < D) dot_qk += q_reg[e] * k_vec[d];
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float new_max = max(max_s, dot_qk);
        float alpha = exp(max_s - new_max);
        float w = exp(dot_qk - new_max);
        sum_exp = sum_exp * alpha + w;
        for (uint e = 0; e < elems; ++e) {
            uint d = lane + e * 32u;
            float vv = (d < D) ? v_vec[d] : 0.0f;
            acc[e] = acc[e] * alpha + w * vv;
        }
        max_s = new_max;
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    device float* o_vec = out + (qi * n_q + h) * D;
    for (uint e = 0; e < elems; ++e) {
        uint d = lane + e * 32u;
        if (d < D) o_vec[d] = acc[e] * inv_sum;
    }
}

// 13. Embed decoder token IDs [M] using BF16 token_embedding [V, H] -> [M, H]
kernel void cohere_embed_tokens(
    device const uint* ids [[buffer(0)]],
    device const ushort* weights_base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* p [[buffer(3)]], // [M, H, V, emb_off]
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    uint M = p[0], H = p[1], V = p[2];
    if (d >= H || m >= M) return;
    device const ushort* embed = weights_base + size_t(p[3]);
    uint id = min(ids[m], V - 1u);
    out[m * H + d] = bf16_to_f32(embed[size_t(id) * H + d]);
}

// 14. Greedy Argmax over [V] float logits -> writes single uint32_t token ID
kernel void cohere_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    constant uint& vocab [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float best_v[8];
    threadgroup uint best_i[8];

    float lv = -1e30f;
    uint li = 0u;
    for (uint i = tid; i < vocab; i += tg_size) {
        float v = logits[i];
        if (v > lv) {
            lv = v;
            li = i;
        }
    }
    // Warp reduce
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(lv, off);
        uint oi = simd_shuffle_down(li, off);
        if (ov > lv) { lv = ov; li = oi; }
    }
    uint sg = tid / 32u;
    uint lane = tid % 32u;
    if (lane == 0u) { best_v[sg] = lv; best_i[sg] = li; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint n_sg = (tg_size + 31u) / 32u;
        float fv = best_v[0];
        uint fi = best_i[0];
        for (uint s = 1u; s < n_sg; ++s) {
            if (best_v[s] > fv) { fv = best_v[s]; fi = best_i[s]; }
        }
        out_id[0] = fi;
    }
}
)METAL";

} // namespace oxil::metal
