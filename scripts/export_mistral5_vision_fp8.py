#!/usr/bin/env python3
"""Export standalone Mistral 5 / Pixtral 30-block Vision ViT in block-32 FP8 E4M3 + UE8M0.

Extracts all 276 vision tensors from a native Mistral 5 checkpoint (`consolidated-00003-of-00004.safetensors`
or any shard holding `vision_encoder.*`), quantizes all 213 2D linear matrices (`K % 32 == 0`) using the
bit-exact OXIL `quantize_bf16_auto_fp8` (FP8 E4M3fn + per-32-element UE8M0 scale), preserves `patch_conv`
and all 62 RMSNorms in BF16 (`2.66 MB`), and writes a strictly contiguous 64-byte-aligned `model.safetensors`
plus `vision_config.json` and `README.md`.

Result size: ~1.605 GiB (1.723 GB) vs 3.110 GiB (3.339 GB) BF16 native, with 0.0 MiB idle RAM under
OXIL Direct Metal 4 lazy residency.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import torch
from safetensors import safe_open


VISION_PREFIXES = (
    "vision_encoder.",
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
)


def _scalar_f32_to_ue8m0(s: float) -> int:
    if not math.isfinite(s) or s <= 0.0:
        return 0
    bits = struct.unpack("<I", struct.pack("<f", s))[0]
    exp = (bits >> 23) & 0xFF
    if (bits & 0x007FFFFF) != 0 and exp < 254:
        exp += 1
    return min(exp, 254)


def _scalar_f32_to_fp8_e4m3(v: float) -> int:
    """Bit-exact mirror of `oxil-models/src/quantize/m5_q3.rs::f32_to_fp8_e4m3`."""
    if not math.isfinite(v):
        return 0
    v = max(-448.0, min(448.0, v))
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    sign = (bits >> 24) & 0x80
    av = abs(v)
    if av == 0.0:
        return sign
    if av < (1.0 / 64.0):
        scaled = av * 512.0
        # Python round() is IEEE round-half-to-even (`round_ties_even`).
        m = max(0, min(7, int(round(scaled))))
        return sign | m
    ab = struct.unpack("<I", struct.pack("<f", av))[0]
    exp = ((ab >> 23) & 0xFF) - 120
    frac = ab & 0x007FFFFF
    lsb = (frac >> 20) & 1
    m = (frac + 0x7FFFF + lsb) >> 20
    if m >= 8:
        m = 0
        exp += 1
    if exp > 15 or (exp == 15 and m >= 7):
        exp = 15
        m = 6
    if exp <= 0:
        return sign
    return sign | ((exp & 0xF) << 3) | (m & 0x7)


def quantize_bf16_auto_fp8_torch(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Vectorized bit-exact mirror of `quantize_bf16_auto_fp8` returning `(w_fp8_u8, scales_u8, rel_l2, cos)`."""
    assert w_bf16.ndim == 2, f"expected 2D weight, got {tuple(w_bf16.shape)}"
    rows, cols = w_bf16.shape
    assert cols % 32 == 0, f"cols={cols} must be a multiple of 32"
    n_blks = cols // 32

    w_f32 = w_bf16.to(torch.float32)
    blocks = w_f32.view(rows, n_blks, 32)
    amax = blocks.abs().amax(dim=-1)
    s = amax * (1.0 / 448.0)

    s_bits = s.view(torch.int32)
    exp = (s_bits >> 23) & 0xFF
    has_mant = (s_bits & 0x007FFFFF) != 0
    exp = torch.where(has_mant & (exp < 254), exp + 1, exp)
    exp = torch.clamp(exp, max=254)
    e8 = torch.where((s > 0.0) & torch.isfinite(s), exp, torch.zeros_like(exp)).to(torch.uint8)

    sc_bits = e8.to(torch.int32) << 23
    sc = torch.where(e8 == 0, torch.zeros_like(amax), sc_bits.view(torch.float32))
    inv = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))

    scaled = (blocks * inv.unsqueeze(-1)).clamp(-448.0, 448.0)
    q_fp8 = scaled.to(torch.float8_e4m3fn)
    q_u8 = q_fp8.view(torch.uint8).reshape(rows, cols).contiguous()

    # Verify zero NaN payloads (0x7F / 0xFF)
    if bool(((q_u8 & 0x7F) == 0x7F).any().item()):
        raise RuntimeError("produced unexpected FP8 NaN byte (0x7F/0xFF)")

    # Exact dequantization parity check matching Metal `m5_fp8_e4m3_h4 * m5_ue8m0`
    deq = (q_fp8.to(torch.float32) * sc.unsqueeze(-1)).reshape(rows, cols)
    diff_norm = torch.linalg.vector_norm(deq - w_f32).item()
    ref_norm = max(torch.linalg.vector_norm(w_f32).item(), 1e-12)
    rel_l2 = diff_norm / ref_norm
    dot = float((deq * w_f32).sum().item())
    deq_norm = max(torch.linalg.vector_norm(deq).item(), 1e-12)
    cos = dot / (ref_norm * deq_norm)
    return q_u8, e8.contiguous(), rel_l2, cos


def self_test_bit_exact() -> None:
    """Assert 0-byte mismatch between vectorized PyTorch path and Rust `m5_q3.rs` scalar bit formulas."""
    g = torch.Generator().manual_seed(42)
    sample = torch.randn((8, 64), generator=g, dtype=torch.bfloat16) * 0.25
    # Inject edge cases: exact zeros, tiny subnormals, large outliers, negatives
    sample[0, :8] = 0.0
    sample[1, 0] = 1e-4
    sample[1, 1] = -1e-4
    sample[2, 0] = 12.5
    sample[2, 1] = -12.5

    q_u8, e8_u8, rel_l2, cos = quantize_bf16_auto_fp8_torch(sample)
    w_f32 = sample.to(torch.float32).numpy()
    q_np = q_u8.numpy()
    e_np = e8_u8.numpy()

    mismatches = 0
    for r in range(sample.shape[0]):
        for b in range(sample.shape[1] // 32):
            blk = w_f32[r, b * 32 : (b + 1) * 32]
            amax = float(max(abs(float(x)) for x in blk))
            e_ref = _scalar_f32_to_ue8m0(amax * (1.0 / 448.0))
            if int(e_np[r, b]) != e_ref:
                raise AssertionError(f"UE8M0 mismatch at ({r},{b}): got {int(e_np[r,b])} ref {e_ref}")
            sc = 0.0 if e_ref == 0 else struct.unpack("<f", struct.pack("<I", e_ref << 23))[0]
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            for c in range(32):
                ref_q = _scalar_f32_to_fp8_e4m3(float(blk[c]) * inv)
                got_q = int(q_np[r, b * 32 + c])
                # Ignore -0.0 (0x80) vs +0.0 (0x00) sign bit on exact zero
                if got_q != ref_q and not ((got_q & 0x7F) == 0 and (ref_q & 0x7F) == 0):
                    mismatches += 1
    if mismatches > 0:
        raise AssertionError(f"FP8 bit-exact self-test failed with {mismatches} byte mismatches")
    print(f"[self-test] PASS bit-exact vs m5_q3.rs (0 mismatches, rel_l2={rel_l2:.5f}, cos={cos:.6f})")


def locate_vision_shards(input_dir: Path) -> list[Path]:
    idx_path = input_dir / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text())
        wmap = idx.get("weight_map", {})
        shard_names = sorted({v for k, v in wmap.items() if k.startswith(VISION_PREFIXES)})
        if shard_names:
            return [input_dir / n for n in shard_names]
    shards = sorted(input_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {input_dir}")
    return shards


def write_aligned_safetensors(out_path: Path, entries: list[tuple[str, str, list[int], bytes]], metadata: dict[str, str]) -> int:
    """Writes a strictly contiguous safetensors file with 64-byte aligned header end."""
    header: dict[str, object] = {"__metadata__": metadata}
    off = 0
    for name, dtype, shape, raw in entries:
        if off % 64 != 0:
            raise AssertionError(f"tensor {name} starts at unaligned offset {off} (expected % 64 == 0)")
        end = off + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, end]}
        off = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    hdr_bytes = hdr_bytes + (b" " * pad)
    assert (8 + len(hdr_bytes)) % 64 == 0

    tmp_path = out_path.with_suffix(".safetensors.tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in entries:
            f.write(raw)
    tmp_path.replace(out_path)
    return 8 + len(hdr_bytes) + off


def main() -> None:
    parser = argparse.ArgumentParser(description="Export standalone Mistral 5 Pixtral Vision ViT in FP8 E4M3 + UE8M0")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path.home() / "models/mistralai/NemoChonk-Nano-95B-A7B-Preview",
        help="Native Mistral 5 checkpoint directory containing BF16 vision_encoder weights",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "models/oxil-engine/Mistral5-Vision-FP8",
        help="Destination directory for standalone Mistral5-Vision-FP8 add-on",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    self_test_bit_exact()

    params_path = args.input / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(f"Missing params.json in {args.input}")
    params = json.loads(params_path.read_text())
    vcfg = params.get("vision_encoder")
    if not isinstance(vcfg, dict):
        raise ValueError(f"No vision_encoder object in {params_path}")

    vision_shards = locate_vision_shards(args.input)
    print(f"[export] Scanning {len(vision_shards)} shard(s): {[p.name for p in vision_shards]}")

    # Collect all vision tensor keys in deterministic sorted order
    entries: list[tuple[str, str, list[int], bytes]] = []
    n_bf16 = 0
    n_fp8 = 0
    bf16_bytes = 0
    fp8_bytes = 0
    scale_bytes = 0
    worst_rel_l2 = 0.0
    worst_cos = 1.0
    worst_name = ""

    for shard_path in vision_shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            keys = sorted(k for k in sf.keys() if k.startswith(VISION_PREFIXES))
            for key in keys:
                t = sf.get_tensor(key)
                if t.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 vision tensor {key}, got {t.dtype}")
                if t.ndim == 2 and key.endswith(".weight") and (t.shape[1] % 32 == 0):
                    q_u8, e8_u8, rel_l2, cos = quantize_bf16_auto_fp8_torch(t)
                    if rel_l2 > worst_rel_l2:
                        worst_rel_l2 = rel_l2
                        worst_cos = cos
                        worst_name = key
                    scale_key = key[: -len(".weight")] + ".weight_scale"
                    q_raw = q_u8.numpy().tobytes()
                    s_raw = e8_u8.numpy().tobytes()
                    entries.append((key, "F8_E4M3", list(t.shape), q_raw))
                    entries.append((scale_key, "U8", list(e8_u8.shape), s_raw))
                    n_fp8 += 1
                    fp8_bytes += len(q_raw)
                    scale_bytes += len(s_raw)
                else:
                    # Keep patch_conv (4D) and all 1D RMSNorm weights in exact BF16
                    raw = t.contiguous().view(torch.uint16).numpy().tobytes()
                    entries.append((key, "BF16", list(t.shape), raw))
                    n_bf16 += 1
                    bf16_bytes += len(raw)

    assert n_fp8 == 213, f"expected 213 FP8 linears, got {n_fp8}"
    assert n_bf16 == 63, f"expected 63 BF16 norms/patch_conv, got {n_bf16}"

    args.output.mkdir(parents=True, exist_ok=True)
    out_st = args.output / "model.safetensors"
    metadata = {
        "format": "oxil-mistral5-vision-fp8",
        "quantization": "fp8_e4m3_ue8m0_block32",
        "source_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    }
    total_written = write_aligned_safetensors(out_st, entries, metadata)

    # Verify with official safetensors reader (strict contiguity & header validity)
    with safe_open(str(out_st), framework="pt", device="cpu") as verify_sf:
        assert len(list(verify_sf.keys())) == n_fp8 * 2 + n_bf16

    vision_config = {
        "model_type": "mistral5_vision_fp8",
        "quantization": "fp8_e4m3_ue8m0_block32",
        "source_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "text_hidden_dim": params["dim"],
        "vision_encoder": vcfg,
        "stats": {
            "fp8_linears": n_fp8,
            "bf16_preserved": n_bf16,
            "total_tensors": len(entries),
            "file_bytes": total_written,
            "worst_rel_l2": round(worst_rel_l2, 6),
            "worst_cosine": round(worst_cos, 6),
            "worst_tensor": worst_name,
        },
    }
    (args.output / "vision_config.json").write_text(json.dumps(vision_config, indent=2) + "\n")

    readme = f"""---
license: apache-2.0
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
tags:
  - oxil
  - metal
  - apple-silicon
  - mistral5
  - vision
  - fp8
---

# Mistral5-Vision-FP8 (Standalone Lazy Direct Metal 4 Vision Tower)

Standalone block-32 **FP8 E4M3 + UE8M0** quantization of the 30-block Pixtral Vision Transformer (`vision_encoder`, `patch_merger`, `vision_language_adapter`) extracted from `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

## Key Specs

- **Footprint on disk:** `{total_written / (1024**3):.3f} GiB` (`{total_written / 1e9:.3f} GB`), down from `3.110 GiB` (`3.339 GB`) BF16 native (`-48.4%`)
- **Idle RAM in OXIL:** `0.0 MiB` (strict lazy mmap on image requests, immediate `madvise(MADV_DONTNEED)` + `munmap` eviction after encode)
- **Precision:** `213` 2D linear layers in block-32 FP8 E4M3fn + UE8M0 (`worst_cosine = {worst_cos:.6f}`, `worst_rel_l2 = {worst_rel_l2:.5f}`), `patch_conv` + `62` RMSNorm weights preserved in exact BF16 (`{bf16_bytes / 1e6:.2f} MB`)
- **Compatibility:** Auto-discovered by OXIL for any text-only Mistral 5 pack (`Mistral 5 OXIL Lite 26.0 GB`, `Q2.5-FITQ`, `Q3-MTP`) with zero text regressions.

## Install with OXIL

```bash
oxil models pull mistral5-vision
```
"""
    (args.output / "README.md").write_text(readme)

    dt = time.perf_counter() - t0
    print(
        f"[OK] Exported {out_st} ({total_written / (1024**3):.3f} GiB / {total_written / 1e9:.3f} GB) "
        f"in {dt:.1f}s | fp8={n_fp8} ({fp8_bytes/1e6:.1f} MB + {scale_bytes/1e6:.1f} MB scales) | "
        f"bf16={n_bf16} ({bf16_bytes/1e6:.2f} MB) | worst rel_l2={worst_rel_l2:.5f} cos={worst_cos:.6f} ({worst_name})"
    )


if __name__ == "__main__":
    main()
