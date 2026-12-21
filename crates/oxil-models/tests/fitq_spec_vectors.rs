//! FITQ v1.0 Section 6.8 test vectors, all-zero invariant, pad-bit checks, and kernel repack tests.

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use oxil_models::fitq::code::TRELLIS_TILE_VALUES;
use oxil_models::fitq::sha256::Sha256;
use oxil_models::fitq::{
    TrellisCode, check_ring_pad_bits, decode_ring, decode_tile, f16_to_f32, q_to_rotated_weight,
    repack_tile_words, tile_word_order, unpack_signs, unrepack_tile_words,
};

struct SpecVector {
    code: TrellisCode,
    n_vals: usize,
    unit_bits: Option<u32>,
    srow_bits: Option<u16>,
    words: Vec<u32>,
    q_prefix: Vec<u8>,
    sum: u64,
    check: u32,
    w_bits: Option<[u32; 8]>,
}

fn parse_spec_vectors(raw: &str) -> Result<Vec<SpecVector>, Box<dyn Error>> {
    let mut out: Vec<SpecVector> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((key, rest)) = trimmed.split_once(' ') else {
            continue;
        };
        let rest = rest.trim();
        if key == "code" {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            let code = TrellisCode::from_str_name(parts[0])
                .ok_or_else(|| format!("unknown code {}", parts[0]))?;
            let n_vals = if parts.len() >= 3 && parts[1] == "ring" {
                parts[2].parse::<usize>()?
            } else {
                256
            };
            out.push(SpecVector {
                code,
                n_vals,
                unit_bits: None,
                srow_bits: None,
                words: Vec::new(),
                q_prefix: Vec::new(),
                sum: 0,
                check: 0,
                w_bits: None,
            });
            continue;
        }
        let cur = out.last_mut().ok_or("vector field before code header")?;
        match key {
            "unit" => {
                let hex = rest.strip_prefix("f32:").ok_or("expected f32:<hex> unit")?;
                cur.unit_bits = Some(u32::from_str_radix(hex, 16)?);
            }
            "srow" => {
                cur.srow_bits = Some(u16::from_str_radix(rest, 16)?);
            }
            "words" => {
                for tok in rest.split_whitespace() {
                    cur.words.push(u32::from_str_radix(tok, 16)?);
                }
            }
            "q[0:64]" | "q[0:32]" => {
                for tok in rest.split_whitespace() {
                    cur.q_prefix.push(tok.parse::<u8>()?);
                }
            }
            "sum" => cur.sum = rest.parse::<u64>()?,
            "check" => cur.check = u32::from_str_radix(rest, 16)?,
            "w[0:8]" => {
                let vals: Vec<u32> = rest
                    .split_whitespace()
                    .map(|t| u32::from_str_radix(t, 16))
                    .collect::<Result<Vec<_>, _>>()?;
                let arr: [u32; 8] = vals
                    .try_into()
                    .map_err(|_| "expected exactly 8 w[0:8] words")?;
                cur.w_bits = Some(arr);
            }
            _ => {}
        }
    }
    Ok(out)
}

fn fixture_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fitq")
        .join(rel)
}

#[test]
fn fitq_section_6_8_all_19_official_vectors_match_bit_exact() -> Result<(), Box<dyn Error>> {
    let raw = fs::read_to_string(fixture_path("section_6_8_vectors.txt"))?;
    let vectors = parse_spec_vectors(&raw)?;
    assert_eq!(vectors.len(), 19, "FITQ §6.8 must contain 19 test vectors");

    for (idx, vec) in vectors.iter().enumerate() {
        assert!(
            check_ring_pad_bits(&vec.words, vec.n_vals, vec.code)?,
            "vector #{idx} ({} n={}) pad bits should be zero",
            vec.code.as_str(),
            vec.n_vals
        );
        let mut q = vec![0u8; vec.n_vals];
        decode_ring(&vec.words, vec.n_vals, vec.code, &mut q)?;

        assert_eq!(
            &q[..vec.q_prefix.len()],
            vec.q_prefix.as_slice(),
            "vector #{idx} ({} n={}) q prefix mismatch",
            vec.code.as_str(),
            vec.n_vals
        );
        let got_sum: u64 = q.iter().map(|&v| u64::from(v)).sum();
        assert_eq!(
            got_sum,
            vec.sum,
            "vector #{idx} ({} n={}) sum mismatch",
            vec.code.as_str(),
            vec.n_vals
        );
        let got_check: u32 = q.iter().enumerate().fold(0u32, |acc, (p, &v)| {
            let weight = u32::try_from(p + 1).unwrap_or(0);
            acc.wrapping_add(weight.wrapping_mul(u32::from(v)))
        });
        assert_eq!(
            got_check,
            vec.check,
            "vector #{idx} ({} n={}) check mismatch",
            vec.code.as_str(),
            vec.n_vals
        );

        if let (Some(u_bits), Some(sr_bits), Some(want_w)) =
            (vec.unit_bits, vec.srow_bits, vec.w_bits)
        {
            assert_eq!(
                u_bits,
                vec.code.default_unit().to_bits(),
                "default unit constant mismatch for {}",
                vec.code.as_str()
            );
            let unit = f32::from_bits(u_bits);
            let srow = f16_to_f32(sr_bits);
            let got_w: Vec<u32> = q[..8]
                .iter()
                .map(|&qv| q_to_rotated_weight(qv, vec.code, unit, srow).to_bits())
                .collect();
            assert_eq!(
                got_w.as_slice(),
                want_w.as_slice(),
                "vector #{idx} ({}) w[0:8] fp32 bit mismatch",
                vec.code.as_str()
            );
        }
    }
    Ok(())
}

#[test]
fn fitq_all_zero_tile_decodes_to_all_zero_for_all_7_codes() -> Result<(), Box<dyn Error>> {
    for code in TrellisCode::ALL {
        let words = vec![0u32; code.tile_words()];
        let mut q = [1u8; TRELLIS_TILE_VALUES];
        decode_tile(&words, code, &mut q)?;
        assert!(
            q.iter().all(|&v| v == 0),
            "{}: all-zero tile must decode to all zeros (§6.5)",
            code.as_str()
        );
    }
    Ok(())
}

#[test]
fn fitq_pad_bits_and_unused_sign_bits_are_rejected() -> Result<(), Box<dyn Error>> {
    // t2p5 ring 32: B=80, W=3, low 16 bits of word[2] are pad bits.
    let mut t2p5_32 = [0x8798_5AA5u32, 0x155B_24A3, 0x4820_0000];
    assert!(check_ring_pad_bits(&t2p5_32, 32, TrellisCode::T2p5)?);
    t2p5_32[2] |= 1;
    assert!(!check_ring_pad_bits(&t2p5_32, 32, TrellisCode::T2p5)?);

    // t3p5 ring 32: B_c=48, W_c=2, low 16 bits of word[1] are coarse pad bits.
    let mut t3p5_32 = [0x8798_5AA5u32, 0x155B_0000, 0x4820_F4C4, 0x81B3_AC98];
    assert!(check_ring_pad_bits(&t3p5_32, 32, TrellisCode::T3p5)?);
    t3p5_32[1] |= 0x8000;
    assert!(!check_ring_pad_bits(&t3p5_32, 32, TrellisCode::T3p5)?);

    // Unused high bits in sign words (§5.5) must be rejected.
    assert!(unpack_signs(&[0x0000_FFFF], 16).is_ok());
    assert!(unpack_signs(&[0x0001_0000], 16).is_err());

    // Unknown code string / word count rejected (`12` is now `T1p5`).
    assert!(TrellisCode::from_str_name("t7").is_none());
    assert_eq!(TrellisCode::from_tile_words(12), Some(TrellisCode::T1p5));
    assert!(TrellisCode::from_tile_words(14).is_none());
    Ok(())
}

#[test]
fn repack_and_unrepack_roundtrip_bit_exact_across_all_codes_and_shapes()
-> Result<(), Box<dyn Error>> {
    // Covers K % 512 == 0, partial tail groups (K % 512 != 0), and odd .fitq tile counts (K = 48).
    let shapes = [(16, 48), (16, 128), (32, 512), (32, 640), (16, 1024)];
    for code in TrellisCode::ALL {
        let order = tile_word_order(code);
        let w = code.tile_words();
        assert_eq!(order.len(), w);
        let mut seen = vec![false; w];
        for &idx in order {
            assert!(
                idx < w && !seen[idx],
                "order permutation invalid for {}",
                code.as_str()
            );
            seen[idx] = true;
        }
        for &(rows, cols) in &shapes {
            let n_words = (rows / 16) * (cols / 16) * w;
            let mut x = 0x1234_5678u32 ^ u32::try_from(w)?;
            let canonical: Vec<u32> = (0..n_words)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x
                })
                .collect();
            let repacked = repack_tile_words(&canonical, rows, cols, code)?;
            let roundtripped = unrepack_tile_words(&repacked, rows, cols, code)?;
            assert_eq!(
                roundtripped,
                canonical,
                "repack/unrepack mismatch for {} [{rows}, {cols}]",
                code.as_str()
            );
        }
    }
    Ok(())
}

#[test]
fn sha256_matches_nist_fips_180_4_vectors() {
    let empty = Sha256::new().finalize_hex();
    assert_eq!(
        empty,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let mut h = Sha256::new();
    h.update(b"abc");
    assert_eq!(
        h.finalize_hex(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let mut long = Sha256::new();
    long.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    assert_eq!(
        long.finalize_hex(),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}
