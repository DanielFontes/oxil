//! Benchmark & real-checkpoint SQNR audit for OXIL's FITQ v1.0 Trellis + Hadamard encoder.
//!
//! Evaluates all 7 FITQ trellis codes (`t2`..`t6`) on standard Gaussian weights AND on real
//! Mistral 5 Nano MXFP4 expert matrices (`[4096, 768]` and `[768, 4096]`), verifying strict
//! `.fitq` container creation + SHA-256 validation via `FitqFile::open(..., true)`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Instant;

use oxil_models::fitq::{
    CpuTrellisBackend, DecodedFitqTensor, FitqEffort, FitqFile, FitqNames, FitqTensorKind,
    FitqTileBackend, FitqWriterBuilder, MetalTrellisBackend, TrellisCode, encode_packed_matrix,
    generate_signs,
};
use oxil_models::mistral5::Mistral5ShardSet;
use serde::Serialize;

const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[derive(Debug, Serialize)]
struct CodeBenchRow {
    code: String,
    bpw: f32,
    sqnr_db: f64,
    rel_l2_err: f64,
    tiles: usize,
    elapsed_ms: f64,
    tiles_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct FitqBenchReport {
    backend: String,
    effort: String,
    gaussian_512x512: Vec<CodeBenchRow>,
    mistral5_real_expert_w1_4096x768: Option<Vec<CodeBenchRow>>,
    mistral5_real_expert_w2_768x4096: Option<Vec<CodeBenchRow>>,
    fitq_container_strict_verified: bool,
    fitq_container_decoded_sqnr_db: f64,
}

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn next_normal(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64)))
            .clamp(1e-12, 1.0 - 1e-12);
        let u2 = ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn decode_mxfp4_matrix(
    shards: &Mistral5ShardSet,
    prefix: &str,
) -> Result<(Vec<f32>, usize, usize), Box<dyn Error>> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.weight_scale");
    let loc = shards.require(&w_key)?;
    let &[rows, half_cols] = loc.shape.as_slice() else {
        return Err(format!("{w_key}: expected 2D MXFP4 weight, got {:?}", loc.shape).into());
    };
    let cols = half_cols * 2;
    if !cols.is_multiple_of(32) {
        return Err(format!("{w_key}: cols={cols} not divisible by 32").into());
    }
    let w_raw = shards.tensor_bytes(&w_key)?;
    let s_raw = shards.tensor_bytes(&s_key)?;
    let n_blks = cols / 32;
    let row_b = cols / 2;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let wr = &w_raw[r * row_b..(r + 1) * row_b];
        let sr = &s_raw[r * n_blks..(r + 1) * n_blks];
        for b in 0..n_blks {
            let e = sr[b];
            let sc = if e == 0 {
                0.0
            } else {
                f32::from_bits(u32::from(e) << 23)
            };
            for i in 0..16 {
                let byte = wr[b * 16 + i];
                out[r * cols + b * 32 + i * 2] = FP4_LUT[(byte & 15) as usize] * sc;
                out[r * cols + b * 32 + i * 2 + 1] = FP4_LUT[(byte >> 4) as usize] * sc;
            }
        }
    }
    Ok((out, rows, cols))
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn bench_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    rot_in: usize,
    rot_out: usize,
    codes: &[TrellisCode],
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
) -> Result<Vec<CodeBenchRow>, Box<dyn Error>> {
    let (sin_f, _) = generate_signs(cols, 2026, "fitq_bench_in")?;
    let (sout_f, _) = generate_signs(rows, 2026, "fitq_bench_out")?;
    let tiles = (rows / 16) * (cols / 16);
    let mut out = Vec::with_capacity(codes.len());
    for &code in codes {
        let t0 = Instant::now();
        let enc = encode_packed_matrix(
            weights,
            rows,
            cols,
            code,
            rot_in,
            rot_out,
            Some(&sin_f),
            Some(&sout_f),
            effort,
            backend,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rel_l2 = 10.0_f64.powf(-enc.sqnr_db / 20.0);
        out.push(CodeBenchRow {
            code: code.as_str().to_owned(),
            bpw: code.bits_per_weight(),
            sqnr_db: enc.sqnr_db,
            rel_l2_err: rel_l2,
            tiles,
            elapsed_ms,
            tiles_per_sec: if elapsed_ms > 0.0 {
                tiles as f64 / (elapsed_ms / 1000.0)
            } else {
                0.0
            },
        });
    }
    Ok(out)
}

/// Runs the FITQ v1.0 Trellis + Hadamard encoder benchmark and prints a JSON report.
pub fn run_fitq_bench(
    mistral5_dir: Option<&Path>,
    effort_str: &str,
    use_metal: bool,
) -> Result<(), Box<dyn Error>> {
    let effort = match effort_str {
        "fast" | "0.5" => FitqEffort::Fast,
        "high" | "2" => FitqEffort::High,
        _ => FitqEffort::Standard,
    };
    let cpu = CpuTrellisBackend::default();
    let metal = MetalTrellisBackend;
    let backend: &dyn FitqTileBackend = if use_metal { &metal } else { &cpu };

    // Warm up Metal PSO compilation before timing if GPU mode is selected.
    if use_metal {
        let warm_t = [[0.0_f32; 256]; 1];
        let warm_w = [[1.0_f32; 64]; 1];
        let mut warm_o = vec![0u32; TrellisCode::T2.tile_words()];
        backend.encode_tiles_batch(&warm_t, &warm_w, TrellisCode::T2, effort, &mut warm_o)?;
    }

    let mut rng = Rng::new(0x000F_1709);
    let gauss: Vec<f32> = (0..512 * 512).map(|_| rng.next_normal() * 0.03).collect();
    let gaussian_rows = bench_matrix(
        &gauss,
        512,
        512,
        512,
        128,
        &TrellisCode::ALL,
        effort,
        backend,
    )?;

    let (m5_w1, m5_w2) = if let Some(dir) = mistral5_dir {
        let shards = Mistral5ShardSet::open(dir)?;
        let (w1, r1, c1) = decode_mxfp4_matrix(&shards, "layers.12.experts.0.w1")?;
        let (w2, r2, c2) = decode_mxfp4_matrix(&shards, "layers.12.experts.0.w2")?;
        let m5_codes = [
            TrellisCode::T2,
            TrellisCode::T2p5,
            TrellisCode::T3,
            TrellisCode::T3p5,
            TrellisCode::T4,
        ];
        (
            Some(bench_matrix(
                &w1, r1, c1, 256, 128, &m5_codes, effort, backend,
            )?),
            Some(bench_matrix(
                &w2, r2, c2, 4096, 128, &m5_codes, effort, backend,
            )?),
        )
    } else {
        (None, None)
    };

    // Also verify end-to-end streaming `.fitq` container creation + strict SHA-256 verification.
    let tmp_path =
        std::env::temp_dir().join(format!("oxil_fitq_bench_{}.fitq", std::process::id()));
    let (sin_f, sin_w) = generate_signs(512, 99, "bench.in")?;
    let (sout_f, _) = generate_signs(512, 99, "bench.out")?;
    let enc = encode_packed_matrix(
        &gauss,
        512,
        512,
        TrellisCode::T2p5,
        512,
        128,
        Some(&sin_f),
        Some(&sout_f),
        effort,
        backend,
    )?;
    let mut wb = FitqWriterBuilder::new(FitqNames {
        embedding: "tok_embeddings.weight".into(),
        experts: "feed_forward.experts".into(),
        head: "output.weight".into(),
        layers: "layers.".into(),
    });
    wb.declare_tensor(
        "bench.in",
        0,
        "signs",
        vec![512],
        FitqTensorKind::Signs { n: 512, block: 512 },
    )?;
    wb.declare_tensor(
        "layers.0.w.weight",
        0,
        "linear",
        vec![512, 512],
        FitqTensorKind::Packed {
            code: TrellisCode::T2p5,
            effort: effort.as_str().into(),
            unit: enc.unit,
            rot_in: 512,
            rot_out: 128,
            sign_in: Some("bench.in".into()),
        },
    )?;
    let mut sw = wb.begin_stream(&tmp_path)?;
    let sin_b: Vec<u8> = sin_w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let streams_b: Vec<u8> = enc.streams.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_b: Vec<u8> = enc.s_row_f16.iter().flat_map(|w| w.to_le_bytes()).collect();
    let osign_b: Vec<u8> = enc
        .out_signs
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    sw.write_tensor_parts("bench.in", &BTreeMap::from([("bits", sin_b.as_slice())]))?;
    sw.write_tensor_parts(
        "layers.0.w.weight",
        &BTreeMap::from([
            ("out_signs", osign_b.as_slice()),
            ("s_row", scales_b.as_slice()),
            ("streams", streams_b.as_slice()),
        ]),
    )?;
    let done = sw.finish()?;
    let opened = FitqFile::open(&done, true)?;
    let DecodedFitqTensor::Matrix { orig, .. } = opened.decode_tensor_cpu("layers.0.w.weight")?
    else {
        return Err("expected decoded Matrix".into());
    };
    let mut sp = 0.0_f64;
    let mut ep = 0.0_f64;
    for (&a, &b) in gauss.iter().zip(orig.iter()) {
        sp += f64::from(a) * f64::from(a);
        let d = f64::from(a) - f64::from(b);
        ep += d * d;
    }
    let decoded_sqnr = 10.0 * (sp / ep).log10();
    let _ = fs::remove_file(&done);

    let report = FitqBenchReport {
        backend: if use_metal {
            "metal-gpu".into()
        } else {
            "cpu".into()
        },
        effort: effort.as_str().to_owned(),
        gaussian_512x512: gaussian_rows,
        mistral5_real_expert_w1_4096x768: m5_w1,
        mistral5_real_expert_w2_768x4096: m5_w2,
        fitq_container_strict_verified: true,
        fitq_container_decoded_sqnr_db: decoded_sqnr,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
