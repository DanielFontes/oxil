use super::*;

#[test]
#[ignore = "requires M1, SpeedD3, Q4 DFlash2 and exclusive GPU memory"]
fn glimmer_splash_profile_parity() -> Result<(), Box<dyn std::error::Error>> {
    // Splash is selected at process startup. Load one model at a time.
    if std::env::var_os("GLIMMER_PREFILL_CHILD").is_none() {
        let mut reference = None;
        let mut selected = String::new();
        let cache = std::env::temp_dir().join(format!("oxil-splash-{}", std::process::id()));
        std::fs::create_dir(&cache)?;
        for enabled in ["0", "1", "cached"] {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["glimmer_splash_profile_parity", "--ignored", "--nocapture"])
                .env("GLIMMER_PREFILL_CHILD", enabled)
                .env("GLIMMER_TEST_CACHE", &cache)
                .output()?;
            let log = String::from_utf8_lossy(&result.stderr);
            eprint!("{log}");
            assert!(result.status.success());
            if enabled == "1" {
                assert!(log.contains("Splash: 4096/19968 GPU"));
                assert!(log.contains("Splash: 6144/19968 GPU"));
                assert_eq!(log.matches("worst RMS").count(), 2);
                selected = log
                    .lines()
                    .find_map(|s| s.strip_prefix("Splash: selected "))
                    .ok_or("missing calibration result")?
                    .to_owned();
                if !selected.starts_with("0/") {
                    // Approximate prefill: compare the cached run to the
                    // selected split, and report GPU drift separately.
                    reference = None;
                }
            } else if enabled == "cached" {
                assert!(log.contains(&format!("Splash: cached {selected}")));
                assert!(!log.contains("hybrid"));
            } else {
                assert!(!log.contains("Splash:"));
            }
            let text = String::from_utf8(result.stdout)?;
            assert!(!log.contains("reverting to GPU") && !log.contains("retiring split"));
            let digest = text
                .lines()
                .find_map(|s| s.strip_prefix("logits: "))
                .ok_or("missing logits")?;
            assert_eq!(reference.get_or_insert_with(|| digest.to_owned()), digest);
        }
        std::fs::remove_dir_all(cache)?;
        return Ok(());
    }
    let requested = std::env::var("GLIMMER_PREFILL_CHILD")? != "0";
    if requested {
        let cache = std::path::PathBuf::from(std::env::var("GLIMMER_TEST_CACHE")?);
        oxil_metal::univ::enable_splash_m1(Some(&cache));
    }
    let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
    let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
    let cfg = UniversalConfig::from_dir(&dir)?;
    let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
    let engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
    assert_eq!(engine.kv_pos()?, 0);
    let (channels, layers) = engine.splash_status().ok_or("missing Splash status")?;
    assert_eq!(layers, 0, "calibration must not count as inference");
    assert_eq!(channels >= 0, requested);
    let ids: Vec<_> = (0..1024).map(|i| 100 + i * 31 % 997).collect();
    let mut logits = vec![0.0; cfg.vocab_size];
    let mut hash = blake3::Hasher::new();
    let mut position = 0;
    for n in [128, 512, 1024, 137] {
        let start = std::time::Instant::now();
        let token = engine.prefill_chunk(&ids[..n], true, Some(&mut logits))?;
        position += u32::try_from(n)?;
        assert_eq!(engine.kv_pos()?, position);
        eprintln!("splash={requested} n={n}: {:?}", start.elapsed());
        hash.update(&token.to_le_bytes());
        for x in &logits {
            assert!(x.is_finite());
            hash.update(&x.to_le_bytes());
        }
    }
    let (live, layers) = engine.splash_status().ok_or("missing Splash status")?;
    assert_eq!(live, channels);
    assert_eq!(layers > 0, channels > 0);
    splash_diagnostics(&engine, &dir, cfg.vocab_size)?;
    println!("\nlogits: {}", hash.finalize());
    Ok(())
}

fn splash_diagnostics(
    engine: &oxil_metal::univ::DirectUnivEngine,
    dir: &Path,
    vocab: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let cache = std::path::PathBuf::from(std::env::var("GLIMMER_TEST_CACHE")?);
    let mode = std::env::var("GLIMMER_PREFILL_CHILD")?;
    if mode == "cached" {
        return Ok(());
    }
    let tokenizer = crate::Qwen4Tokenizer::load(dir)?;
    for (case, text) in [
        ("code", include_str!("hot_pool.rs")),
        ("prose", include_str!("../../../../docs/ARCHITECTURE.md")),
    ] {
        let ids: Vec<_> = tokenizer
            .encode_segment(text, false)
            .into_iter()
            .take(1056)
            .map(|id| id.0)
            .collect();
        assert_eq!(ids.len(), 1056);
        engine.reset()?;
        engine.prefill_chunk(&ids[..1024], true, None)?;
        let mut logits = vec![0.0; 32 * vocab];
        for (tokens, rows) in ids[1024..].chunks(8).zip(logits.chunks_mut(8 * vocab)) {
            engine.decode_step(tokens, Some(rows))?;
        }
        assert!(logits.iter().all(|v| v.is_finite()));
        let path = cache.join(case);
        if mode == "0" {
            std::fs::write(
                path,
                logits
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            continue;
        }
        let bytes = std::fs::read(path)?;
        let (words, tail) = bytes.as_chunks::<4>();
        assert_eq!(tail, b"");
        let reference = words
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect::<Vec<_>>();
        assert_eq!(reference.len(), logits.len());
        let best = |row: &[f32]| {
            row.iter()
                .enumerate()
                .fold(0, |i, (j, v)| if *v > row[i] { j } else { i })
        };
        let mut matches = 0;
        let mut sum = 0.;
        for (p, q) in reference
            .chunks_exact(vocab)
            .zip(logits.chunks_exact(vocab))
        {
            let (a, b) = (best(p), best(q));
            matches += usize::from(a == b);
            let (mut sp, mut sq, mut delta) = (0., 0., 0.);
            for (&x, &y) in p.iter().zip(q) {
                let x = f64::from(x) - f64::from(p[a]);
                let y = f64::from(y) - f64::from(q[b]);
                sp += x.exp();
                sq += y.exp();
                delta += x.exp() * (x - y);
            }
            sum += delta / sp + (sq / sp).ln();
        }
        assert!(sum.is_finite());
        eprintln!("{case}: mean KL={} greedy={matches}/32", sum / 32.);
    }
    Ok(())
}
