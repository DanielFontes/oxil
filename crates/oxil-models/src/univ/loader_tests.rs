use super::*;

#[test]
#[ignore = "experimental M1 ANE comparison, requires exclusive GPU memory"]
fn glimmer_compare_ane() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
    let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
    let cfg = UniversalConfig::from_dir(&dir)?;
    let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
    let mut engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
    let tokenizer = crate::Qwen4Tokenizer::load(&dir)?;
    let encode = |text| {
        tokenizer
            .encode_segment(text, false)
            .iter()
            .take(512)
            .map(|id| id.0)
            .collect::<Vec<_>>()
    };
    let mut passed = true;
    for (case, tokens) in [
        ("code", encode(include_str!("hot_pool.rs"))),
        (
            "prose",
            encode(include_str!("../../../../docs/ARCHITECTURE.md")),
        ),
        ("synthetic", (0..512).map(|i| 100 + i * 31 % 997).collect()),
    ] {
        eprintln!("ANE case: {case}");
        passed &= engine.compare_ane_prefill(&tokens)?;
        assert_eq!(engine.kv_pos()?, 0);
    }
    assert!(passed, "ANE prefill rejected: KL or greedy drift");
    Ok(())
}

#[test]
#[ignore = "requires local Glimmer weights and exclusive GPU memory"]
fn glimmer_prefill_vector_parity() -> Result<(), Box<dyn std::error::Error>> {
    check_prefill("glimmer_prefill_vector_parity", false)
}

#[test]
#[ignore = "requires M1, SpeedD3, Q4 DFlash2 and exclusive GPU memory"]
fn glimmer_splash_profile_parity() -> Result<(), Box<dyn std::error::Error>> {
    check_prefill("glimmer_splash_profile_parity", true)
}

fn check_prefill(filter: &str, splash: bool) -> Result<(), Box<dyn std::error::Error>> {
    // The Metal dispatch switches are latched at process startup. Run each
    // variant in isolation so only one copy of the model is ever resident.
    if std::env::var_os("GLIMMER_PREFILL_CHILD").is_none() {
        let mut reference = None;
        let mut selected = String::new();
        let cache = std::env::temp_dir().join(format!("oxil-splash-{}", std::process::id()));
        if splash {
            std::fs::create_dir(&cache)?;
        }
        for enabled in ["0", "1"].into_iter().chain(splash.then_some("cached")) {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args([filter, "--ignored", "--nocapture"])
                .env("GLIMMER_PREFILL_CHILD", enabled)
                .env("GLIMMER_TEST_CACHE", &cache)
                .env("OXIL_UNIV_GLIMMER_OPTS", "1")
                .env("OXIL_UNIV_PREFILL_VEC", if splash { "1" } else { enabled })
                .output()?;
            let log = String::from_utf8_lossy(&result.stderr);
            eprint!("{log}");
            assert!(result.status.success());
            if splash && enabled == "1" {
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
        if splash {
            std::fs::remove_dir_all(cache)?;
        }
        return Ok(());
    }
    if splash && std::env::var("GLIMMER_PREFILL_CHILD")? != "0" {
        let cache = std::path::PathBuf::from(std::env::var("GLIMMER_TEST_CACHE")?);
        oxil_metal::univ::enable_splash_m1(Some(&cache));
    }
    let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
    let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
    let cfg = UniversalConfig::from_dir(&dir)?;
    let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
    let engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
    assert_eq!(engine.kv_pos()?, 0);
    let ids: Vec<_> = (0..1024).map(|i| 100 + i * 31 % 997).collect();
    let mut logits = vec![0.0; cfg.vocab_size];
    let mut hash = blake3::Hasher::new();
    let mut position = 0;
    for n in [128, 512, 1024, 137] {
        let start = std::time::Instant::now();
        let token = engine.prefill_chunk(&ids[..n], true, Some(&mut logits))?;
        position += u32::try_from(n)?;
        assert_eq!(engine.kv_pos()?, position);
        eprintln!(
            "vec={} n={n}: {:?}",
            std::env::var("OXIL_UNIV_PREFILL_VEC")?,
            start.elapsed()
        );
        hash.update(&token.to_le_bytes());
        for x in &logits {
            assert!(x.is_finite());
            hash.update(&x.to_le_bytes());
        }
    }
    if splash {
        splash_diagnostics(&engine, &dir, cfg.vocab_size)?;
    }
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

#[test]
#[ignore = "requires local Glimmer weights and exclusive GPU memory"]
fn glimmer_prefix_and_branch_parity() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
    let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
    let cfg = UniversalConfig::from_dir(&dir)?;
    let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
    let engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
    let prefix: Vec<_> = (0..1024).map(|i| 100 + i % 31).collect();
    // The second branch crosses a 32-key page boundary at depth 3.
    engine.prefill_chunk(&prefix, true, None)?;
    engine.prefill_chunk(&prefix[..29], true, None)?;
    let mut tree = vec![0.0; 8 * cfg.vocab_size];
    let mut chain = tree.clone();
    let ids = [12, 14, 16, 18, 20, 22, 24, 26];
    engine.decode_tree_step(&ids, &[-1, 0, 1, 2, 0, 4, 5, 6], Some(&mut tree))?;
    engine.reset()?;
    engine.prefill_chunk(&prefix, true, None)?;
    engine.prefill_chunk(&prefix[..29], true, None)?;
    engine.decode_step(&[12, 20, 22, 24, 26, 14, 16, 18], Some(&mut chain))?;
    let v = cfg.vocab_size;
    assert!(tree.iter().chain(&chain).all(|x| x.is_finite()));
    for (i, j) in [(0, 0), (4, 1), (5, 2), (6, 3), (7, 4)] {
        assert!(
            tree[i * v..(i + 1) * v] == chain[j * v..(j + 1) * v],
            "branch row {i}"
        );
    }
    Ok(())
}

#[test]
fn loads_local_speedd3_mixed_weights_if_present() -> Result<(), ModelError> {
    let Some(home) = std::env::var_os("HOME") else {
        return Ok(());
    };
    let dir = std::path::PathBuf::from(home)
        .join("models/Muse-Glimmer-1.5-30B-Uncensored-SpeedD3-Balanced-VL-MLX");
    if dir.is_dir() {
        let desc = build_univ_init_desc(&dir, &UniversalConfig::from_dir(&dir)?, None, 1)?;
        assert_eq!(desc.layers.len(), 52);
        assert_eq!((desc.embed_tokens.bits, desc.lm_head.bits), (6, 6));
        assert_ne!(
            (desc.embed_tokens.w_shard, desc.embed_tokens.w_off),
            (desc.lm_head.w_shard, desc.lm_head.w_off)
        );
        assert!(
            desc.layers
                .iter()
                .all(|l| l.k_proj.bits == 8 && l.v_proj.bits == 8)
        );
        assert!(desc.layers.iter().any(|l| l.gate_proj.bits == 4));
        assert_eq!(desc.shard_paths.len(), 4);
    }
    Ok(())
}

#[test]
fn resolves_nested_text_prefix_and_preserves_existing_precedence() -> Result<(), ModelError> {
    let keys = [
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
    ];
    let resolve = |names: &[&str]| text_prefix(|key| names.contains(&key));
    assert_eq!(resolve(&keys)?, "language_model.model");
    assert_eq!(resolve(&keys[1..])?, "model");
    assert_eq!(resolve(&keys[2..])?, "model.language_model");
    assert!(matches!(
        resolve(&["model.vision_tower.embed_tokens.weight"]),
        Err(ModelError::MissingWeight(_))
    ));
    Ok(())
}

#[test]
fn builds_univ_init_desc_for_local_glimmer_dflash_and_qwen3_if_present() -> Result<(), ModelError> {
    let Ok(home) = std::env::var("HOME") else {
        return Ok(());
    };
    let glimmer =
        std::path::PathBuf::from(&home).join("models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
    let dflash = std::path::PathBuf::from(&home)
        .join("models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
    if glimmer.is_dir() && dflash.is_dir() {
        let cfg = UniversalConfig::from_dir(&glimmer)?;
        let desc = build_univ_init_desc(&glimmer, &cfg, Some(&dflash), 1)?;
        assert_eq!(desc.num_layers, 52);
        assert_eq!(desc.hidden_size, 6656);
        assert_eq!(desc.intermediate_size, 19968);
        assert_eq!(desc.num_heads, 32);
        assert_eq!(desc.num_kv_heads, 2);
        assert!(desc.dflash.enabled);
        assert_eq!(desc.dflash.num_layers, 5);
        assert_eq!(desc.dflash.selector_rank, 256);
        assert!(desc.dflash.selector_hidden_proj.present);
        assert!(desc.dflash.selector_pred_cb.present);
        assert!(desc.dflash.selector_succ_cb.present);
        assert!(desc.layers[0].attn_gate_proj.present);
        assert!(desc.layers[0].is_sliding && desc.layers[0].has_rope);
        assert!(!desc.layers[3].is_sliding && !desc.layers[3].has_rope);
        // Vision-only shard 4 (3.5 GB) must be pruned so only 3 text + 1 draft shard remain.
        assert_eq!(desc.shard_paths.len(), 4);
    }
    let qwen3 = std::path::PathBuf::from(&home).join("models/mlx-community/Qwen3-4B-4bit");
    if qwen3.is_dir() {
        let cfg = UniversalConfig::from_dir(&qwen3)?;
        let desc = build_univ_init_desc(&qwen3, &cfg, None, 1)?;
        assert_eq!(desc.num_layers, 36);
        assert_eq!(desc.qk_norm_mode, 2);
        assert!(desc.layers[0].q_norm.present && desc.layers[0].k_norm.present);
    }
    Ok(())
}
