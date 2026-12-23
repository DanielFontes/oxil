use super::*;

const LAYOUT: ShardLayout = ShardLayout {
    index_names: &["model.safetensors.index.json"],
    prefer_single: true,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("oxil-st-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    /// Writes a shard holding one `U8` tensor `name` with the given offsets and payload.
    fn shard(
        &self,
        file: &str,
        name: &str,
        offsets: [u64; 2],
        payload: &[u8],
    ) -> std::io::Result<PathBuf> {
        let header = format!(
            r#"{{"{name}":{{"dtype":"U8","shape":[{}],"data_offsets":{offsets:?}}}}}"#,
            payload.len()
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(payload);
        let path = self.0.join(file);
        fs::write(&path, bytes)?;
        Ok(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn rejects(bytes: &[u8], needle: &str) -> bool {
    matches!(parse_header(bytes, Path::new("x")), Err(e) if e.to_string().contains(needle))
}

#[test]
fn resolves_multi_shard_index() -> TestResult {
    let dir = TempDir::new("index")?;
    dir.shard("b.safetensors", "beta", [0, 2], &[3, 4])?;
    dir.shard("a.safetensors", "alpha", [0, 2], &[1, 2])?;
    dir.shard("stray.safetensors", "stray", [0, 1], &[9])?;
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"beta":"b.safetensors","alpha":"a.safetensors"}}"#,
    )?;
    let cat = SafetensorsCatalog::open(&dir.0, LAYOUT)?;
    assert_eq!(cat.shard_paths.len(), 2);
    assert_eq!(cat.get("beta").map(|(i, _)| i), Some(1));
    assert_eq!(cat.shards[0].tensor_bytes("alpha")?, [1, 2]);
    assert!(cat.get("stray").is_none());
    Ok(())
}

#[test]
fn loads_single_file_and_falls_back_to_sorted_discovery() -> TestResult {
    let dir = TempDir::new("single")?;
    dir.shard("z.safetensors", "zed", [0, 1], &[7])?;
    dir.shard("model.safetensors", "one", [0, 1], &[5])?;
    let single = SafetensorsCatalog::open(&dir.0, LAYOUT)?;
    assert_eq!(single.tensors().count(), 1);
    assert_eq!(single.shards[0].tensor_bytes("one")?, [5]);
    let every = ShardLayout {
        prefer_single: false,
        ..LAYOUT
    };
    let all = SafetensorsCatalog::open(&dir.0, every)?;
    assert_eq!(all.get("zed").map(|(i, _)| i), Some(1));
    Ok(())
}

#[test]
fn rejects_truncated_file() -> TestResult {
    let dir = TempDir::new("trunc")?;
    let bytes = fs::read(dir.shard("model.safetensors", "t", [0, 4], &[0; 4])?)?;
    assert!(rejects(&bytes[..4], "too short"));
    assert!(rejects(&bytes[..20], "past end of file"));
    assert!(rejects(&bytes[..bytes.len() - 1], "out of bounds"));
    Ok(())
}

#[test]
fn rejects_absurd_header_length() {
    for len in [0, MAX_SAFETENSORS_HEADER_BYTES + 1, u64::MAX - 3, u64::MAX] {
        assert!(rejects(&len.to_le_bytes(), "invalid safetensors header"));
    }
}

#[test]
fn rejects_bad_data_offsets() -> TestResult {
    let dir = TempDir::new("offsets")?;
    for (offsets, needle) in [
        ([0, 9], "out of bounds"),
        ([u64::MAX, u64::MAX], "out of bounds"),
        ([3, 1], "inverted"),
    ] {
        let path = dir.shard("model.safetensors", "t", offsets, &[0; 4])?;
        assert!(rejects(&fs::read(path)?, needle), "{offsets:?}");
    }
    Ok(())
}

#[test]
fn rejects_unsafe_weight_map() -> TestResult {
    let dir = TempDir::new("unsafe")?;
    let index = dir.0.join("index.json");
    for bad in [
        "../evil.safetensors",
        "/etc/passwd",
        "sub/a.safetensors",
        "",
    ] {
        fs::write(&index, format!(r#"{{"weight_map":{{"t":"{bad}"}}}}"#))?;
        let result = read_weight_map(&index);
        assert!(matches!(result, Err(ModelError::InvalidShape(_))), "{bad}");
    }
    Ok(())
}

#[test]
fn filter_shards_remaps_densely() {
    let mut paths = vec!["a", "vision", "b"];
    assert_eq!(filter_shards(&mut paths, |i| i != 1), [0, 0, 1]);
    assert_eq!(paths, ["a", "b"]);
}
