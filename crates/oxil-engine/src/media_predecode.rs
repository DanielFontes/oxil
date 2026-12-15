//! Off-worker async CPU media preprocessing (image decode/resize + `ffmpeg` video extraction).
//!
//! Runs on Tokio's blocking pool under a bounded semaphore BEFORE enqueueing onto the dedicated
//! Metal inference worker so active GPU token generation never stalls behind CPU media decode.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use oxil_models::{
    ChatMessage, MediaConfig, ModelError, ProcessedMedia, VisionConfig, collect_message_media,
    media_input_key, preprocess_media,
};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::types::{EngineError, RequestId};

/// Pre-decodes any cache-miss images/videos on Tokio's blocking thread pool before Metal dispatch.
///
/// Pure-text requests and Turn-2+ requests whose visuals are already resident in `MediaCache`
/// return immediately (`0 ms`, zero blocking tasks spawned).
pub(crate) async fn predecode_uncached_media(
    req_id: RequestId,
    messages: &[ChatMessage],
    vision_cfg: Option<&VisionConfig>,
    media_cfg: &MediaConfig,
    cached_keys: &Arc<Mutex<HashSet<[u8; 32]>>>,
    media_sem: &Arc<Semaphore>,
    cancel: &CancellationToken,
) -> Result<HashMap<[u8; 32], ProcessedMedia>, EngineError> {
    let media_list = collect_message_media(messages);
    if media_list.is_empty() {
        return Ok(HashMap::new());
    }
    let vcfg = vision_cfg.cloned().ok_or_else(|| {
        EngineError::InvalidRequest(
            "vision is disabled (--vision off) or this checkpoint has no vision_tower weights"
                .into(),
        )
    })?;

    let mut uncached = Vec::new();
    let mut queued_keys = HashSet::new();
    {
        let guard = cached_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for item in media_list {
            let key = media_input_key(&item);
            if !guard.contains(&key) && queued_keys.insert(key) {
                uncached.push((key, item));
            }
        }
    }
    if uncached.is_empty() {
        return Ok(HashMap::new());
    }

    let mut decoded = HashMap::with_capacity(uncached.len());
    let mc = *media_cfg;
    for (key, item) in uncached {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled(req_id));
        }
        let permit = Arc::clone(media_sem)
            .acquire_owned()
            .await
            .map_err(|_| EngineError::Cancelled(req_id))?;
        if cancel.is_cancelled() {
            drop(permit);
            return Err(EngineError::Cancelled(req_id));
        }
        let vc = vcfg.clone();
        let res = tokio::task::spawn_blocking(move || preprocess_media(&item, &vc, &mc))
            .await
            .map_err(|e| {
                EngineError::Model(ModelError::InvalidShape(format!("media join: {e}")))
            })?;
        drop(permit);
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled(req_id));
        }
        decoded.insert(key, res?);
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_models::{ChatRole, ContentPart, MediaInput, MediaKind};

    #[tokio::test]
    async fn predecode_skips_text_only_and_cached_visual_keys() -> Result<(), EngineError> {
        let cached = Arc::new(Mutex::new(HashSet::new()));
        let sem = Arc::new(Semaphore::new(2));
        let cancel = CancellationToken::new();
        let mcfg = MediaConfig::default();

        // Pure-text request bypasses vision check and spawns nothing.
        let text_msgs = vec![ChatMessage::text(ChatRole::User, "hello")];
        let out = predecode_uncached_media(
            RequestId(1),
            &text_msgs,
            None,
            &mcfg,
            &cached,
            &sem,
            &cancel,
        )
        .await?;
        assert!(out.is_empty());

        // Multimodal request against non-vision model fails fast before decoding.
        let img = MediaInput {
            kind: MediaKind::Image,
            source: "data:image/png;base64,AAAA".into(),
        };
        let mm_msgs = vec![ChatMessage::multimodal(
            ChatRole::User,
            vec![ContentPart::Media(img.clone())],
        )];
        let err =
            predecode_uncached_media(RequestId(2), &mm_msgs, None, &mcfg, &cached, &sem, &cancel)
                .await;
        assert!(matches!(err, Err(EngineError::InvalidRequest(_))));

        // Cached visual key returns empty predecoded map without touching disk or ffmpeg.
        let key = media_input_key(&img);
        cached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key);
        let vcfg: VisionConfig = serde_json::from_str("{}")
            .map_err(|e| EngineError::Model(ModelError::InvalidShape(e.to_string())))?;
        let out2 = predecode_uncached_media(
            RequestId(3),
            &mm_msgs,
            Some(&vcfg),
            &mcfg,
            &cached,
            &sem,
            &cancel,
        )
        .await?;
        assert!(out2.is_empty());
        Ok(())
    }

    #[test]
    fn local_media_key_changes_when_file_content_is_overwritten() -> Result<(), std::io::Error> {
        let path = std::env::temp_dir().join(format!("oxil-key-test-{}.bin", std::process::id()));
        std::fs::write(&path, b"first-version")?;
        let input = MediaInput {
            kind: MediaKind::Image,
            source: path.to_string_lossy().into_owned(),
        };
        let k1 = media_input_key(&input);
        std::fs::write(&path, b"second-longer-version")?;
        let k2 = media_input_key(&input);
        let _ = std::fs::remove_file(&path);
        assert_ne!(k1, k2);
        Ok(())
    }

    #[test]
    fn non_loopback_policy_rejects_local_media_paths() -> Result<(), std::io::Error> {
        let path = std::env::temp_dir().join(format!("oxil-sec-test-{}.png", std::process::id()));
        std::fs::write(&path, b"not-a-png")?;
        let input = MediaInput {
            kind: MediaKind::Image,
            source: path.to_string_lossy().into_owned(),
        };
        let vcfg: VisionConfig = serde_json::from_str("{}").unwrap_or_else(|_| unreachable!());
        let mcfg = MediaConfig {
            allow_local_paths: false,
            ..MediaConfig::default()
        };
        let err = preprocess_media(&input, &vcfg, &mcfg).err();
        let _ = std::fs::remove_file(&path);
        assert!(
            err.is_some_and(|e| e.to_string().contains("--allow-local-media")),
            "expected local-media security rejection"
        );
        Ok(())
    }
}
