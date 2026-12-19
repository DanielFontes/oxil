use super::*;
use crate::chat_template::ChatRole;

#[test]
fn fast_path_noop_for_text_and_image_messages() {
    let msg = ChatMessage::text(ChatRole::User, "hello");
    assert!(!has_audio_or_video(std::slice::from_ref(&msg)));
    let res = enrich_media_messages(vec![msg], AudioEnrichOptions::qwen4(true));
    assert!(res.is_ok());
}

#[test]
fn blocks_local_audio_path_when_policy_disallows_it() {
    let msg = ChatMessage {
        role: ChatRole::User,
        content: String::new(),
        parts: vec![ContentPart::Media(MediaInput {
            kind: MediaKind::Audio,
            source: "/etc/hosts".to_owned(),
        })],
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    let err = enrich_media_messages(vec![msg], AudioEnrichOptions::qwen4(false));
    assert!(err.is_err());
}

#[test]
fn analyzes_synthetic_video_with_audio_across_all_three_modes() {
    let Ok(ffmpeg) = find_tool("ffmpeg") else {
        return;
    };
    let Ok(tmp) = TempDirGuard::new("oxil-vid-aud-test") else {
        return;
    };
    let mp4 = tmp.path.join("sample.mp4");
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&mp4)
        .status();
    if !status.is_ok_and(|s| s.success() && mp4.is_file()) {
        return;
    }

    let mk_msg = || ChatMessage {
        role: ChatRole::User,
        content: String::new(),
        parts: vec![
            ContentPart::Media(MediaInput {
                kind: MediaKind::Video,
                source: mp4.display().to_string(),
            }),
            ContentPart::Text("Describe both video and audio.".to_owned()),
        ],
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };

    // 1. Qwen4 mode: preserves MediaKind::Video AND appends Audio track text!
    let q = enrich_media_messages(vec![mk_msg()], AudioEnrichOptions::qwen4(true));
    assert!(q.is_ok(), "qwen4 video+audio failed: {q:?}");
    if let Ok(msgs) = q {
        let has_vid = msgs[0]
            .parts
            .iter()
            .any(|p| matches!(p, ContentPart::Media(m) if m.kind == MediaKind::Video));
        let has_aud = msgs[0]
            .parts
            .iter()
            .any(|p| matches!(p, ContentPart::Text(t) if t.contains("[Audio track")));
        assert!(has_vid && has_aud);
    }

    // 2. Mistral 5 Vision mode: expands Video into Image keyframes + Audio track!
    let m5 = enrich_media_messages(vec![mk_msg()], AudioEnrichOptions::mistral5(true, true));
    assert!(m5.is_ok(), "mistral5 video+audio failed: {m5:?}");
    if let Ok(msgs) = m5 {
        let img_count = msgs[0]
            .parts
            .iter()
            .filter(|p| matches!(p, ContentPart::Media(m) if m.kind == MediaKind::Image))
            .count();
        let has_aud = msgs[0]
            .parts
            .iter()
            .any(|p| matches!(p, ContentPart::Text(t) if t.contains("[Audio track")));
        assert!(img_count >= 1 && has_aud);
    }

    // 3. Text-only (Universal / Glimmer) mode: collapses into plain text metadata + audio!
    let txt = enrich_media_messages(vec![mk_msg()], AudioEnrichOptions::text_only(true));
    assert!(txt.is_ok(), "text-only video+audio failed: {txt:?}");
    if let Ok(msgs) = txt {
        assert_eq!(msgs[0].parts.len(), 0);
        assert!(msgs[0].content.contains("[Video attachment"));
        assert!(msgs[0].content.contains("[Audio track"));
    }
}
