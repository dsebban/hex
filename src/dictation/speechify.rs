//! Labs › English dictation with Speechify: an English dictation's text comes
//! from Speechify's Homer dictation model instead of the local model.
//!
//! The local model always transcribes first, so Hex knows what was said in
//! which language. When the dictation is English (asked for English, heard as
//! English, or a Hebrew dictation that came back in Latin letters only), the
//! clip goes to Speechify's dictation WebSocket in one burst, and its finished
//! text replaces the local one. Hebrew and every other language stay local,
//! since Homer transcribes English only. Without a key, on any failure, or for
//! a clip over Speechify's five-minute limit, the local text is kept.
//!
//! The key is never saved in settings: Hex reads `$SPEECHIFY_API_KEY`, then the
//! owner-only file [`KEY_FILE`] in Hex's application support folder.
//! Speechify bills per second of audio received and stores nothing.

use super::hebrew_pair::{HEBREW, is_latin_only};

/// The key file in Hex's application support folder.
pub(crate) const KEY_FILE: &str = "speechify-api-key";

/// Speechify's dictation WebSocket, with 16 kHz 16-bit mono PCM in.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const URL: &str =
    "wss://api.speechify.ai/v1/audio/dictation/ws?model=homer-1.0&input_format=pcm_16000";

/// Speechify's longest dictation: five minutes of 16 kHz audio.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const MAX_SAMPLES: usize = 5 * 60 * 16_000;

/// Whether this dictation's text should come from Speechify: it was asked
/// for or heard as English, or asked for Hebrew and came back with Latin
/// letters and no Hebrew ones. Empty text (nothing heard) never goes.
pub(crate) fn wants(language: &str, heard: Option<&str>, text: &str) -> bool {
    if !text.chars().any(char::is_alphabetic) {
        return false;
    }
    match heard.unwrap_or(language) {
        "en" => true,
        HEBREW => is_latin_only(text),
        _ => false,
    }
}

/// With the lab on and an English dictation, replaces `text` and `language`
/// with Speechify's and returns `None`; otherwise, or when Speechify fails,
/// leaves them and returns `clip` for the English Nano rescue.
pub(crate) fn replace(
    text: &mut String,
    language: &mut String,
    heard: Option<&str>,
    clip: Option<Vec<f32>>,
) -> Option<Vec<f32>> {
    let clip = clip?;
    if !crate::labs::speechify_dictation() || !wants(language, heard, text) {
        return Some(clip);
    }
    let Some(replaced) = transcribe(&clip) else {
        return Some(clip);
    };
    *text = replaced;
    *language = "en".into();
    None
}

/// The API key: `$SPEECHIFY_API_KEY`, else [`KEY_FILE`]'s trimmed contents.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn api_key() -> Option<String> {
    std::env::var("SPEECHIFY_API_KEY")
        .ok()
        .or_else(|| {
            let path = crate::app_paths::support_dir().ok()?.join(KEY_FILE);
            std::fs::read_to_string(path).ok()
        })
        .map(|key| key.trim().to_owned())
        .filter(|key| !key.is_empty())
}

/// Speechify's text for `clip`, or `None` to keep the local text.
#[cfg(target_os = "macos")]
pub(crate) fn transcribe(clip: &[f32]) -> Option<String> {
    if clip.len() > MAX_SAMPLES {
        return None;
    }
    let key = api_key()?;
    let started = std::time::Instant::now();
    match dictate(&key, clip) {
        Ok(text) => {
            tracing::info!(
                speechify_ms = started.elapsed().as_millis() as u64,
                "transcribed the dictation with Speechify"
            );
            Some(text.trim().to_owned()).filter(|text| !text.is_empty())
        }
        Err(reason) => {
            tracing::warn!(
                reason,
                "Speechify could not transcribe; kept the local text"
            );
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn transcribe(_clip: &[f32]) -> Option<String> {
    None
}

/// One dictation: the clip in 1 s frames, `input.close`, then the text of
/// `dictation.done`.
#[cfg(target_os = "macos")]
fn dictate(key: &str, clip: &[f32]) -> Result<String, String> {
    use std::time::{Duration, Instant};
    use tungstenite::Message;

    const FRAME_BYTES: usize = 32_000;
    let deadline = Instant::now() + Duration::from_secs(20);
    let failed = |error: tungstenite::Error| format!("the connection failed ({error})");
    let authorization = format!("Bearer {key}");
    let mut socket = crate::net::websocket::connect(
        URL,
        &[("authorization", &authorization)],
        Duration::from_secs(10),
    )?;
    for frame in pcm16(clip).chunks(FRAME_BYTES) {
        socket
            .send(Message::binary(frame.to_vec()))
            .map_err(failed)?;
    }
    socket
        .send(Message::text(r#"{"type":"input.close"}"#))
        .map_err(failed)?;
    while Instant::now() < deadline {
        let text = match socket.read().map_err(failed)? {
            Message::Text(text) => text,
            Message::Close(_) => return Err("Speechify closed the dictation".into()),
            _ => continue,
        };
        let event: Event = serde_json::from_str(text.as_str())
            .map_err(|_| "Speechify sent a message Hex can't read".to_string())?;
        match event.kind.as_str() {
            "dictation.done" => {
                let _ = socket.close(None);
                return Ok(event.text.unwrap_or_default());
            }
            "dictation.error" => {
                return Err(event
                    .error
                    .map(|error| error.message)
                    .unwrap_or_else(|| "Speechify reported an error".into()));
            }
            _ => {}
        }
    }
    Err("Speechify took too long".into())
}

/// A Speechify server event; only the fields Hex reads.
#[cfg(target_os = "macos")]
#[derive(serde::Deserialize)]
struct Event {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    error: Option<EventError>,
}

#[cfg(target_os = "macos")]
#[derive(serde::Deserialize)]
struct EventError {
    message: String,
}

/// 16-bit little-endian PCM, clamping samples outside -1..=1.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn pcm16(clip: &[f32]) -> Vec<u8> {
    clip.iter()
        .flat_map(|sample| ((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_goes_to_speechify_and_hebrew_stays_local() {
        assert!(wants("en", None, "Send the report today."));
        assert!(wants("auto", Some("en"), "Send the report today."));
        // A Hebrew dictation written in Latin letters was English speech.
        assert!(wants("he", None, "Send the report today."));
        assert!(wants("he", Some("he"), "Send the report today."));
        // Hebrew, even with an English word in it, stays local.
        assert!(!wants("he", None, "שלח את ה-PR היום"));
        assert!(!wants("auto", Some("he"), "שלח את הדוח היום."));
        // Other languages and an unknown Auto language stay local.
        assert!(!wants("fr", None, "Envoie le rapport."));
        assert!(!wants("auto", Some("fr"), "Envoie le rapport."));
        assert!(!wants("auto", None, "Send the report today."));
        // Nothing heard sends nothing.
        assert!(!wants("en", None, ""));
        assert!(!wants("en", None, " 42 ?! "));
    }

    #[test]
    fn samples_become_clamped_little_endian_pcm() {
        assert_eq!(
            pcm16(&[0.0, 1.0, -1.0, 2.0, -2.0, 0.5]),
            [0i16, 32767, -32767, 32767, -32767, 16384]
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
}
