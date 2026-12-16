#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

//! Personal fork: a Hebrew dictation that comes back in Latin letters is
//! transcribed again with the English model.
//!
//! Cohere Transcribe 2 supports 14 languages and has no Hebrew, so this build
//! runs a Hebrew fine-tune of the Nano for Hebrew. The fine-tune learned Hebrew
//! by giving up some English accuracy (word error rate went from 4.6% to
//! 10.8%), and it writes English speech in Latin letters. So when a dictation
//! asked for Hebrew (`he`) comes back with Latin letters and no Hebrew ones,
//! the clip is transcribed once more with the stock English Nano, which keeps
//! its accuracy, and that text is used.
//!
//! The English model is loaded once, beside the dictation model, and kept for
//! later dictations: on a Mac both Nanos together take about a gigabyte.

use crate::transcription::models::TranscriptionModelId;

/// The English model a rescued dictation runs on: the stock Cohere Transcribe 2
/// Nano, the same family and size as the Hebrew fine-tune it sits beside.
pub(crate) const ENGLISH: TranscriptionModelId = TranscriptionModelId::CohereTranscribe2Nano;

/// The language a Hebrew dictation is asked for.
pub(crate) const HEBREW: &str = "he";

/// Whether dictations from `model` can be rescued by the English model: Apple
/// Speech holds no GGUF model of Hex's, and the English model itself has
/// nothing to gain from a second pass.
pub(crate) fn pairs_with(model: TranscriptionModelId) -> bool {
    !matches!(model, TranscriptionModelId::AppleSpeech | ENGLISH)
}

/// Whether `text` has Latin letters and no Hebrew ones.
pub(crate) fn is_latin_only(text: &str) -> bool {
    let (mut hebrew, mut latin) = (false, false);
    for character in text.chars() {
        if ('\u{0590}'..='\u{05ff}').contains(&character) {
            hebrew = true;
        } else if character.is_ascii_alphabetic() {
            latin = true;
        }
    }
    latin && !hebrew
}

/// Whether this dictation should be run again with the English model: it was
/// asked for Hebrew and the text has Latin letters but no Hebrew ones.
pub(crate) fn rescues(language: &str, text: &str) -> bool {
    language == HEBREW && is_latin_only(text)
}

/// Transcribes `clip` with the English model, when it is installed. `None`
/// when it isn't, the run fails, or it returns no text: the caller keeps the
/// Hebrew model's text.
#[cfg(target_os = "macos")]
pub(crate) fn transcribe(clip: Vec<f32>) -> Option<String> {
    use crate::transcription::models::{TranscriptionSelection, definition, is_installed};

    let mut slot = ENGLISH_MODEL
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if !is_installed(&definition(ENGLISH), "en") {
        *slot = None;
        return None;
    }
    if slot.is_none() {
        let selection = TranscriptionSelection {
            model: ENGLISH,
            language: "en".into(),
        };
        let model = crate::transcription::Transcriber::load_selection(&selection)
            .inspect_err(|error| {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "could not load the English model"
                );
            })
            .ok()?;
        *slot = Some(model);
    }
    slot.as_mut()?
        .transcribe(clip)
        .inspect_err(|error| {
            tracing::warn!(
                error = format!("{error:#}"),
                "the English model could not transcribe"
            );
        })
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

/// The English model, loaded once and kept beside the dictation model.
#[cfg(target_os = "macos")]
static ENGLISH_MODEL: std::sync::Mutex<Option<crate::transcription::Transcriber>> =
    std::sync::Mutex::new(None);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcription::models::CustomModelId;

    #[test]
    fn latin_letters_without_hebrew_are_rescued() {
        assert!(rescues("he", "Send the report today."));
        assert!(!rescues("he", "שלח את הדוח היום."));
        // Hebrew with an English word in it stays the Hebrew model's text.
        assert!(!rescues("he", "שלח את ה-PR היום"));
        assert!(!rescues("he", "PR שלום"));
        // Another language never rescues.
        assert!(!rescues("en", "Send the report today."));
        assert!(!rescues("auto", "Send the report today."));
        assert!(!rescues("", "Send the report today."));
        // Empty, whitespace, numbers, and punctuation never rescue.
        assert!(!rescues("he", ""));
        assert!(!rescues("he", "   \t\n"));
        assert!(!rescues("he", "42"));
        assert!(!rescues("he", "?!.,—()"));
    }

    #[test]
    fn apple_speech_and_english_nano_never_pair() {
        assert!(!pairs_with(TranscriptionModelId::AppleSpeech));
        assert!(!pairs_with(TranscriptionModelId::CohereTranscribe2Nano));
        let custom = TranscriptionModelId::Custom(
            CustomModelId::parse("custom-0123456789abcdef").expect("16 hex digits"),
        );
        assert!(pairs_with(custom));
        assert!(pairs_with(TranscriptionModelId::IvritWhisperLargeV3Turbo));
        assert!(pairs_with(TranscriptionModelId::WhisperLargeV3Turbo));
    }
}
