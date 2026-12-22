#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

//! Personal fork: a Hebrew dictation that comes back in Latin letters is
//! transcribed again with an English model.
//!
//! The Hebrew models are fine-tunes that gave up English accuracy for Hebrew,
//! and they write English speech in Latin letters. So when a dictation asked
//! for Hebrew (`he`) comes back with Latin letters and no Hebrew ones, the clip
//! is transcribed once more with an installed Cohere Transcribe 2 Nano, and
//! that text is used.
//!
//! The English model is loaded once, beside the dictation model, and kept for
//! later dictations: on a Mac the two together take about a gigabyte.

use crate::transcription::models::TranscriptionModelId;

/// The English models a rescued dictation can run on, the first installed one
/// first: Cohere Transcribe 2 Nano on cohere-metal, then on transcribe.cpp.
const ENGLISH: [TranscriptionModelId; 2] = [
    TranscriptionModelId::CohereMetalNano,
    TranscriptionModelId::CohereTranscribe2Nano,
];

/// The language a Hebrew dictation is asked for.
pub(crate) const HEBREW: &str = "he";

/// Whether dictations from `model` can be rescued by the English model: Apple
/// Speech holds no model of Hex's, and an English model itself has nothing to
/// gain from a second pass.
pub(crate) fn pairs_with(model: TranscriptionModelId) -> bool {
    model != TranscriptionModelId::AppleSpeech && !ENGLISH.contains(&model)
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

/// Whether a dictation's clip is kept for [`reconsider`]: one asked for Hebrew
/// from a model English can rescue, or, with Labs › English dictation with
/// Speechify, any of a person's own (never a `/dictations` API capture).
pub(crate) fn keeps_clip(language: &str, model: TranscriptionModelId, service: bool) -> bool {
    (language == HEBREW && pairs_with(model)) || (crate::labs::speechify_dictation() && !service)
}

/// Replaces an English dictation's `text`, `language`, and model with
/// Speechify's or the English model's, when one of them takes it.
#[cfg(target_os = "macos")]
pub(crate) fn reconsider(
    context: &mut super::context::ContextSnapshot,
    text: &mut String,
    language: &mut String,
    clip: Option<Vec<f32>>,
) {
    let heard = context.heard_language.as_deref();
    let Some(clip) = super::speechify::replace(text, language, heard, clip) else {
        return;
    };
    if !context.transcription_model.is_some_and(pairs_with) || !rescues(language, text) {
        return;
    }
    let rescued = super::vocabulary::for_dictation(|| {
        super::vocabulary::for_capture(&context.screen_terms, || transcribe(clip))
    });
    if let Some((model, english)) = rescued {
        tracing::info!(
            hebrew_letters = false,
            "re-transcribed the dictation with the English model"
        );
        context.transcription_model = Some(model);
        *text = english;
        *language = "en".into();
    }
}

/// Transcribes `clip` with an installed English model, and says which. `None`
/// when there is none, the run fails, or it returns no text: the caller keeps the
/// Hebrew model's text.
#[cfg(target_os = "macos")]
fn transcribe(clip: Vec<f32>) -> Option<(TranscriptionModelId, String)> {
    use crate::transcription::models::{TranscriptionSelection, definition, is_installed};

    let mut slot = ENGLISH_MODEL
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let Some(english) = ENGLISH.into_iter().find(|model| {
        let model = definition(*model);
        model.available() && is_installed(&model, "en")
    }) else {
        *slot = None;
        return None;
    };
    let selection = TranscriptionSelection {
        model: english,
        language: "en".into(),
    };
    if !slot
        .as_ref()
        .is_some_and(|loaded| loaded.matches_selection(&selection))
    {
        *slot = None;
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
        .map(|text| (english, text))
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
    fn apple_speech_and_the_english_models_never_pair() {
        assert!(!pairs_with(TranscriptionModelId::AppleSpeech));
        assert!(!pairs_with(TranscriptionModelId::CohereTranscribe2Nano));
        assert!(!pairs_with(TranscriptionModelId::CohereMetalNano));
        let custom = TranscriptionModelId::Custom(
            CustomModelId::parse("custom-0123456789abcdef").expect("16 hex digits"),
        );
        assert!(pairs_with(custom));
        assert!(pairs_with(TranscriptionModelId::ParakeetHebrew));
        assert!(pairs_with(TranscriptionModelId::IvritWhisperLargeV3Turbo));
        assert!(pairs_with(TranscriptionModelId::WhisperLargeV3Turbo));
    }
}
