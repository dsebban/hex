import Foundation

/// Which of the two speech models writes a dictation, for the app and the keyboard.
///
/// The detector alone can't tell English spoken with a Hebrew accent from Hebrew, and Hebrew
/// Parakeet writes such English half in Hebrew letters. So unless the detector is sure, both
/// models write the recording and the one that understood it wins: on Hebrew speech Cohere
/// Nano's confidence falls to about 0.55, on accented English it stays about 0.95.
///
/// Measured on EdAcc's Hebrew speakers talking English, FLEURS and ivrit.ai's Hebrew sets: the
/// detector with a fixed line sent 100 of 188 accented English clips to Hebrew; this sends 1,
/// and none of 170 Hebrew ones to English.
nonisolated enum BilingualDictation {
    struct Reading: Sendable, Equatable {
        var text: String
        /// 0 to 1.
        var confidence: Float
    }

    struct Outcome: Sendable, Equatable {
        var language: SpokenLanguage
        /// Nil when the language's own model couldn't write it.
        var text: String?
        /// The numbers behind the choice, for History and metrics. Never the words.
        var note: String
    }

    /// Scores past these are sure enough for one model.
    static let sureHebrew: Float = 4
    static let sureEnglish: Float = -8
    /// A word or two scores lower, in Hebrew too ("כן" at -9.6).
    static let sureEnglishWhenShort: Float = -12
    /// Splits the languages when only the score is there to go by.
    static let line: Float = -1.5
    static let confidenceWeight: Float = 30
    static let bias: Float = 2.5
    /// How much the dictation just before counts, for a word or two only.
    static let previousWeight: Float = 4
    static let shortSpeech: Double = 1.5

    /// `hebrew` and `english` write the recording, or return nil when their model can't. `english`
    /// is told whether the recording leans English, and so whether to wait for a loading model.
    static func write(
        heard: SpokenLanguage.Heard?,
        previous: SpokenLanguage?,
        isolation: isolated (any Actor)? = #isolation,
        hebrew: () async -> Reading?,
        english: (_ leansEnglish: Bool) async -> Reading?
    ) async -> Outcome {
        let score = heard?.score ?? 0
        let short = heard.map { $0.seconds < shortSpeech } ?? false
        var nudge: Float = 0
        if short, let previous { nudge = previous == .hebrew ? previousWeight : -previousWeight }
        let leansEnglish = score + nudge <= line

        func outcome(_ language: SpokenLanguage, _ reading: Reading?, _ hebrew: Reading?, _ english: Reading?) -> Outcome {
            var note = heard.map { String(format: "heard %.1f in %.1f s", $0.score, $0.seconds) } ?? "not heard"
            if let hebrew { note += String(format: ", he %.2f", hebrew.confidence) }
            if let english { note += String(format: ", en %.2f", english.confidence) }
            if nudge != 0 { note += ", after \(nudge > 0 ? "he" : "en")" }
            return Outcome(language: language, text: reading?.text, note: note)
        }

        if heard != nil, score <= (short ? sureEnglishWhenShort : sureEnglish) {
            let english = await english(true)
            return outcome(.english, english, nil, english)
        }
        let inHebrew = await hebrew()
        // Hebrew speech all but never comes out in Latin letters.
        let isLatin = inHebrew.map { !$0.text.isEmpty && TranscriptScript.language(of: $0.text) != SpokenLanguage.hebrew.locale } ?? false
        if score >= sureHebrew, !isLatin {
            return outcome(.hebrew, inHebrew, inHebrew, nil)
        }
        let inEnglish = await english(leansEnglish || isLatin)
        if isLatin {
            return outcome(.english, inEnglish ?? inHebrew, inHebrew, inEnglish)
        }
        guard let inHebrew, let inEnglish else {
            return leansEnglish
                ? outcome(.english, inEnglish, inHebrew, inEnglish)
                : outcome(.hebrew, inHebrew, inHebrew, inEnglish)
        }
        let evidence = score + nudge + bias + confidenceWeight * (inHebrew.confidence - inEnglish.confidence)
        return evidence > 0
            ? outcome(.hebrew, inHebrew, inHebrew, inEnglish)
            : outcome(.english, inEnglish, inHebrew, inEnglish)
    }
}
