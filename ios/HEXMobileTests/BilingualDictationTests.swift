import XCTest
@testable import HEX

final class BilingualDictationTests: XCTestCase {
    private func defaults() throws -> UserDefaults {
        let suite = "bilingual-\(UUID().uuidString)"
        addTeardownBlock { UserDefaults.standard.removePersistentDomain(forName: suite) }
        return try XCTUnwrap(UserDefaults(suiteName: suite))
    }

    /// What `write` chose, with what each model would have written.
    private func write(
        score: Float?, seconds: Double = 5, previous: SpokenLanguage? = nil,
        hebrew: BilingualDictation.Reading?, english: BilingualDictation.Reading?
    ) async -> BilingualDictation.Outcome {
        await BilingualDictation.write(
            heard: score.map { .init(score: $0, seconds: seconds) }, previous: previous,
            hebrew: { hebrew }, english: { _ in english }
        )
    }

    /// The scores and confidences are real clips': Hebrew speakers talking English (EdAcc), and
    /// Hebrew voice messages.
    func testAccentedEnglishIsWrittenByTheEnglishModel() async {
        let mixed = BilingualDictation.Reading(text: "אוקיי, no, I just had see, אוקיי.", confidence: 0.79)
        let english = BilingualDictation.Reading(text: "Okay, no, I just had to see, okay.", confidence: 0.88)
        for score: Float in [-5, -3.9, -0.5, 0.6] {
            let outcome = await write(score: score, hebrew: mixed, english: english)
            XCTAssertEqual(outcome.language, .english, "\(score)")
            XCTAssertEqual(outcome.text, english.text)
        }
    }

    func testHebrewStaysHebrewWhenTheScoreIsUnclear() async {
        let hebrew = BilingualDictation.Reading(text: "אני אגיע עוד מעט, יש meeting", confidence: 0.95)
        let nonsense = BilingualDictation.Reading(text: "Ania Gia Odmeat.", confidence: 0.58)
        for score: Float in [-6.9, -2, 1] {
            let outcome = await write(score: score, hebrew: hebrew, english: nonsense)
            XCTAssertEqual(outcome.language, .hebrew, "\(score)")
            XCTAssertEqual(outcome.text, hebrew.text)
        }
    }

    func testTheOtherLanguagesModelNeverFillsIn() async {
        let hebrew = BilingualDictation.Reading(text: "אוקיי, יס, איי", confidence: 0.7)
        let outcome = await write(score: -5, hebrew: hebrew, english: nil)
        XCTAssertEqual(outcome.language, .english)
        XCTAssertNil(outcome.text, "Apple Speech writes it in English instead")
        let sure = await write(score: -11, hebrew: hebrew, english: nil)
        XCTAssertNil(sure.text)
    }

    func testPreviousLanguageOnlyNudgesAWordOrTwo() async {
        let ken = BilingualDictation.Reading(text: "כן.", confidence: 0.92)
        let can = BilingualDictation.Reading(text: "can.", confidence: 0.75)
        var outcome = await write(score: -9.6, seconds: 0.5, previous: .hebrew, hebrew: ken, english: can)
        XCTAssertEqual(outcome.language, .hebrew)
        outcome = await write(score: -9.6, seconds: 5, previous: .hebrew, hebrew: ken, english: can)
        XCTAssertEqual(outcome.language, .english)
        let hello = BilingualDictation.Reading(text: "Hello.", confidence: 0.86)
        let lo = BilingualDictation.Reading(text: "לא", confidence: 0.52)
        outcome = await write(score: -3.8, seconds: 0.6, previous: .hebrew, hebrew: lo, english: hello)
        XCTAssertEqual(outcome.language, .english)
    }

    func testPreviousLanguageIsForgotten() throws {
        let defaults = try defaults()
        let now = Date()
        SpokenLanguage.remember(.hebrew, defaults: defaults, now: now)
        XCTAssertEqual(SpokenLanguage.previous(defaults: defaults, now: now.addingTimeInterval(60)), .hebrew)
        XCTAssertNil(SpokenLanguage.previous(defaults: defaults, now: now.addingTimeInterval(3_600)))
    }

    func testQuietAroundTheWordsIsLeftOut() {
        let quiet = [Float](repeating: 0.0001, count: 64_000)
        let word = (0 ..< 16_000).map { sin(Float($0) * 0.1) * 0.3 }
        let speech = SpokenLanguage.speech(in: quiet + word + quiet)
        XCTAssertLessThanOrEqual(speech.count, 16_000 + 2 * 3_200 + 1_600)
        XCTAssertLessThanOrEqual(speech.startIndex, 64_000)
        XCTAssertGreaterThanOrEqual(speech.endIndex, 80_000)
    }

    @MainActor func testFirstLaunchSetsBothLanguagesOnce() throws {
        let defaults = try defaults()
        let keyboard = FullKeyboardSettings(defaults: defaults)
        defaults.set(true, forKey: LabsSpeechModel.cohereMetalKey)
        CohereNanoSettings(defaults: defaults).isEnabled = false
        keyboard.spatialAutocorrect = true

        BilingualDefaults.applyOnce(defaults: defaults)
        XCTAssertFalse(defaults.bool(forKey: LabsSpeechModel.cohereMetalKey))
        XCTAssertTrue(CohereNanoSettings(defaults: defaults).isEnabled)
        XCTAssertEqual(LanguageSettings(defaults: defaults).keyboardLanguages, [.english, .hebrew])
        XCTAssertFalse(keyboard.smartContextAutocorrect)
        XCTAssertTrue(keyboard.spatialAutocorrect, "a setting the person chose stays")

        LanguageSettings(defaults: defaults).keyboardLanguages = [.english]
        BilingualDefaults.applyOnce(defaults: defaults)
        XCTAssertEqual(LanguageSettings(defaults: defaults).keyboardLanguages, [.english])
    }
}
