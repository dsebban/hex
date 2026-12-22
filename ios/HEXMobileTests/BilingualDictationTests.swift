import XCTest
@testable import HEX

final class BilingualDictationTests: XCTestCase {
    private func defaults() throws -> UserDefaults {
        let suite = "bilingual-\(UUID().uuidString)"
        addTeardownBlock { UserDefaults.standard.removePersistentDomain(forName: suite) }
        return try XCTUnwrap(UserDefaults(suiteName: suite))
    }

    /// Whisper's scores lean English: a sentence at -5 is Hebrew, and what was said before
    /// never outvotes a sentence, only a word or two.
    func testLanguageChoice() {
        XCTAssertEqual(SpokenLanguage.decide(score: -5, seconds: 6, previous: .english), .hebrew)
        XCTAssertEqual(SpokenLanguage.decide(score: -7, seconds: 6, previous: .hebrew), .english)
        XCTAssertEqual(SpokenLanguage.decide(score: -9.6, seconds: 1, previous: .hebrew), .hebrew)
        XCTAssertEqual(SpokenLanguage.decide(score: -9.6, seconds: 1, previous: nil), .english)
        XCTAssertEqual(SpokenLanguage.decide(score: -12, seconds: 1, previous: .hebrew), .english)
        XCTAssertEqual(SpokenLanguage.decide(score: 3, seconds: 1, previous: .english), .hebrew)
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
