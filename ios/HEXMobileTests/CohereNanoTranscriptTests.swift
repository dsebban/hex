import XCTest
@testable import HEX

/// Cohere Transcribe 2 Nano's raw transcript text (issue #3716): a whole dictation the model
/// wrapped in quotation marks loses them, while quotes the person typed or partly quoted stay.
final class CohereNanoTranscriptTests: XCTestCase {
    func testAWrappedDictationLosesTheModelQuotes() {
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"Jutro rano jadę do Gdyni.\""), "Jutro rano jadę do Gdyni.")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\u{201C}Jutro rano jadę do Gdyni.\u{201D}"), "Jutro rano jadę do Gdyni.")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("  \"Jutro idę do sklepu\"  "), "Jutro idę do sklepu")
    }

    func testQuotesThePersonMeantStay() {
        // Half a pair, quotes only part of the way in, two pairs, nothing inside.
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"Jutro idę"), "\"Jutro idę")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("Powiedział \"jutro\" i wyszedł"), "Powiedział \"jutro\" i wyszedł")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"\u{201C}a\u{201D}\""), "\u{201C}a\u{201D}")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"\""), "\"\"")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("Jutro idę do sklepu."), "Jutro idę do sklepu.")
    }
}

final class HebrewModelReleaseTests: XCTestCase {
    func testBundledModelReplacesSavedOriginalButPreservesOtherReleases() throws {
        let suite = "HebrewModelReleaseTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let bundled = CohereNanoModelStore.bundledRelease
        XCTAssertEqual(CohereNanoModelStore.release(in: defaults), bundled)

        let original = CohereNanoModelStore.Release(
            tag: "ios-parakeet-he-1", asset: "ParakeetTDT-he-int8.zip", bytes: 569_646_541,
            sha256: "fb67092ffa2c68d22ee30399af964ae8ddeefa56b3d71188fd2fe4d2e164cad0"
        )
        defaults.set(try JSONEncoder().encode(original), forKey: CohereNanoModelStore.activeReleaseKey)
        XCTAssertEqual(CohereNanoModelStore.release(in: defaults), bundled)

        let later = CohereNanoModelStore.Release(tag: "later", asset: "later.zip", bytes: 1, sha256: "later")
        defaults.set(try JSONEncoder().encode(later), forKey: CohereNanoModelStore.activeReleaseKey)
        XCTAssertEqual(CohereNanoModelStore.release(in: defaults), later)
    }
}
