import XCTest
@testable import HEX

final class DictationHistoryTests: XCTestCase {
    /// The Hebrew model detects the language itself, so History and the steps after it read the
    /// language off the text: mostly Hebrew letters is Hebrew, even with an English word in it.
    func testTranscriptLanguageFollowsMostLetters() {
        XCTAssertEqual(TranscriptScript.language(of: "תזכיר לי לשלוח את ה-PDF מחר"), "he-IL")
        XCTAssertEqual(TranscriptScript.language(of: "Send the report to דניאל tomorrow"), "en-US")
        XCTAssertNil(TranscriptScript.language(of: "12:30, 42!"))
    }
}
