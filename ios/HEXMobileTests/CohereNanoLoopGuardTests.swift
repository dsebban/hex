import XCTest
@testable import HEX

/// The Cohere Nano decode loop's phrase-loop stop, which uses the desktop decoder's bar: a phrase repeated a few
/// times survives, while a short block stuck repeating stops long before the 256-token budget.
final class CohereNanoLoopGuardTests: XCTestCase {
    /// Feeds `ids` one token at a time, as the decode loop does, and returns what the loop keeps.
    private func decode(_ ids: [Int]) -> (kept: [Int], stopped: Bool) {
        var generated: [Int] = []
        for id in ids {
            generated.append(id)
            let block = CohereNanoRuntime.repeatingTailBlock(generated)
            if block > 0 {
                CohereNanoRuntime.trimRepeatingTail(&generated, block: block)
                return (generated, true)
            }
        }
        return (generated, false)
    }

    private let prefix = Array(100..<110)

    private func repeated(_ block: [Int], _ copies: Int) -> [Int] {
        Array(repeating: block, count: copies).flatMap { $0 }
    }

    func testATwoTokenLoopStopsAtItsThirtySecondCopyAndKeepsOne() {
        XCTAssertFalse(decode(prefix + repeated([7, 8], 31)).stopped)
        let result = decode(prefix + repeated([7, 8], 40))
        XCTAssertTrue(result.stopped)
        XCTAssertEqual(result.kept, prefix + [7, 8])
    }

    func testAPhraseSaidAFewTimesForEmphasisSurvives() {
        let phrase = [21, 22, 23, 24, 25]
        XCTAssertFalse(decode(prefix + repeated(phrase, 4) + [9, 3]).stopped)
        XCTAssertFalse(decode(prefix + repeated(phrase, 12)).stopped)
        let result = decode(prefix + repeated(phrase, 13))
        XCTAssertTrue(result.stopped)
        XCTAssertEqual(result.kept, prefix + phrase)
    }

    func testALongBlockStopsAtFourCopies() {
        let block = Array(200..<250)
        XCTAssertFalse(decode(prefix + repeated(block, 3)).stopped)
        let result = decode(prefix + repeated(block, 4))
        XCTAssertTrue(result.stopped)
        XCTAssertEqual(result.kept, prefix + block)
    }

    func testASingleRepeatedTokenNeedsSixtyFourCopies() {
        XCTAssertEqual(CohereNanoRuntime.repeatingTailBlock(Array(repeating: 5, count: 63)), 0)
        XCTAssertEqual(CohereNanoRuntime.repeatingTailBlock(Array(repeating: 5, count: 64)), 1)
    }

    func testOutputThatNeverLoopsIsUnchanged() {
        let ids = Array(0..<250)
        let result = decode(ids)
        XCTAssertFalse(result.stopped)
        XCTAssertEqual(result.kept, ids)
    }
}
