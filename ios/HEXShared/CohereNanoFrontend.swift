import Accelerate
import AVFoundation
import Foundation

/// What Hex does around the Labs speech models: loading a recording, the silence gate, and
/// unwrapping quotes Cohere's models add. No network or Core ML code, so the keyboard can use it.
nonisolated enum CohereNanoFrontend {
    /// 10 ms at 16 kHz: anything shorter is silence.
    private static let minimumSamples = 160
    /// Minimum RMS energy (−80 dBFS) below which audio is treated as silence.
    static let silenceRMSThreshold: Float = 1e-4

    /// Loads any `AVAudioFile`-readable recording into 16 kHz mono float32 PCM samples,
    /// fast-pathing 16 kHz mono inputs without allocating a full-file duplicate `AVAudioPCMBuffer`.
    static func loadAudio16kMono(from url: URL) throws -> [Float] {
        do {
            return try StreamingAudioResampler.loadMono16kHz(from: url)
        } catch is StreamingAudioResamplerError {
            throw CohereNanoRuntimeError.invalidAudio
        }
    }

    static func isSilent(_ samples: ArraySlice<Float>, rmsThreshold: Float = silenceRMSThreshold) -> Bool {
        guard samples.count >= minimumSamples else { return true }
        var rms: Float = 0
        samples.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_rmsqv(base, 1, &rms, vDSP_Length(buf.count))
        }
        return !rms.isFinite || rms < rmsThreshold
    }

    /// One chunk's transcript without a pair of quotes wrapping all of it. Cohere Transcribe 2
    /// Nano sometimes puts a whole dictation in quotation marks nobody said (issue #3716), and
    /// this is the raw model text: a quotation the person did dictate is still the words "open
    /// quote … close quote", which turn into marks further on (`SpokenPunctuation`), so a pair
    /// wrapping the whole chunk came from the model. A half of a pair, a pair with nothing
    /// inside, or quotes only part of the way in are the person's and stay.
    static func unwrapped(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for (open, close) in wrappedQuotePairs where trimmed.hasPrefix(open) && trimmed.hasSuffix(close) {
            let inner = trimmed.dropFirst(open.count).dropLast(close.count)
            guard inner.contains(where: { !$0.isWhitespace }) else { return trimmed }
            return inner.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return trimmed
    }

    /// The quote pairs a speech model may wrap its answer in: straight, and the curly pair
    /// `SpokenPunctuation` writes, which a model trained on quoted transcripts also uses.
    private static let wrappedQuotePairs: [(String, String)] = [
        ("\"", "\""),
        ("\u{201C}", "\u{201D}"),
    ]
}

nonisolated enum CohereNanoRuntimeError: Error, LocalizedError, Equatable {
    case invalidAudio

    var errorDescription: String? {
        String(localized: "Couldn't read the recording.")
    }
}
