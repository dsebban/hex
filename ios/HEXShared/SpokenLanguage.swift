import CoreML
import Foundation

/// Whether a recording is Hebrew or English, heard before either speech model runs. Hebrew
/// Parakeet can't tell on its own: it wrote 55 of 150 English FLEURS clips in Hebrew letters.
///
/// The model is Whisper tiny's language step (MIT) with only its Hebrew and English outputs
/// (`scripts/export-spoken-language.py`): 10 s of 16 kHz audio in, one score out, higher for
/// Hebrew. It hears the accent as much as the words, so `BilingualDictation` decides with it.
nonisolated enum SpokenLanguage: String, Sendable {
    case hebrew = "he"
    case english = "en"

    /// What Apple Speech is asked for when the language's own model can't run.
    var locale: String { self == .hebrew ? "he-IL" : "en-US" }

    static let modelName = "SpokenLanguage"
    static let window = 160_000

    struct Heard: Sendable, Equatable {
        var score: Float
        /// How long the speech is, without the quiet around it.
        var seconds: Double
    }

    /// How Hebrew `samples` (16 kHz mono) sound, or nil when the detector can't run.
    static func hear(_ samples: [Float]) -> Heard? {
        let speech = speech(in: samples)
        guard !speech.isEmpty, let score = try? SpokenLanguageModel.shared.score(Array(speech)) else { return nil }
        return Heard(score: score, seconds: Double(speech.count) / 16_000)
    }

    static func hear(_ url: URL) async -> Heard? {
        await Task.detached(priority: .userInitiated) {
            (try? CohereNanoFrontend.loadAudio16kMono(from: url)).flatMap { hear($0) }
        }.value
    }

    /// `samples` without the quiet before and after the words, so a pause before speaking
    /// neither fills the window nor makes one word look like a long recording.
    static func speech(in samples: [Float]) -> ArraySlice<Float> {
        let frame = 800
        let levels = stride(from: 0, to: samples.count - frame + 1, by: frame).map { start in
            samples[start ..< start + frame].reduce(Float(0)) { $0 + $1 * $1 } / Float(frame)
        }
        guard let loudest = levels.max(), loudest > 0 else { return samples[...] }
        let floor = loudest * 0.01
        guard let first = levels.firstIndex(where: { $0 >= floor }),
              let last = levels.lastIndex(where: { $0 >= floor }) else { return samples[...] }
        let margin = 3_200
        return samples[max(0, first * frame - margin) ..< min(samples.count, (last + 1) * frame + margin)]
    }

    // MARK: - The dictation just before

    static let remembersFor: TimeInterval = 10 * 60
    private static let lastKey = "spokenLanguage.last"
    private static let lastAtKey = "spokenLanguage.lastAt"

    static func previous(
        defaults: UserDefaults? = KeyboardBridge.sharedDefaults, now: Date = Date()
    ) -> SpokenLanguage? {
        guard let defaults, let last = defaults.string(forKey: lastKey).flatMap(SpokenLanguage.init),
              now.timeIntervalSince1970 - defaults.double(forKey: lastAtKey) < remembersFor else { return nil }
        return last
    }

    static func remember(
        _ language: SpokenLanguage, defaults: UserDefaults? = KeyboardBridge.sharedDefaults, now: Date = Date()
    ) {
        defaults?.set(language.rawValue, forKey: lastKey)
        defaults?.set(now.timeIntervalSince1970, forKey: lastAtKey)
    }
}

/// The loaded detector (16 MB), one per process.
nonisolated final class SpokenLanguageModel: @unchecked Sendable {
    static let shared = SpokenLanguageModel()

    private let lock = NSLock()
    private var model: MLModel?

    func warmUp() {
        _ = try? score([Float](repeating: 0, count: 16_000))
    }

    func release() {
        lock.withLock { model = nil }
    }

    func score(_ samples: [Float]) throws -> Float {
        try lock.withLock {
            let model = try model ?? load()
            self.model = model
            let input = try MLMultiArray(shape: [1, NSNumber(value: SpokenLanguage.window)], dataType: .float32)
            input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
                buffer.initialize(repeating: 0)
                for (index, sample) in samples.prefix(SpokenLanguage.window).enumerated() { buffer[index] = sample }
            }
            let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["audio": input]))
            guard let score = output.featureValue(for: "hebrew_minus_english")?.multiArrayValue?[0].floatValue,
                  score.isFinite else { throw CocoaError(.featureUnsupported) }
            return score
        }
    }

    private func load() throws -> MLModel {
        guard let url = Bundle.main.url(forResource: SpokenLanguage.modelName, withExtension: "mlmodelc") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        return try MLModel(contentsOf: url, configuration: configuration)
    }
}
