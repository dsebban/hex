import CohereMetal
import Foundation
import UIKit

/// Cohere Nano (Metal) in Hex's own process (`CohereMetalModel`). iOS refuses GPU work from an
/// app in the background, where a keyboard's dictation finishes, so those go to Apple Speech.
@available(iOS 26.0, *)
actor CohereMetalTranscriber: LocalTranscribing {
    enum TranscriberError: HexDescribedError {
        case notPrepared
        case notEnoughMemory
        case emptyTranscript

        var errorDescription: String? {
            switch self {
            case .notPrepared: String(localized: "Cohere Nano isn't ready.")
            case .notEnoughMemory: String(localized: "Not enough memory for Cohere Nano. Hex is using its usual model.")
            case .emptyTranscript: String(localized: "No speech heard.")
            }
        }
    }

    /// The weights (485 MB, mapped from the file) and the engine's buffers.
    static let loadMemory: UInt64 = 900 << 20

    nonisolated let engine: DictationEngine = .cohereMetal
    let languageIdentifier: String
    /// The engine's code for the language, or "auto".
    private let code: String
    private var session: Engine?
    private var fallback: AppleSpeechTranscriber?
    private(set) var lastTranscriptLanguage: String?
    private(set) var lastReport: String?

    init(code: String) {
        self.code = code
        let settings = LanguageSettings()
        languageIdentifier = settings.dictationLanguage
            ?? settings.effectiveDictationLanguage ?? Locale.preferredLanguages.first ?? "en-US"
    }

    var languageName: String {
        SpeechLanguagePicker.displayName(for: languageIdentifier)
    }

    /// The transcriber while the model is picked, downloaded, not set aside after a load that
    /// ended Hex, and knows the dictation language.
    nonisolated static func chosen() -> CohereMetalTranscriber? {
        guard LabsSpeechModel.isCohereMetal, CohereMetalModel.isInstalled,
              !ParakeetLoadGuard(model: CohereMetalModel.loadGuardModel).lastLoadWasInterrupted,
              let code = CohereMetalModel.language() else { return nil }
        return CohereMetalTranscriber(code: code)
    }

    func prepare(
        progressHandler: @escaping @Sendable (ModelPreparationProgress) -> Void
    ) async throws {
        guard session == nil else { return }
        let available = CohereNanoModelStore.currentAvailableMemory()
        guard available == 0 || available >= Self.loadMemory else {
            throw TranscriberError.notEnoughMemory
        }
        let loads = ParakeetLoadGuard(model: CohereMetalModel.loadGuardModel)
        loads.begin()
        var loaded = false
        defer { loads.end(loaded: loaded) }
        progressHandler(ModelPreparationProgress(
            fractionCompleted: 0.5, detail: String(localized: "Getting Cohere Nano ready")
        ))
        let created = try Engine(folder: CohereMetalModel.layOut())
        // Compiles the pipelines now rather than in the first dictation.
        try created.keepWarm()
        session = created
        loaded = true
    }

    func transcribe(_ audioURL: URL) async throws -> String {
        try await transcribe(audioURL, vocabulary: [])
    }

    func transcribe(_ audioURL: URL, vocabulary: [String]) async throws -> String {
        guard let session else { throw TranscriberError.notPrepared }
        lastTranscriptLanguage = nil
        lastReport = nil
        guard await UIApplication.shared.applicationState != .background else {
            return try await transcribeWithApple(audioURL, vocabulary: vocabulary, because: "in the background")
        }
        let samples = try CohereNanoFrontend.loadAudio16kMono(from: audioURL)
        guard !CohereNanoFrontend.isSilent(samples[...]) else { throw TranscriberError.emptyTranscript }
        let heard: String
        do {
            heard = try session.transcribe(samples, language: code).text
        } catch {
            // Hex went to the background mid-way, or the GPU gave up.
            return try await transcribeWithApple(audioURL, vocabulary: vocabulary, because: "\(error)")
        }
        let text = CohereNanoFrontend.unwrapped(heard)
        guard !text.isEmpty else { throw TranscriberError.emptyTranscript }
        if code == "auto" { lastTranscriptLanguage = TranscriptScript.language(of: text) }
        return text
    }

    private func transcribeWithApple(_ audioURL: URL, vocabulary: [String], because reason: String) async throws -> String {
        lastReport = "Apple Speech: \(reason)"
        if fallback == nil, let language = await AppleSpeechTranscriber.preferredLanguage() {
            let apple = AppleSpeechTranscriber(language: language)
            try await apple.prepare { _ in }
            fallback = apple
        }
        guard let fallback else { throw TranscriberError.notPrepared }
        let text = try await fallback.transcribe(audioURL, vocabulary: vocabulary)
        lastTranscriptLanguage = await fallback.lastTranscriptLanguage
        return text
    }
}

@available(iOS 26.0, *)
extension CohereMetalTranscriber.TranscriberError: NoSpeechError {
    var meansNoSpeech: Bool { self == .emptyTranscript }
}
