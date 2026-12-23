import Foundation
import os

/// Settings › Labs › Hebrew speech model transcriber inside `HEXMobile`.
/// Mirrors `ParakeetUltraTranscriber`, backed by `HebrewParakeetRuntime` (FluidAudio's Hebrew
/// Parakeet) running on `.cpuAndNeuralEngine` from the shared App Group folder.
actor CohereNanoTranscriber: LocalTranscribing {
    enum TranscriberError: HexDescribedError {
        case notPrepared
        case emptyTranscript
        case notEnoughMemory
        case notDownloaded

        var errorDescription: String? {
            switch self {
            case .notPrepared:
                String(localized: "The Hebrew speech model isn't ready.")
            case .emptyTranscript:
                String(localized: "No speech heard.")
            case .notEnoughMemory:
                String(localized: "Not enough memory for the Hebrew speech model.")
            case .notDownloaded:
                String(localized: "The Hebrew speech model isn't downloaded yet.")
            }
        }
    }

    static let name = DictationEngine.cohereNano.displayName
    nonisolated static var setAsideMessage: String {
        String(localized: "Hex closed while getting the Hebrew speech model ready, likely short of memory.")
    }
    static let loadGuardModel = "cohereNano"
    static let compileRecordKey = "cohereNano.compiledForSystem"

    nonisolated static let loadMemory: UInt64 = CohereNanoModelStore.appLoadMemory

    nonisolated static func hasRoomToLoad(available: UInt64) -> Bool {
        CohereNanoModelStore.hasRoomToLoadInApp(available: available)
    }

    nonisolated let engine: DictationEngine = .cohereNano
    let languageIdentifier: String
    let languageTokenID: Int32
    private var runtime: HebrewParakeetRuntime?
    private(set) var lastTranscriptLanguage: String?
    /// What the model did on the last dictation, for History (`HebrewParakeetRuntime.Report`).
    private(set) var lastReport: String?
    private(set) var lastEngineName: String?

    init(language: String, tokenID: Int32) {
        languageIdentifier = language
        languageTokenID = tokenID
    }

    var languageName: String {
        SpeechLanguagePicker.displayName(for: languageIdentifier)
    }

    /// Returns the resolved language and prompt token ID when the Labs switch is ON, the current
    /// dictation language is supported (or Automatic / auto-LID), the load guard has not set the
    /// model aside, and enough memory is available to load it.
    nonisolated static func chosenLanguage(
        settings: CohereNanoSettings = CohereNanoSettings(),
        languageSettings: LanguageSettings = LanguageSettings(),
        availableMemory: UInt64 = CohereNanoModelStore.currentAvailableMemory(),
        setAside: Bool = ParakeetLoadGuard(model: loadGuardModel).lastLoadWasInterrupted
    ) -> (identifier: String, tokenID: Int32)? {
        guard settings.isEnabled,
              !setAside,
              hasRoomToLoad(available: availableMemory),
              let resolved = CohereNanoSettings.resolvedLanguage(settings: languageSettings) else {
            return nil
        }
        return resolved
    }

    nonisolated static var isCompiled: Bool {
        ParakeetCompileRecord(key: compileRecordKey).isCurrent
    }

    func prepare(
        progressHandler: @escaping @Sendable (ModelPreparationProgress) -> Void
    ) async throws {
        guard runtime == nil else { return }
        guard let installed = CohereNanoModelStore.installed() else {
            throw TranscriberError.notDownloaded
        }

        let compiled = ParakeetCompileRecord(key: Self.compileRecordKey)
        let progress = ParakeetProgressFeed(
            ParakeetPreparationProgress(downloads: false, compiledBefore: compiled.isCurrent),
            emit: progressHandler
        )
        let ticker = Task {
            while !Task.isCancelled {
                progress.tick()
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
        defer { ticker.cancel() }

        let loads = ParakeetLoadGuard(model: Self.loadGuardModel)
        guard Self.hasRoomToLoad(available: CohereNanoModelStore.currentAvailableMemory()) else {
            loads.setAside()
            throw TranscriberError.notEnoughMemory
        }
        loads.begin()
        var loaded = false
        defer { loads.end(loaded: loaded) }

        progress.update { $0.startLoading(at: Date.now.timeIntervalSinceReferenceDate) }
        let created = try await Task.detached(priority: .userInitiated) {
            try await HebrewParakeetRuntime.load(installed: installed)
        }.value
        try Task.checkCancellation()

        runtime = created
        loaded = true
        compiled.markCurrent()
        progress.update { $0.finish() }
        // The English half loads after it, so the two never compile at once.
        Task.detached(priority: .utility) { await EnglishNano.prepareInApp() }
    }

    func transcribe(_ audioURL: URL) async throws -> String {
        guard let runtime else {
            throw TranscriberError.notPrepared
        }
        lastTranscriptLanguage = nil
        lastEngineName = nil
        lastReport = nil
        var failure: Error?
        let outcome = await BilingualDictation.write(
            heard: await SpokenLanguage.hear(audioURL),
            previous: SpokenLanguage.previous()
        ) {
            do {
                let (text, report) = try await Task.detached(priority: .userInitiated) {
                    try await runtime.transcribeReporting(audioURL: audioURL)
                }.value
                lastReport = report.summary
                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                return trimmed.isEmpty ? nil : .init(text: trimmed, confidence: report.confidence)
            } catch {
                failure = error
                return nil
            }
        } english: { leansEnglish in
            await EnglishNano.app.transcribe(audioURL, audioSeconds: 0, patience: leansEnglish ? 30 : 2)
        }
        lastReport = [outcome.note, lastReport].compactMap { $0 }.joined(separator: "; ")
        var text = outcome.text
        if outcome.language == .english {
            lastEngineName = EnglishNano.engineName
            if text == nil, #available(iOS 26.0, *) {
                lastEngineName = "Apple Speech (English)"
                text = await AppleEnglish.shared.transcribe(audioURL)
            }
        }
        guard let text else { throw failure ?? TranscriberError.emptyTranscript }
        lastTranscriptLanguage = outcome.language.locale
        SpokenLanguage.remember(outcome.language)
        return text
    }
}

extension CohereNanoTranscriber.TranscriberError: NoSpeechError {
    var meansNoSpeech: Bool { self == .emptyTranscript }
}

extension EnglishNano {
    static let app = EnglishNano(guardName: "englishNano", hasRoomToLoad: {
        CohereNanoModelStore.hasRoomToLoadInApp()
    })

    static func prepareInApp() async {
        do {
            try EnglishNanoStore.installBundled()
        } catch {
            print("English speech model didn't unpack: \(error)")
        }
        SpokenLanguageModel.shared.warmUp()
        await app.warmUp()
    }
}

/// Apple Speech in English, for English while Cohere Nano can't run.
@available(iOS 26.0, *)
private actor AppleEnglish {
    static let shared = AppleEnglish()
    private var transcriber: AppleSpeechTranscriber?

    func transcribe(_ audioURL: URL) async -> String? {
        do {
            if transcriber == nil {
                guard let language = await AppleSpeechLanguages.named(SpokenLanguage.english.locale) else { return nil }
                let apple = AppleSpeechTranscriber(language: language)
                try await apple.prepare { _ in }
                transcriber = apple
            }
            let text = try await transcriber?.transcribe(audioURL) ?? ""
            return text.isEmpty ? nil : text
        } catch {
            return nil
        }
    }
}
