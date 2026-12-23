import Foundation

/// The English speech model beside the Hebrew one: stock Hex's Cohere Transcribe 2 Nano
/// (`EnglishNanoRuntime`), built into the app as pre-compiled Core ML bundles. `HEXMobile`
/// unpacks it into the App Group once; the app and the keyboard load it from there.
nonisolated enum EnglishNanoStore {
    /// Compiled with `coremlcompiler` from stock Hex's `ios-cohere-nano-v1` release asset.
    static let asset = "CohereNano-en-int8.zip"
    static let folderName = "english-nano-1"
    static let encoderName = "CohereNanoEncoder.mlmodelc"
    static let decoderName = "CohereNanoDecoder.mlmodelc"
    static let files = [
        "embed_tokens_16384x1024_i8.bin", "embed_scales_16384_f16.bin", "dec_rope_cos_256x128_f16.bin",
        "dec_rope_sin_256x128_f16.bin", "mel_filters_128x257_f32.bin", "tokenizer.json",
        "metadata.json", "LICENSES.md",
    ]
    /// Written last, so a folder iOS stopped the app while unpacking is never loaded.
    static let completeMarker = ".complete"
    /// The decoder prompt's `<|en|>`.
    static let englishTokenID: Int32 = 62

    struct Installed: Equatable, Sendable {
        let directory: URL

        var encoder: URL { directory.appendingPathComponent(EnglishNanoStore.encoderName, isDirectory: true) }
        var decoder: URL { directory.appendingPathComponent(EnglishNanoStore.decoderName, isDirectory: true) }
        var embedTokens: URL { directory.appendingPathComponent("embed_tokens_16384x1024_i8.bin") }
        var embedScales: URL { directory.appendingPathComponent("embed_scales_16384_f16.bin") }
        var ropeCos: URL { directory.appendingPathComponent("dec_rope_cos_256x128_f16.bin") }
        var ropeSin: URL { directory.appendingPathComponent("dec_rope_sin_256x128_f16.bin") }
        var melFilters: URL { directory.appendingPathComponent("mel_filters_128x257_f32.bin") }
        var tokenizer: URL { directory.appendingPathComponent("tokenizer.json") }
    }

    static func installed(in root: URL = CohereNanoModelStore.modelsRoot) -> Installed? {
        let directory = root.appendingPathComponent(folderName, isDirectory: true)
        let present = ([completeMarker, encoderName, decoderName] + files).allSatisfy {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
        return present ? Installed(directory: directory) : nil
    }
}

/// The one loaded English model in a process. `HEXMobile` and `HEXKeyboard` each make one, with
/// their own memory rules.
actor EnglishNano {
    static let engineName = "Cohere Nano"

    /// Loads and transcriptions that ended the process, counted apart: a load that works says
    /// nothing about a transcription that doesn't.
    private let loads: ParakeetLoadGuard
    private let runs: ParakeetLoadGuard
    private let hasRoomToLoad: @Sendable () -> Bool
    private let hasRoomToTranscribe: @Sendable (Double) -> Bool
    private var runtime: EnglishNanoRuntime?
    private var loading: Task<EnglishNanoRuntime, Error>?
    private var failed = false
    private var notedLaunch = false
    /// Raised by `release`, so a load that was under way then is dropped.
    private var generation = 0
    /// Why the last dictation went elsewhere, for History.
    private(set) var lastFallback: String?

    init(
        guardName: String,
        inAppGroup: Bool = false,
        hasRoomToLoad: @escaping @Sendable () -> Bool,
        hasRoomToTranscribe: @escaping @Sendable (Double) -> Bool = { _ in true }
    ) {
        let defaults = inAppGroup ? KeyboardBridge.sharedDefaults ?? .standard : .standard
        loads = ParakeetLoadGuard(model: guardName, defaults: defaults)
        runs = ParakeetLoadGuard(model: guardName + "Run", defaults: defaults)
        self.hasRoomToLoad = hasRoomToLoad
        self.hasRoomToTranscribe = hasRoomToTranscribe
    }

    private var isSetAside: Bool { loads.lastLoadWasInterrupted || runs.lastLoadWasInterrupted }

    func warmUp() async {
        if !notedLaunch {
            notedLaunch = true
            loads.noteLaunch()
            runs.noteLaunch()
        }
        guard runtime == nil, loading == nil, !failed, !isSetAside,
              let installed = EnglishNanoStore.installed(), hasRoomToLoad() else { return }
        loads.begin()
        let started = generation
        let task = Task.detached(priority: .utility) { try EnglishNanoRuntime(installed: installed) }
        loading = task
        do {
            let loaded = try await task.value
            if started == generation { runtime = loaded }
        } catch {
            failed = true
            print("English speech model: \(error)")
        }
        loading = nil
        loads.end(loaded: !failed)
    }

    func release() {
        generation += 1
        runtime = nil
    }

    /// The recording's English words, or nil when another engine has to write them. Waits up to
    /// `patience` seconds for a load under way (the first one compiles the model).
    func transcribe(_ url: URL, audioSeconds: Double, patience: TimeInterval) async -> BilingualDictation.Reading? {
        lastFallback = nil
        func fallback(_ reason: String) -> BilingualDictation.Reading? {
            lastFallback = reason
            return nil
        }
        let asked = Date()
        while runtime == nil, loading != nil, Date().timeIntervalSince(asked) < patience {
            try? await Task.sleep(for: .milliseconds(100))
        }
        guard let runtime else {
            return fallback(loading != nil ? "still loading" : isSetAside ? "set aside" : "not loaded")
        }
        guard hasRoomToTranscribe(audioSeconds) else { return fallback("short of memory") }
        runs.begin()
        defer { runs.end(loaded: true) }
        do {
            let transcript = try await Task.detached(priority: .userInitiated) {
                try runtime.transcribe(audioURL: url)
            }.value
            let text = transcript.text.trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty
                ? fallback("heard nothing")
                : BilingualDictation.Reading(text: text, confidence: transcript.confidence)
        } catch {
            return fallback("failed: \(error)")
        }
    }
}
