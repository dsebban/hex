import Foundation
import Observation
import SwiftUI

/// Settings › Labs › Speech model: Cohere Nano (Metal). Cohere Transcribe 2.0 Nano on
/// cohere-metal (vendor/cohere-metal, MIT), a GPU engine for iOS 26 and later, in Hex's own
/// process; the keyboard keeps its usual engine. The weights are the ones the Mac app downloads
/// (`COHERE_METAL_NANO_ARTIFACT` in src/transcription/artifacts.rs); the small files that
/// describe them ship in the app.
nonisolated enum CohereMetalModel {
    static let url = URL(string: "https://github.com/dsebban/hex/releases/download/cohere-metal-nano-q8q4-1/cohere-transcribe-2.0-nano-metal-q8q4.bin")!
    static let loadGuardModel = "cohereMetal"
    static let bytes: Int64 = 484_884_480
    static let sha256 = "611d35c61de34ddea2b4671a5b60ee4dd01d93dd563df1a953e6f509bd55629e"
    /// vendor/cohere-metal/nano-q8q4, in the app bundle.
    static let resources = "nano-q8q4"
    static let descriptions = ["index.json", "vocab.json", "alignment.json"]

    /// Automatic hears all of these. No Hebrew.
    static let languages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]

    static var directory: URL {
        SpeechModelStore.root.appendingPathComponent("cohere-metal-nano-q8q4", isDirectory: true)
    }

    static var weights: URL { directory.appendingPathComponent("weights.bin") }
    static var partial: URL { directory.appendingPathComponent("weights.bin.partial") }

    /// The weights take their name only once their checksum matched.
    static var isInstalled: Bool {
        CleanupV3ModelStore.fileSize(of: weights) == bytes
    }

    static var isSupported: Bool {
        if #available(iOS 26.0, *) { return true }
        return false
    }

    /// The code the engine takes for the dictation language: "auto" for Automatic, nil for a
    /// language it doesn't know.
    static func language(settings: LanguageSettings = LanguageSettings()) -> String? {
        guard let picked = settings.dictationLanguage else { return "auto" }
        guard let code = Locale(identifier: picked).language.languageCode?.identifier,
              languages.contains(code) else { return nil }
        return code
    }

    static func install(progress: @escaping @Sendable (Int64, Int64) -> Void) async throws {
        try CohereNanoModelStore.prepareRoot(directory)
        let offset = CleanupV3ModelStore.fileSize(of: partial) ?? 0
        if offset < bytes {
            var request = URLRequest(url: url)
            if offset > 0 {
                request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
            }
            try await CohereNanoArchiveWriter(url: partial, offset: offset, expected: bytes, progress: progress)
                .run(request, session: .shared)
        }
        try Task.checkCancellation()
        guard CleanupV3ModelStore.fileSize(of: partial) == bytes,
              try CleanupV3ModelStore.sha256(of: partial) == sha256 else {
            try? FileManager.default.removeItem(at: partial)
            throw CohereNanoInstaller.InstallError.checksumMismatch
        }
        try? FileManager.default.removeItem(at: weights)
        try FileManager.default.moveItem(at: partial, to: weights)
    }

    /// Puts this build's descriptions beside the weights, as the engine reads them.
    static func layOut() throws -> URL {
        for name in descriptions {
            guard let source = Bundle.main.url(forResource: name, withExtension: nil, subdirectory: resources) else {
                throw CocoaError(.fileNoSuchFile)
            }
            try Data(contentsOf: source).write(to: directory.appendingPathComponent(name), options: .atomic)
        }
        return directory
    }

    static func remove() {
        try? FileManager.default.removeItem(at: directory)
    }
}

/// Labs › Speech model: which model Hex dictates with in place of its usual one.
nonisolated enum LabsSpeechModel: CaseIterable {
    case hebrewParakeet
    case cohereMetal
    case usual

    static let cohereMetalKey = "experiments.cohereMetal"

    static var isCohereMetal: Bool {
        KeyboardBridge.sharedDefaults?.bool(forKey: cohereMetalKey) ?? false
    }

    static var current: LabsSpeechModel {
        if isCohereMetal { return .cohereMetal }
        return CohereNanoSettings().isEnabled ? .hebrewParakeet : .usual
    }

    static var choices: [LabsSpeechModel] {
        allCases.filter { $0 != .cohereMetal || CohereMetalModel.isSupported }
    }

    var label: String {
        switch self {
        case .hebrewParakeet: String(localized: "Hebrew and English")
        case .cohereMetal: String(localized: "Cohere Nano (Metal)")
        case .usual: String(localized: "Hex’s usual model")
        }
    }

    var detail: String {
        switch self {
        case .hebrewParakeet:
            String(localized: "Hears which one you speak, in the app and the keyboard. Hebrew Parakeet writes Hebrew and Cohere Nano writes English.")
        case .cohereMetal:
            String(localized: "English and 13 more languages, without Hebrew. Runs while Hex is open. In the background Apple Speech takes over, and the keyboard keeps its usual model.")
        case .usual:
            String(localized: "The model picked in Dictation settings.")
        }
    }
}

/// The download of Cohere Nano (Metal), shown under Labs › Speech model.
@MainActor
@Observable
final class CohereMetalDownload {
    static let shared = CohereMetalDownload()

    enum State: Equatable {
        case idle
        case waitingForWiFi
        case downloading(Double)
        case failed(String)
    }

    private(set) var state = State.idle
    private(set) var isInstalled = CohereMetalModel.isInstalled
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var watching = false

    /// Starts or resumes the download while the model is picked and missing: at once with
    /// `anyConnection`, else on Wi-Fi.
    func startIfNeeded(anyConnection: Bool = false) {
        guard LabsSpeechModel.isCohereMetal, !isInstalled, task == nil,
              ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] == nil else { return }
        let network = SpeechModelDownloadNetwork.shared
        network.watch()
        if !watching {
            watching = true
            network.observe { [weak self] unmetered in
                if unmetered { self?.startIfNeeded() }
            }
        }
        guard anyConnection || network.isUnmetered == true else {
            state = .waitingForWiFi
            return
        }
        let needed = CohereMetalModel.bytes + 200_000_000
        if let free = KeyboardParakeetDownload.freeBytes(), free < needed {
            state = .failed(String(localized: "Free up \(KeyboardParakeetDownload.format(needed)) to download Cohere Nano."))
            return
        }
        state = .downloading(0)
        task = Task { [weak self] in
            do {
                try await CohereMetalModel.install { received, total in
                    Task { @MainActor in
                        guard let self, self.task != nil, total > 0 else { return }
                        self.state = .downloading(Double(received) / Double(total))
                    }
                }
                guard let self, !Task.isCancelled else { return }
                self.task = nil
                self.state = .idle
                self.isInstalled = true
                DictationController.shared.cohereMetalChanged()
            } catch {
                guard let self, !Task.isCancelled else { return }
                print("cohere-metal: download stopped: \(error)")
                self.task = nil
                self.state = .failed(String(localized: "Cohere Nano didn't download. Check your connection and try again."))
            }
        }
    }

    /// Another model was picked: the download stops, and what it has stays to resume from.
    func stop() {
        task?.cancel()
        task = nil
        state = .idle
    }

    func fail(_ message: String) {
        state = .failed(message)
    }

    func retry() {
        ParakeetLoadGuard(model: CohereMetalModel.loadGuardModel).forget()
        state = .idle
        if isInstalled {
            DictationController.shared.cohereMetalChanged()
        } else {
            startIfNeeded(anyConnection: true)
        }
    }

    func remove() {
        stop()
        CohereMetalModel.remove()
        isInstalled = false
    }
}

/// The download's state and its one action, under Labs › Speech model.
struct CohereMetalStatus: View {
    let download: CohereMetalDownload
    var onRemove: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(line)
                .font(.footnote)
                .foregroundStyle(HexTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("cohere-metal-status")
            if case .downloading(let share) = download.state {
                ProgressView(value: min(1, max(0, share)))
                    .tint(HexTheme.textBase)
                    .accessibilityLabel(String(localized: "Download progress"))
            }
            HStack(spacing: 12) {
                switch download.state {
                case .waitingForWiFi:
                    Button("Use mobile data") { download.startIfNeeded(anyConnection: true) }
                case .failed:
                    Button("Try again") { download.retry() }
                case .idle where download.isInstalled:
                    Button("Remove (\(KeyboardParakeetDownload.wholeMegabytes(CohereMetalModel.bytes)))", action: onRemove)
                case .idle, .downloading:
                    EmptyView()
                }
            }
            .font(.subheadline.weight(.medium))
            .foregroundStyle(HexTheme.textBase)
            .buttonStyle(MultilingualStatusButtonStyle())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 16)
        .padding(.bottom, 10)
    }

    private var line: String {
        switch download.state {
        case .waitingForWiFi: String(localized: "Waiting for Wi-Fi")
        case .downloading: String(localized: "Downloading…")
        case .failed(let message): message
        case .idle where download.isInstalled: String(localized: "Ready in app")
        case .idle:
            String(localized: "Not downloaded · \(KeyboardParakeetDownload.wholeMegabytes(CohereMetalModel.bytes))")
        }
    }
}
