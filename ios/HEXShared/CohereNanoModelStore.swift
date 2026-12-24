import Foundation
#if !os(macOS)
import os
#endif

/// The Hebrew speech model store: one pinned release zip holding the pre-compiled Core ML bundles
/// of a Hebrew Parakeet TDT 0.6B v3 fine-tune (int8 encoder, CC BY 4.0) and its 9,206-piece
/// vocabulary, run by `HebrewParakeetRuntime`. Downloaded and unpacked in `HEXMobile` only
/// (`CohereNanoDownload`); `HEXKeyboard` loads what is in the App Group without making network
/// requests or compiling packages.
nonisolated enum CohereNanoModelStore {
    struct Release: Equatable, Sendable, Codable {
        let tag: String
        let asset: String
        let bytes: Int64
        let sha256: String

        var downloadURL: URL {
            #if DEBUG
            if let override = ProcessInfo.processInfo.environment["HEX_COHERE_NANO_URL"],
               let url = URL(string: override), !override.isEmpty {
                return url
            }
            #endif
            return URL(string: "https://huggingface.co/\(CohereNanoModelStore.updateRepo)/resolve/main/production/\(asset)")!
        }

        /// One folder per release, so a new model installs beside the one in use.
        var folderName: String { folderPrefix + tag }
    }

    /// Prefix of every Hebrew model folder; `cohere-nano-` folders are the earlier Cohere model's.
    static let folderPrefix = "hebrew-model-"
    static let legacyFolderPrefix = "cohere-nano-"

    /// Private Hugging Face repo whose `production/` folder holds the model the app runs.
    static let updateRepo = "danielsiv/hex-parakeet-he-ft-coreml"
    /// A new key: releases saved under the Cohere model's key are for another architecture.
    static let activeReleaseKey = "hexHebrew.activeRelease.parakeet"

    /// The model built into this app.
    static let bundledRelease = Release(
        tag: "ios-parakeet-he-ft-1",
        asset: "ParakeetTDT-he-int8.zip",
        bytes: 569_639_968,
        sha256: "78eaafc6b8ae85b5ce30d1a8e772355153f2af58afd52f95764e821b7a3759a3"
    )

    /// The installed model to run: the last one `CohereNanoUpdater` installed from `production/`,
    /// or the built-in one. Shared through the App Group so the keyboard loads the same model.
    static var release: Release {
        release(in: KeyboardBridge.sharedDefaults)
    }

    static func release(in defaults: UserDefaults?) -> Release {
        guard let data = defaults?.data(forKey: activeReleaseKey),
              let active = try? JSONDecoder().decode(Release.self, from: data) else {
            return bundledRelease
        }
        // Upgrade an explicitly saved copy of the previous built-in model too.
        if active.sha256 == "fb67092ffa2c68d22ee30399af964ae8ddeefa56b3d71188fd2fe4d2e164cad0" {
            return bundledRelease
        }
        return active
    }

    static func setActive(_ release: Release) {
        KeyboardBridge.sharedDefaults?.set(try? JSONEncoder().encode(release), forKey: activeReleaseKey)
    }

    static var folderName: String { release.folderName }
    /// The Hebrew vocabulary: v3's 8,192 pieces plus Hebrew ones; also the blank ID.
    static let vocabSize = 9_206
    /// FluidAudio's `ModelNames.ASR` names for the v3 contract.
    static let preprocessorName = "Preprocessor.mlmodelc"
    static let encoderName = "Encoder.mlmodelc"
    static let decoderName = "Decoder.mlmodelc"
    static let jointName = "JointDecisionv3.mlmodelc"
    static let vocabularyName = "parakeet_vocab.json"
    /// Written last, holding `release.sha256`, so neither app nor keyboard loads a partial folder.
    static let completeMarker = ".complete"

    static let modelBundles = [preprocessorName, encoderName, decoderName, jointName]

    /// Exact top-level entries permitted in the release zip.
    static let archiveEntries = modelBundles + [vocabularyName]

    /// Override folder for local testing (`HEX_COHERE_NANO_DIR`), bypassing the App Group.
    static var overrideDirectory: URL? {
        #if DEBUG
        if let override = ProcessInfo.processInfo.environment["HEX_COHERE_NANO_DIR"], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
        }
        #endif
        return nil
    }

    static var modelsRoot: URL { SpeechModelStore.root }

    static var directory: URL {
        overrideDirectory ?? modelsRoot.appendingPathComponent(folderName, isDirectory: true)
    }

    /// Creates `root`, excluded from iCloud/iTunes backups.
    static func prepareRoot(_ root: URL = modelsRoot) throws {
        var folder = root
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? folder.setResourceValues(values)
    }

    struct Installed: Equatable, Sendable {
        let directory: URL
        let encoder: URL
    }

    /// Returns the installed bundle when all four compiled `.mlmodelc` directories, the vocabulary
    /// and (unless overridden) the `.complete` SHA-256 marker are present.
    static func installed(
        in directory: URL = directory,
        release: Release = release,
        requiresMarker: Bool = overrideDirectory == nil
    ) -> Installed? {
        let fm = FileManager.default
        if requiresMarker {
            guard let marker = try? String(
                contentsOf: directory.appendingPathComponent(completeMarker),
                encoding: .utf8
            ), marker.trimmingCharacters(in: .whitespacesAndNewlines) == release.sha256 else {
                return nil
            }
        }
        guard modelBundles.allSatisfy({ isDirectory(directory.appendingPathComponent($0, isDirectory: true), fm) }),
              isRegularFile(directory.appendingPathComponent(vocabularyName), fm) else {
            return nil
        }
        return Installed(directory: directory, encoder: directory.appendingPathComponent(encoderName, isDirectory: true))
    }

    static func isInstalled(
        in directory: URL = directory,
        release: Release = release,
        requiresMarker: Bool = overrideDirectory == nil
    ) -> Bool {
        installed(in: directory, release: release, requiresMarker: requiresMarker) != nil
    }

    // MARK: - Hardware Gates

    /// Memory required to load in `HEXMobile` (1,000 MiB). `available == 0` (simulator/unbounded) passes.
    static let appLoadMemory: UInt64 = 1_000 << 20
    /// 8 GB+ iPhones only inside `HEXKeyboard` to avoid 6 GB (131 MB limit) jetsam spikes.
    static let minimumKeyboardPhysicalMemory: UInt64 = 7_000_000_000

    static func currentAvailableMemory() -> UInt64 {
        #if os(macOS)
        return 0
        #else
        return UInt64(max(0, os_proc_available_memory()))
        #endif
    }

    static func hasRoomToLoadInApp(available: UInt64 = currentAvailableMemory()) -> Bool {
        available == 0 || available >= appLoadMemory
    }

    static func isKeyboardEligible(physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> Bool {
        physicalMemory >= minimumKeyboardPhysicalMemory
    }

    private static func isDirectory(_ url: URL, _ fm: FileManager) -> Bool {
        var isDir: ObjCBool = false
        return fm.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
    }

    private static func isRegularFile(_ url: URL, _ fm: FileManager) -> Bool {
        var isDir: ObjCBool = false
        return fm.fileExists(atPath: url.path, isDirectory: &isDir) && !isDir.boolValue
    }
}

/// Settings › Labs › Hebrew speech model preferences in the shared App Group so both
/// `HEXMobile` and `HEXKeyboard` read them. **OFF by default.**
nonisolated struct CohereNanoSettings {
    // A new key so this build starts on even where the stock Labs switch was left off.
    static let enabledKey = "experiments.cohereNano.hexHebrew"
    static let keyboardStateKey = "experiments.cohereNano.keyboardState"
    static let keyboardStateAtKey = "experiments.cohereNano.keyboardStateAt"
    static let keyboardNoteKey = "experiments.cohereNano.keyboardNote"
    static let launchArgument = "--experiment-cohere-nano"

    /// Auto-LID token ID (`<|unklang|>`), covering all 14 languages automatically.
    static let autoLanguageTokenID: Int32 = 21

    /// Supported ISO 639-1 base language codes (14) mapped to their decoder prompt token IDs.
    static let languageTokenIDs: [String: Int32] = [
        "ar": 28,
        "de": 76,
        "el": 77,
        "en": 62,
        "es": 169,
        "fr": 69,
        // Hex V4 is trained on Hebrew; `iw` is the legacy code some locales still report.
        "he": 83,
        "iw": 83,
        "it": 97,
        "ja": 98,
        "ko": 110,
        "nl": 60,
        "pl": 148,
        "pt": 149,
        "vi": 194,
        "zh": 50,
    ]

    static let supportedLanguages: Set<String> = Set(languageTokenIDs.keys)

    enum KeyboardState: String, Equatable, Sendable {
        case preparing
        case ready
        case unavailable
    }

    private let defaults: UserDefaults?

    init(defaults: UserDefaults? = KeyboardBridge.sharedDefaults) {
        self.defaults = defaults
    }

    /// Hex Hebrew: on unless the user turns it off.
    var isEnabled: Bool {
        get { defaults.map { $0.object(forKey: Self.enabledKey) as? Bool ?? true } ?? false }
        nonmutating set { defaults?.set(newValue, forKey: Self.enabledKey) }
    }

    /// Explicitly set to `false` (as opposed to unreadable App Group before first unlock).
    var isTurnedOff: Bool {
        defaults?.object(forKey: Self.enabledKey) as? Bool == false
    }

    var keyboardState: (state: KeyboardState, at: Date)? {
        guard let raw = defaults?.string(forKey: Self.keyboardStateKey),
              let state = KeyboardState(rawValue: raw) else {
            return nil
        }
        let at = defaults?.double(forKey: Self.keyboardStateAtKey) ?? 0
        return (state, Date(timeIntervalSince1970: at))
    }

    var keyboardNote: String? {
        defaults?.string(forKey: Self.keyboardNoteKey)
    }

    func setKeyboardState(_ state: KeyboardState?, note: String? = nil, now: Date = Date()) {
        if let state {
            defaults?.set(state.rawValue, forKey: Self.keyboardStateKey)
            defaults?.set(now.timeIntervalSince1970, forKey: Self.keyboardStateAtKey)
        } else {
            defaults?.removeObject(forKey: Self.keyboardStateKey)
            defaults?.removeObject(forKey: Self.keyboardStateAtKey)
        }
        if let note {
            defaults?.set(note, forKey: Self.keyboardNoteKey)
        } else {
            defaults?.removeObject(forKey: Self.keyboardNoteKey)
        }
    }

    static func tokenID(for identifier: String?) -> Int32? {
        guard let identifier,
              let code = Locale(identifier: identifier).language.languageCode?.identifier.lowercased() else {
            return nil
        }
        return languageTokenIDs[code]
    }

    /// Resolves the language identifier and prompt token ID for the current dictation language:
    /// - Automatic (no explicit dictation language pinned): returns `(effective ?? "en-US", 21)`
    ///   (auto-LID across all 14 languages).
    /// - Explicit supported language: returns `(picked, tokenID)`.
    /// - Explicit unsupported language (e.g. `ru`, `sv`, `tr`, `hi`): returns `nil` so Hex falls
    ///   back cleanly to its usual engine.
    static func resolvedLanguage(
        settings: LanguageSettings = LanguageSettings(),
        preferred: [String] = Locale.preferredLanguages
    ) -> (identifier: String, tokenID: Int32)? {
        if let picked = settings.dictationLanguage {
            guard tokenID(for: picked) != nil else { return nil }
            // Hex Hebrew always auto-detects, so Hebrew and English switch mid-dictation.
            return (picked, autoLanguageTokenID)
        }
        let effective = settings.effectiveDictationLanguage ?? preferred.first ?? "en-US"
        return (effective, autoLanguageTokenID)
    }

    func applyLaunchArguments(_ arguments: [String] = ProcessInfo.processInfo.arguments) {
        if arguments.contains(Self.launchArgument) {
            isEnabled = true
        }
    }
}
