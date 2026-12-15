import Foundation
#if !os(macOS)
import os
#endif

/// Settings › Labs › Hebrew speech model store: one pinned release asset holding pre-quantized
/// 35 s `int8_pc` Core ML encoder and external-embedding decoder bundles (100% Neural Engine,
/// Apache-2.0, 14 languages + auto-LID). Downloaded and compiled in `HEXMobile` only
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
        var folderName: String { "cohere-nano-" + tag.replacingOccurrences(of: "ios-cohere-nano-", with: "") }

        var compiledEncoderName: String { "CohereNanoEncoder.\(sha256.prefix(16)).mlmodelc" }
        var compiledDecoderName: String { "CohereNanoDecoder.\(sha256.prefix(16)).mlmodelc" }
    }

    /// Private Hugging Face repo whose `production/` folder holds the model the app runs.
    static let updateRepo = "danielsiv/hex-nano-ios"
    static let activeReleaseKey = "hexHebrew.activeRelease"

    /// The model built into this app.
    static let bundledRelease = Release(
        tag: "ios-cohere-nano-hexv4",
        asset: "CohereTranscribe2Nano-hexv4-int8.zip",
        bytes: 420_725_343,
        sha256: "10149d03d91a25057587ae954ebd57e24550c5ee4a790c9763a3da4ede3e7b96"
    )

    /// The installed model to run: the last one `CohereNanoUpdater` installed from `production/`,
    /// or the built-in one. Shared through the App Group so the keyboard loads the same model.
    static var release: Release {
        guard let data = KeyboardBridge.sharedDefaults?.data(forKey: activeReleaseKey),
              let active = try? JSONDecoder().decode(Release.self, from: data) else {
            return bundledRelease
        }
        return active
    }

    static func setActive(_ release: Release) {
        KeyboardBridge.sharedDefaults?.set(try? JSONEncoder().encode(release), forKey: activeReleaseKey)
    }

    static var folderName: String { release.folderName }
    static let encoderPackageName = "CohereNanoEncoder.mlpackage"
    static let decoderPackageName = "CohereNanoDecoder.mlpackage"
    /// Decoder vocabulary: 16,384 stock tokens plus 1,500 Hebrew tokens appended by Hex V4.
    static let vocabSize = 17_884
    static let embedTokensName = "embed_tokens_\(vocabSize)x1024_i8.bin"
    static let embedScalesName = "embed_scales_\(vocabSize)_f16.bin"
    static let ropeCosName = "dec_rope_cos_256x128_f16.bin"
    static let ropeSinName = "dec_rope_sin_256x128_f16.bin"
    static let melFiltersName = "mel_filters_128x257_f32.bin"
    static let tokenizerName = "tokenizer.json"
    static let metadataName = "metadata.json"
    static let licensesName = "LICENSES.md"
    /// Written last, holding `release.sha256`, so neither app nor keyboard loads a partial folder.
    static let completeMarker = ".complete"

    static let sidecarFiles = [
        embedTokensName,
        embedScalesName,
        ropeCosName,
        ropeSinName,
        melFiltersName,
    ]

    static let requiredFiles = sidecarFiles + [
        tokenizerName,
        metadataName,
        licensesName,
    ]

    /// Exact top-level entries permitted in the release zip.
    static let archiveEntries = [
        encoderPackageName,
        decoderPackageName,
    ] + requiredFiles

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
        let decoder: URL
        let embedTokens: URL
        let embedScales: URL
        let ropeCos: URL
        let ropeSin: URL
        let melFilters: URL
        let tokenizer: URL
        let metadata: URL
        let licenses: URL
    }

    /// Returns the installed bundle when both compiled `.mlmodelc` directories, all 5 `.bin`
    /// sidecars, `tokenizer.json`, `metadata.json`, `LICENSES.md`, and (unless overridden) the
    /// `.complete` SHA-256 marker are present.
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
        let encoder = resolveCompiled(
            pinned: release.compiledEncoderName,
            fallback: "CohereNanoEncoder.mlmodelc",
            in: directory,
            allowFallback: !requiresMarker,
            fm: fm
        )
        let decoder = resolveCompiled(
            pinned: release.compiledDecoderName,
            fallback: "CohereNanoDecoder.mlmodelc",
            in: directory,
            allowFallback: !requiresMarker,
            fm: fm
        )
        guard let encoder, let decoder else { return nil }
        for name in requiredFiles {
            guard isRegularFile(directory.appendingPathComponent(name), fm) else { return nil }
        }
        return Installed(
            directory: directory,
            encoder: encoder,
            decoder: decoder,
            embedTokens: directory.appendingPathComponent(embedTokensName),
            embedScales: directory.appendingPathComponent(embedScalesName),
            ropeCos: directory.appendingPathComponent(ropeCosName),
            ropeSin: directory.appendingPathComponent(ropeSinName),
            melFilters: directory.appendingPathComponent(melFiltersName),
            tokenizer: directory.appendingPathComponent(tokenizerName),
            metadata: directory.appendingPathComponent(metadataName),
            licenses: directory.appendingPathComponent(licensesName)
        )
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

    private static func resolveCompiled(
        pinned: String,
        fallback: String,
        in directory: URL,
        allowFallback: Bool,
        fm: FileManager
    ) -> URL? {
        let pinnedURL = directory.appendingPathComponent(pinned, isDirectory: true)
        if isDirectory(pinnedURL, fm) { return pinnedURL }
        guard allowFallback else { return nil }
        let fallbackURL = directory.appendingPathComponent(fallback, isDirectory: true)
        return isDirectory(fallbackURL, fm) ? fallbackURL : nil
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
