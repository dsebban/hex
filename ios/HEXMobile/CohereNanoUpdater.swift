import Foundation

/// Hex Hebrew pulls the Hebrew model from the private Hugging Face repo
/// `CohereNanoModelStore.updateRepo`. Its `production/manifest.json` names the model to run
/// (`tag`, `asset`, `bytes`, `sha256`, `vocab`). Once a model has loaded, on Wi-Fi, the app reads
/// the manifest; when it names another model it downloads, checks and compiles it into its own
/// folder beside the one in use, then makes it active for the app and keyboard from the next
/// launch. A failed or interrupted update leaves the current model untouched.
@MainActor
enum CohereNanoUpdater {
    /// Info.plist's HFModelToken, from the HF_MODEL_TOKEN build setting (gitignored
    /// HEXMobile/Feedback.local.xcconfig). Without it the app keeps its built-in model.
    static let infoKey = "HFModelToken"

    private struct Manifest: Decodable {
        let tag: String
        let asset: String
        let bytes: Int64
        let sha256: String
        let vocab: Int?
    }

    private static var checked = false

    static var token: String? {
        guard let value = Bundle.main.object(forInfoDictionaryKey: infoKey) as? String,
              value.hasPrefix("hf_") else { return nil }
        return value
    }

    static func checkOnce() {
        guard !checked, let token, SpeechModelDownloadNetwork.shared.isUnmetered == true,
              ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] == nil else { return }
        checked = true
        removeOtherModels()
        Task.detached(priority: .utility) {
            do {
                try await update(token: token)
            } catch {
                print("Hebrew model update: \(error)")
            }
        }
    }

    nonisolated private static func update(token: String) async throws {
        let url = URL(string: "https://huggingface.co/\(CohereNanoModelStore.updateRepo)/resolve/main/production/manifest.json")!
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { return }
        let manifest = try JSONDecoder().decode(Manifest.self, from: data)
        let current = CohereNanoModelStore.release
        // The app's Hebrew model version has this blank ID; another vocabulary needs a new build.
        guard manifest.sha256 != current.sha256,
              (manifest.vocab ?? CohereNanoModelStore.vocabSize) == CohereNanoModelStore.vocabSize else { return }
        let release = CohereNanoModelStore.Release(
            tag: manifest.tag, asset: manifest.asset, bytes: manifest.bytes, sha256: manifest.sha256
        )
        guard release.folderName != current.folderName,
              (KeyboardParakeetDownload.freeBytes() ?? 0) > CohereNanoInstaller.freeSpaceNeeded else { return }
        try await CohereNanoInstaller.install(release: release, fetch: { partial in
            try await CohereNanoInstaller.fetchArchive(release: release, to: partial, token: token)
        })
        CohereNanoModelStore.setActive(release)
        print("Hebrew model update: installed \(release.tag); active from the next launch")
    }

    /// Deletes model folders from earlier releases once the app runs the active one.
    private static func removeOtherModels() {
        let fm = FileManager.default
        let root = CohereNanoModelStore.modelsRoot
        let keep = CohereNanoModelStore.folderName
        for name in (try? fm.contentsOfDirectory(atPath: root.path)) ?? []
        where (name.hasPrefix(CohereNanoModelStore.folderPrefix) || name.hasPrefix(CohereNanoModelStore.legacyFolderPrefix))
            && name != keep {
            try? fm.removeItem(at: root.appendingPathComponent(name, isDirectory: true))
        }
    }
}
