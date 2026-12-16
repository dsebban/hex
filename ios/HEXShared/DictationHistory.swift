import Foundation

/// One dictation, from the app or the keyboard, as History shows it: what came out, or why
/// nothing did, which model made it and how long it took.
nonisolated struct DictationHistoryEntry: Codable, Identifiable, Equatable, Sendable {
    enum Outcome: String, Codable, Sendable {
        case text
        /// Nothing came out: the model heard no words, or the steps after it left nothing.
        case empty
        case failed
    }

    var id: String = UUID().uuidString
    var date: Date = Date()
    /// "app" or "keyboard".
    var source: String
    var engine: String
    /// The Hebrew model's release tag when it dictated.
    var model: String?
    /// The language the text came out in (BCP 47), from its letters when the model detects it.
    var language: String?
    var outcome: Outcome
    var text: String
    /// As the speech model heard it, when the steps after it changed it.
    var raw: String?
    /// Why nothing came out, why another engine took over, or the error.
    var detail: String?
    var audioSeconds: Double
    var transcribeMS: Int
    var hasAudio = false
    /// Sent to Hex's metrics (`DictationMetrics`): never the words or the audio.
    var reported = false
}

/// Every dictation on this iPhone, newest first, in the App Group so the app and the keyboard
/// both add to it. The latest `maxRecordings` keep their audio so History can transcribe them
/// again. Nothing here leaves the iPhone; `DictationMetrics` sends counts and timings only.
nonisolated enum DictationHistory {
    static let maxEntries = 300
    static let maxRecordings = 40

    static var folder: URL? {
        FileManager.default
            .containerURL(forSecurityApplicationGroupIdentifier: KeyboardBridge.appGroup)?
            .appendingPathComponent("DictationHistory", isDirectory: true)
    }

    private static var fileURL: URL? { folder?.appendingPathComponent("entries.json") }

    static func audioURL(for id: String) -> URL? {
        folder?.appendingPathComponent("\(id).wav")
    }

    static func entries() -> [DictationHistoryEntry] {
        guard let fileURL else { return [] }
        var result: [DictationHistoryEntry] = []
        coordinate(fileURL, writing: false) { url in
            result = read(url)
        }
        return result
    }

    /// Adds `entry`. Only a dictation that came out blank or failed keeps its recording (a copy
    /// of `audio`, which stays where it is), so History can transcribe it again.
    static func record(_ entry: DictationHistoryEntry, audio: URL? = nil) {
        guard let folder else { return }
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var entry = entry
        if entry.outcome != .text, let audio, let kept = audioURL(for: entry.id),
           (try? FileManager.default.copyItem(at: audio, to: kept)) != nil {
            entry.hasAudio = true
        }
        update { entries in
            entries.insert(entry, at: 0)
        }
    }

    /// Reads, changes and writes the list under file coordination, so the app and the keyboard
    /// never lose each other's entries, then drops what is past the caps.
    static func update(_ change: (inout [DictationHistoryEntry]) -> Void) {
        guard let fileURL else { return }
        coordinate(fileURL, writing: true) { url in
            var entries = read(url)
            change(&entries)
            if entries.count > maxEntries {
                for gone in entries[maxEntries...] { removeAudio(gone.id) }
                entries.removeLast(entries.count - maxEntries)
            }
            var recordings = 0
            for index in entries.indices where entries[index].hasAudio {
                recordings += 1
                if recordings > maxRecordings {
                    removeAudio(entries[index].id)
                    entries[index].hasAudio = false
                }
            }
            if let data = try? JSONEncoder().encode(entries) {
                try? data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
            }
        }
    }

    static func delete(id: String) {
        update { entries in
            entries.removeAll { $0.id == id }
        }
        removeAudio(id)
    }

    static func clear() {
        update { entries in
            for entry in entries { removeAudio(entry.id) }
            entries.removeAll()
        }
    }

    private static func removeAudio(_ id: String) {
        if let url = audioURL(for: id) { try? FileManager.default.removeItem(at: url) }
    }

    private static func read(_ url: URL) -> [DictationHistoryEntry] {
        guard let data = try? Data(contentsOf: url) else { return [] }
        return (try? JSONDecoder().decode([DictationHistoryEntry].self, from: data)) ?? []
    }

    private static func coordinate(_ url: URL, writing: Bool, _ body: (URL) -> Void) {
        var error: NSError?
        let coordinator = NSFileCoordinator()
        if writing {
            coordinator.coordinate(writingItemAt: url, options: [], error: &error, byAccessor: body)
        } else {
            coordinator.coordinate(readingItemAt: url, options: [], error: &error, byAccessor: body)
        }
    }
}

/// The language a transcript came out in, from its letters: the Hebrew model detects the
/// language itself, so its text says which one it heard.
nonisolated enum TranscriptScript {
    /// The share of letters that are Hebrew, or nil without letters.
    static func hebrewShare(_ text: String) -> Double? {
        var letters = 0
        var hebrew = 0
        for scalar in text.unicodeScalars where scalar.properties.isAlphabetic {
            letters += 1
            if (0x0590...0x05FF).contains(scalar.value) { hebrew += 1 }
        }
        return letters == 0 ? nil : Double(hebrew) / Double(letters)
    }

    /// "he-IL" when most letters are Hebrew, else "en-US"; nil without letters.
    static func language(of text: String) -> String? {
        hebrewShare(text).map { $0 >= 0.5 ? "he-IL" : "en-US" }
    }
}
