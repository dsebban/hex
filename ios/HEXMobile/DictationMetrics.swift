import Foundation
import UIKit

/// Sends each History entry's counts to Hex Hebrew's metrics endpoint, once: whether text came
/// out, why not, which engine and model, the audio and transcription times, how many characters
/// and what share were Hebrew. Never the words, the audio or anything typed. The endpoint and its
/// key come from Info.plist (`HEX_METRICS_URL`, `HEX_METRICS_KEY` in the gitignored
/// Feedback.local.xcconfig); without them nothing is sent. The keyboard's entries go when the app
/// next runs.
@MainActor
enum DictationMetrics {
    private static var sending = false

    private static func setting(_ key: String) -> String? {
        guard let value = Bundle.main.object(forInfoDictionaryKey: key) as? String,
              !value.isEmpty, !value.hasPrefix("$(") else { return nil }
        return value
    }

    static func sendPending() {
        guard !sending,
              ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] == nil,
              let host = setting("HexMetricsHost"), let key = setting("HexMetricsKey"),
              let url = URL(string: "https://\(host)/events") else { return }
        sending = true
        let context: [String: String] = [
            "build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "",
            "os": UIDevice.current.systemVersion,
            "device": deviceModel(),
        ]
        Task.detached(priority: .utility) {
            defer { Task { @MainActor in sending = false } }
            let pending = Array(DictationHistory.entries().filter { !$0.reported }.prefix(100))
            guard !pending.isEmpty else { return }
            let events: [[String: Any]] = pending.map { entry in
                var event: [String: Any] = context
                event["id"] = entry.id
                event["ts"] = Int(entry.date.timeIntervalSince1970 * 1000)
                event["source"] = entry.source
                event["engine"] = entry.engine
                event["model"] = entry.model ?? ""
                event["language"] = entry.language ?? ""
                event["outcome"] = entry.outcome.rawValue
                event["detail"] = entry.detail ?? ""
                event["audio_s"] = entry.audioSeconds
                event["transcribe_ms"] = entry.transcribeMS
                event["chars"] = entry.text.count
                event["hebrew_share"] = TranscriptScript.hebrewShare(entry.text) ?? -1
                return event
            }
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try? JSONSerialization.data(withJSONObject: ["events": events])
            guard let (_, response) = try? await URLSession.shared.data(for: request),
                  (response as? HTTPURLResponse)?.statusCode == 200 else { return }
            let sent = Set(pending.map(\.id))
            DictationHistory.update { entries in
                for index in entries.indices where sent.contains(entries[index].id) {
                    entries[index].reported = true
                }
            }
        }
    }

    private static func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
    }
}
