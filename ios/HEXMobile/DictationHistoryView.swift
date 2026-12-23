import SwiftUI
import UIKit

/// History: every dictation on this iPhone, from the app and the keyboard, newest first, with
/// what came out or why nothing did. Tap to copy; a blank or failed one keeps its recording, so
/// Transcribe again can read it with the Hebrew/English model.
struct DictationHistoryView: View {
    let dictation: DictationController
    @State private var entries: [DictationHistoryEntry] = []
    @State private var copiedID: String?
    @State private var retrying: String?
    @State private var confirmingClear = false

    var body: some View {
        List {
            if entries.isEmpty {
                Text("No dictations yet")
                    .foregroundStyle(.secondary)
            }
            ForEach(entries) { entry in
                row(entry)
                    .swipeActions {
                        Button("Delete", role: .destructive) {
                            DictationHistory.delete(id: entry.id)
                            reload()
                        }
                    }
            }
        }
        .navigationTitle("History")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            if !entries.isEmpty {
                Button("Clear") { confirmingClear = true }
            }
        }
        .confirmationDialog("Clear all of History?", isPresented: $confirmingClear, titleVisibility: .visible) {
            Button("Clear History", role: .destructive) {
                DictationHistory.clear()
                reload()
            }
        }
        .onAppear(perform: reload)
        .refreshable { reload() }
    }

    private func row(_ entry: DictationHistoryEntry) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text(entry.date, format: .dateTime.month(.abbreviated).day().hour().minute())
                Text("·")
                Text(entry.source == "keyboard" ? "Keyboard" : "App")
                if let language = entry.language {
                    Text("·")
                    Text(language.hasPrefix("he") ? "Hebrew" : "English")
                }
                Spacer()
                Text(String(format: "%.1f s → %.1f s", entry.audioSeconds, Double(entry.transcribeMS) / 1000))
                    .monospacedDigit()
            }
            .font(.caption)
            .foregroundStyle(.secondary)

            if entry.outcome == .text {
                let hebrew = entry.language?.hasPrefix("he") == true
                Text(entry.text)
                    .multilineTextAlignment(hebrew ? .trailing : .leading)
                    .frame(maxWidth: .infinity, alignment: hebrew ? .trailing : .leading)
                    .contentShape(Rectangle())
                    .onTapGesture {
                        UIPasteboard.general.string = entry.text
                        copiedID = entry.id
                    }
                if copiedID == entry.id {
                    Text("Copied").font(.caption).foregroundStyle(.green)
                }
            } else {
                Text(entry.outcome == .empty ? "Nothing came out" : "Dictation failed")
                    .foregroundStyle(.red)
            }

            Text([entry.engine, entry.model, entry.detail].compactMap { $0 }.joined(separator: " · "))
                .font(.caption2)
                .foregroundStyle(.secondary)

            if entry.hasAudio {
                Button(retrying == entry.id ? "Transcribing…" : "Transcribe again") {
                    transcribeAgain(entry)
                }
                .font(.callout)
                .disabled(retrying != nil)
            }
        }
        .padding(.vertical, 4)
    }

    private func reload() {
        entries = DictationHistory.entries()
    }

    private func transcribeAgain(_ entry: DictationHistoryEntry) {
        guard let url = DictationHistory.audioURL(for: entry.id) else { return }
        retrying = entry.id
        let transcriber = dictation.transcriber
        Task {
            defer { retrying = nil }
            let started = Date()
            var text = ""
            var detail: String
            do {
                text = try await transcriber.transcribe(url)
                detail = "transcribed again" + (await transcriber.lastReport.map { " (\($0))" } ?? "")
            } catch {
                let report = await transcriber.lastReport
                detail = "again: \(EmptyCapture.endsQuietly(error) ? "heard no words" : "\(error)")"
                    + (report.map { " (\($0))" } ?? "")
            }
            let again = DictationHistoryEntry(
                source: entry.source,
                engine: transcriber.engine.displayName,
                model: transcriber.engine == .cohereNano ? CohereNanoModelStore.release.tag : nil,
                language: TranscriptScript.language(of: text),
                outcome: text.isEmpty ? .empty : .text,
                text: text,
                detail: detail,
                audioSeconds: entry.audioSeconds,
                transcribeMS: Int(Date().timeIntervalSince(started) * 1000)
            )
            await Task.detached { DictationHistory.record(again) }.value
            DictationMetrics.sendPending()
            reload()
        }
    }
}
