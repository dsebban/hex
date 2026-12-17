import Accelerate
import CoreML
import FluidAudio
import Foundation

/// The Hebrew speech model (`CohereNanoModelStore`): a Hebrew fine-tune of Parakeet TDT 0.6B v3
/// (thewh1teagle/parakeet-tdt-0.6b-v3-he, CC BY 4.0) run by FluidAudio as `AsrModelVersion.hebrew`
/// from pre-compiled `.mlmodelc` bundles, on the CPU and Neural Engine only. No network code and
/// no compilation, so the keyboard can load it too.
nonisolated final class HebrewParakeetRuntime: @unchecked Sendable {
    /// What a transcription did, for History when nothing came out.
    struct Report: Sendable {
        var rms: Float = 0
        var seconds: Double = 0
        var silent = false
        var confidence: Float = 0

        var summary: String {
            String(format: "rms %.5f, %.1f s, %@, confidence %.2f",
                   rms, seconds, silent ? "silent" : "decoded", confidence)
        }
    }

    private let manager: AsrManager

    private init(manager: AsrManager) {
        self.manager = manager
    }

    static func load(installed: CohereNanoModelStore.Installed) async throws -> HebrewParakeetRuntime {
        try Task.checkCancellation()
        let configuration = AsrModels.defaultConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let models = try AsrModels.loadLocal(
            from: installed.directory,
            version: .hebrew,
            configuration: configuration
        )
        try Task.checkCancellation()
        // Mel context across window seams measured 0.15 points better on clips over 15 s.
        let manager = AsrManager(config: ASRConfig(parallelChunkConcurrency: 1, melChunkContext: true))
        try await manager.loadModels(models)
        return HebrewParakeetRuntime(manager: manager)
    }

    func transcribeReporting(audioURL: URL) async throws -> (text: String, report: Report) {
        let samples = try CohereNanoFrontend.loadAudio16kMono(from: audioURL)
        var report = Report(seconds: Double(samples.count) / 16_000)
        if !samples.isEmpty {
            samples.withUnsafeBufferPointer { buf in
                vDSP_rmsqv(buf.baseAddress!, 1, &report.rms, vDSP_Length(buf.count))
            }
        }
        guard !CohereNanoFrontend.isSilent(samples[...]) else {
            report.silent = true
            return ("", report)
        }
        var state = TdtDecoderState.make(decoderLayers: AsrModelVersion.hebrew.decoderLayers)
        let result = try await manager.transcribe(samples, decoderState: &state)
        report.confidence = result.confidence
        return (result.text.trimmingCharacters(in: .whitespacesAndNewlines), report)
    }
}
