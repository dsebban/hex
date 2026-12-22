// The C bridge to cohere-metal (vendor/cohere-metal), compiled into one module
// with its sources by build.rs. Hex picks it as "Cohere Nano (Metal)".
import Foundation

/// Stands in for SwiftPM's `Bundle.module`, which a plain swiftc build has not
/// got: the engine reads its kernels from the folder Hex loads the model from.
struct CohereMetalResources {
    nonisolated(unsafe) static var folder: URL?

    func url(forResource name: String, withExtension ext: String) -> URL? {
        guard let url = Self.folder?.appendingPathComponent("\(name).\(ext)"),
              FileManager.default.fileExists(atPath: url.path) else { return nil }
        return url
    }
}

extension Bundle {
    static var module: CohereMetalResources { CohereMetalResources() }
}

private struct BridgeSegment: Encodable {
    let startMs: Int64
    let endMs: Int64
    let text: String
}

private struct BridgeTranscript: Encodable {
    let text: String
    let segments: [BridgeSegment]
    let words: [BridgeSegment]
}

private func report(_ error: Error, to output: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) {
    output?.pointee = strdup(error.localizedDescription)
}

/// Words grouped into sentences, for callers that want segment times.
private func sentences(_ words: [BridgeSegment]) -> [BridgeSegment] {
    var out: [BridgeSegment] = []
    var open: [BridgeSegment] = []
    func close() {
        guard let first = open.first, let last = open.last else { return }
        out.append(BridgeSegment(startMs: first.startMs, endMs: last.endMs,
                                 text: open.map(\.text).joined(separator: " ")))
        open = []
    }
    for word in words {
        open.append(word)
        if let mark = word.text.last, ".?!…".contains(mark) { close() }
    }
    close()
    return out
}

@_cdecl("hex_cohere_metal_supported")
public func hexCohereMetalSupported() -> Int32 {
    if #available(macOS 26.0, *) { return 1 }
    return 0
}

/// Loads the model in `folder` and runs it once, so the first dictation does
/// not wait for its pipelines.
@_cdecl("hex_cohere_metal_load")
public func hexCohereMetalLoad(
    _ folder: UnsafePointer<CChar>,
    _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    let url = URL(fileURLWithPath: String(cString: folder), isDirectory: true)
    CohereMetalResources.folder = url
    return autoreleasepool {
        do {
            let engine = try Engine(folder: url)
            try engine.keepWarm()
            return Unmanaged.passRetained(engine).toOpaque()
        } catch let failure {
            report(failure, to: error)
            return nil
        }
    }
}

/// Raises the GPU's clocks before a dictation's audio arrives.
@_cdecl("hex_cohere_metal_warm")
public func hexCohereMetalWarm(
    _ session: UnsafeMutableRawPointer,
    _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    let engine = Unmanaged<Engine>.fromOpaque(session).takeUnretainedValue()
    return autoreleasepool {
        do {
            try engine.keepWarm()
            return 1
        } catch let failure {
            report(failure, to: error)
            return 0
        }
    }
}

@_cdecl("hex_cohere_metal_transcribe")
public func hexCohereMetalTranscribe(
    _ session: UnsafeMutableRawPointer,
    _ samples: UnsafePointer<Float>,
    _ count: Int,
    _ language: UnsafePointer<CChar>,
    _ timed: Int32,
    _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutablePointer<CChar>? {
    let engine = Unmanaged<Engine>.fromOpaque(session).takeUnretainedValue()
    let language = String(cString: language)
    let audio = Array(UnsafeBufferPointer(start: samples, count: count))
    return autoreleasepool {
        do {
            // The engine times no words in Chinese or Japanese.
            let times = timed != 0 && language != "zh" && language != "ja"
            let result = try engine.transcribe(audio, language: language, timestamps: times)
            let words = result.words.map {
                BridgeSegment(startMs: Int64(($0.start * 1000).rounded()),
                              endMs: Int64(($0.end * 1000).rounded()), text: $0.text)
            }
            var segments = sentences(words)
            if segments.isEmpty, !result.text.isEmpty {
                segments = [BridgeSegment(startMs: 0, endMs: Int64(count / 16), text: result.text)]
            }
            let json = try JSONEncoder().encode(
                BridgeTranscript(text: result.text, segments: segments, words: words))
            return strdup(String(decoding: json, as: UTF8.self))
        } catch let failure {
            report(failure, to: error)
            return nil
        }
    }
}

@_cdecl("hex_cohere_metal_release")
public func hexCohereMetalRelease(_ session: UnsafeMutableRawPointer) {
    Unmanaged<Engine>.fromOpaque(session).release()
}

@_cdecl("hex_cohere_metal_free_string")
public func hexCohereMetalFreeString(_ string: UnsafeMutablePointer<CChar>?) {
    free(string)
}
