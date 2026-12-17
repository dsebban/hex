import CoreML
import Foundation

/// Downloads, verifies and unpacks the Hebrew speech model in `HEXMobile` only (`HEXKeyboard`
/// never performs network requests). The pinned zip downloads to a resumable `.partial`, is
/// verified by exact byte size and streaming SHA-256 before unpacking its pre-compiled
/// `.mlmodelc` bundles, then the `.partial` zip goes and `.complete` is written last.
nonisolated enum CohereNanoInstaller {
    enum InstallError: Error, Equatable, LocalizedError {
        case badStatus(Int)
        case sizeMismatch(got: Int64, expected: Int64)
        case checksumMismatch
        case invalidBundle

        var errorDescription: String? {
            switch self {
            case .badStatus(let status): "speech model download failed with HTTP \(status)"
            case .sizeMismatch(let got, let expected): "downloaded \(got) bytes for the speech model, expected \(expected)"
            case .checksumMismatch: "checksum mismatch for the speech model"
            case .invalidBundle: "the speech model bundle is invalid"
            }
        }
    }

    /// The int8 encoder alone is about 596 MB.
    static let archiveLimits = CleanupV3Archive.Limits(entries: 128, bytes: 1 << 30)
    /// Transient peak during unpack is the zip plus its contents, ~1.2 GB; settled ~650 MB.
    static let freeSpaceNeeded: Int64 = 1_500_000_000

    static func partialURL(for release: CohereNanoModelStore.Release, in root: URL) -> URL {
        root.appendingPathComponent("\(release.asset).partial", isDirectory: false)
    }

    private static func stagingURL(in root: URL) -> URL {
        root.appendingPathComponent(".cohere-nano.unpacking", isDirectory: true)
    }

    @discardableResult
    static func install(
        release: CohereNanoModelStore.Release = CohereNanoModelStore.release,
        root: URL = CohereNanoModelStore.modelsRoot,
        fetch: (URL) async throws -> Void,
        preparing: () -> Void = {}
    ) async throws -> URL {
        let fm = FileManager.default
        try CohereNanoModelStore.prepareRoot(root)
        let target = root.appendingPathComponent(release.folderName, isDirectory: true)
        if CohereNanoModelStore.installed(in: target, release: release, requiresMarker: true) != nil {
            return target
        }

        let partial = partialURL(for: release, in: root)
        if let size = CleanupV3ModelStore.fileSize(of: partial), size > release.bytes {
            try? fm.removeItem(at: partial)
        }
        try await fetch(partial)
        try Task.checkCancellation()
        do {
            try verify(partial, release: release)
        } catch {
            try? fm.removeItem(at: partial)
            throw error
        }
        preparing()

        let staging = stagingURL(in: root)
        try? fm.removeItem(at: staging)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        do {
            try CleanupV3Archive.unpack(
                archive: partial,
                destination: staging,
                roots: CohereNanoModelStore.archiveEntries,
                limits: archiveLimits
            )
            guard CohereNanoModelStore.installed(in: staging, release: release, requiresMarker: false) != nil else {
                throw InstallError.invalidBundle
            }
            try Task.checkCancellation()

            if fm.fileExists(atPath: target.path) {
                try? fm.removeItem(at: target.appendingPathComponent(CohereNanoModelStore.completeMarker))
                try fm.removeItem(at: target)
            }
            try fm.moveItem(at: staging, to: target)
            try Data(release.sha256.utf8).write(
                to: target.appendingPathComponent(CohereNanoModelStore.completeMarker),
                options: .atomic
            )
            try? fm.removeItem(at: partial)
            return target
        } catch {
            try? fm.removeItem(at: staging)
            if !(error is CancellationError) {
                try? fm.removeItem(at: partial)
            }
            throw error
        }
    }

    static func verify(_ archive: URL, release: CohereNanoModelStore.Release) throws {
        let got = CleanupV3ModelStore.fileSize(of: archive) ?? 0
        guard got == release.bytes else {
            throw InstallError.sizeMismatch(got: got, expected: release.bytes)
        }
        guard try CleanupV3ModelStore.sha256(of: archive) == release.sha256 else {
            throw InstallError.checksumMismatch
        }
    }

    /// Removes any in-progress `.partial` download and hidden staging folder, leaving a completed install intact.
    static func removePartial(
        release: CohereNanoModelStore.Release = CohereNanoModelStore.release,
        root: URL = CohereNanoModelStore.modelsRoot
    ) {
        let fm = FileManager.default
        try? fm.removeItem(at: partialURL(for: release, in: root))
        try? fm.removeItem(at: stagingURL(in: root))
    }

    /// Deletes the installed model and any partial/staging files; removes `.complete` first so the
    /// keyboard never sees a half-deleted folder.
    @discardableResult
    static func remove(
        release: CohereNanoModelStore.Release = CohereNanoModelStore.release,
        root: URL = CohereNanoModelStore.modelsRoot
    ) -> Int64 {
        let fm = FileManager.default
        let target = root.appendingPathComponent(release.folderName, isDirectory: true)
        let partial = partialURL(for: release, in: root)
        let staging = stagingURL(in: root)
        let freed = KeyboardParakeetDownload.bytesOnDisk(target)
            + KeyboardParakeetDownload.bytesOnDisk(staging)
            + (CleanupV3ModelStore.fileSize(of: partial) ?? 0)
        try? fm.removeItem(at: target.appendingPathComponent(CohereNanoModelStore.completeMarker))
        for url in [target, staging, partial] {
            try? fm.removeItem(at: url)
        }
        return freed
    }

    /// The release asset ships inside the app, so installing needs no network.
    static var isBundled: Bool {
        Bundle.main.url(forResource: CohereNanoModelStore.release.asset, withExtension: nil) != nil
    }

    static func fetchArchive(
        release: CohereNanoModelStore.Release = CohereNanoModelStore.release,
        to partial: URL,
        session: URLSession = .shared,
        token: String? = nil,
        progress: @escaping @Sendable (Int64, Int64) -> Void = { _, _ in }
    ) async throws {
        // A build that ships the release asset inside the app installs it offline and privately.
        if let bundled = Bundle.main.url(forResource: release.asset, withExtension: nil) {
            let fm = FileManager.default
            try? fm.removeItem(at: partial)
            try fm.copyItem(at: bundled, to: partial)
            progress(release.bytes, release.bytes)
            return
        }
        let offset = CleanupV3ModelStore.fileSize(of: partial) ?? 0
        guard offset < release.bytes else {
            progress(release.bytes, release.bytes)
            return
        }
        var request = URLRequest(url: release.downloadURL)
        if offset > 0 {
            request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
        }
        if let token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let writer = CohereNanoArchiveWriter(url: partial, offset: offset, expected: release.bytes, progress: progress)
        try await writer.run(request, session: session)
    }
}

private nonisolated final class CohereNanoArchiveWriter: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private let url: URL
    private let offset: Int64
    private let expected: Int64
    private let progress: @Sendable (Int64, Int64) -> Void
    private var handle: FileHandle?
    private var written: Int64 = 0
    private var lastReported: Int64 = -1
    private var failure: Error?
    private var continuation: CheckedContinuation<Void, Error>?

    init(url: URL, offset: Int64, expected: Int64, progress: @escaping @Sendable (Int64, Int64) -> Void) {
        self.url = url
        self.offset = offset
        self.expected = expected
        self.progress = progress
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
    }

    func run(_ request: URLRequest, session: URLSession) async throws {
        let task = session.dataTask(with: request)
        task.delegate = self
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                lock.withLock { self.continuation = continuation }
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    /// Hugging Face redirects to a signed CDN address; the token goes only to huggingface.co.
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        var next = request
        if next.url?.host != task.originalRequest?.url?.host {
            next.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(next)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
    ) {
        let status = (response as? HTTPURLResponse)?.statusCode ?? (response.url?.isFileURL == true ? 200 : 0)
        let opened: (Bool, Int64) = lock.withLock {
            guard status == 200 || status == 206, let handle = try? FileHandle(forWritingTo: url) else {
                failure = CohereNanoInstaller.InstallError.badStatus(status)
                return (false, 0)
            }
            let start = status == 206 ? offset : 0
            try? handle.truncate(atOffset: UInt64(start))
            _ = try? handle.seekToEnd()
            written = start
            lastReported = start
            self.handle = handle
            return (true, start)
        }
        if opened.0 && opened.1 > 0 {
            progress(opened.1, expected)
        }
        completionHandler(opened.0 ? .allow : .cancel)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        let report: Int64? = lock.withLock {
            guard let handle else { return nil }
            let next = written + Int64(data.count)
            guard next <= expected else {
                failure = CohereNanoInstaller.InstallError.sizeMismatch(got: next, expected: expected)
                dataTask.cancel()
                return nil
            }
            do {
                try handle.write(contentsOf: data)
            } catch {
                failure = error
                dataTask.cancel()
                return nil
            }
            written = next
            let step = max(Int64(1), expected / 200)
            guard written - lastReported >= step || written == expected else { return nil }
            lastReported = written
            return written
        }
        if let report {
            progress(report, expected)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let (continuation, result): (CheckedContinuation<Void, Error>?, Error?) = lock.withLock {
            try? handle?.close()
            handle = nil
            let continuation = self.continuation
            self.continuation = nil
            return (continuation, failure ?? error)
        }
        if let result {
            continuation?.resume(throwing: result)
        } else {
            continuation?.resume()
        }
    }
}

