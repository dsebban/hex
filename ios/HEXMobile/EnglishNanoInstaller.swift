import Foundation

nonisolated extension EnglishNanoStore {
    private static let freeSpaceNeeded: Int64 = 700_000_000

    /// Unpacks the model the app ships, once. The app only: the keyboard has no room to.
    static func installBundled(root: URL = CohereNanoModelStore.modelsRoot) throws {
        let fm = FileManager.default
        guard installed(in: root) == nil,
              let archive = Bundle.main.url(forResource: asset, withExtension: nil),
              (KeyboardParakeetDownload.freeBytes() ?? 0) > freeSpaceNeeded else { return }
        try CohereNanoModelStore.prepareRoot(root)
        let staging = root.appendingPathComponent(".\(folderName).unpacking", isDirectory: true)
        let target = root.appendingPathComponent(folderName, isDirectory: true)
        try? fm.removeItem(at: staging)
        defer { try? fm.removeItem(at: staging) }
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        try CleanupV3Archive.unpack(
            archive: archive,
            destination: staging,
            roots: [encoderName, decoderName] + files,
            limits: CleanupV3Archive.Limits(entries: 64, bytes: 600 << 20)
        )
        try? fm.removeItem(at: target)
        try fm.moveItem(at: staging, to: target)
        try Data().write(to: target.appendingPathComponent(completeMarker), options: .atomic)
    }
}
