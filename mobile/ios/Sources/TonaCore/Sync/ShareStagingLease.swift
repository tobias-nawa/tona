// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Marks a share-staging subdirectory as owned by a live share sheet. The pruning of stale staging directories
/// by another sheet skips a leased directory, so a sheet left open for more than an hour keeps its files. The
/// lock lives on a file descriptor, so the system drops it when the extension process ends, even after a crash.
public final class ShareStagingLease: @unchecked Sendable {
    static let fileName = ".lease"

    private var descriptor: Int32

    /// Takes the lease for `directory` (created if missing). Returns nil when another holder has it.
    public init?(directory: URL) {
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let path = directory.appendingPathComponent(Self.fileName).path
        let fd = open(path, O_RDWR | O_CREAT, 0o600)
        guard fd >= 0 else { return nil }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            close(fd)
            return nil
        }
        descriptor = fd
    }

    deinit { release() }

    public func release() {
        guard descriptor >= 0 else { return }
        flock(descriptor, LOCK_UN)
        close(descriptor)
        descriptor = -1
    }

    /// True while a live holder has the lease on `directory`. A directory without a lease file is not leased.
    public static func isLeased(_ directory: URL) -> Bool {
        let path = directory.appendingPathComponent(fileName).path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        if flock(fd, LOCK_SH | LOCK_NB) == 0 {
            flock(fd, LOCK_UN)
            return false
        }
        return true
    }
}
