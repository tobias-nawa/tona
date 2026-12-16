// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

/// Runs the shared push status vectors against the iOS outbox decision and the mirrored note size cap.
final class SyncPushStatusVectorTests: XCTestCase {
    private struct VectorFile: Decodable {
        struct Status: Decodable {
            let status: String
            let keepInOutbox: Bool

            enum CodingKeys: String, CodingKey {
                case status
                case keepInOutbox = "keep_in_outbox"
            }
        }
        let maxNoteBytes: Int
        let statuses: [Status]

        enum CodingKeys: String, CodingKey {
            case maxNoteBytes = "max_note_bytes"
            case statuses
        }
    }

    func testSyncPushStatusVectors() throws {
        let data = try ContractVectorTests.vectorData("sync_push_status_vectors.json")
        let file = try JSONDecoder().decode(VectorFile.self, from: data)
        XCTAssertFalse(file.statuses.isEmpty)
        XCTAssertEqual(NoteLimits.maxNoteBytes, file.maxNoteBytes)

        for entry in file.statuses {
            let item = SyncPushResultItem(opID: "vector-op", status: entry.status)
            // recordPushResults drops an op only when it is completed or rejected; everything else stays queued.
            let kept = !(item.isCompleted || item.isRejected)
            XCTAssertEqual(kept, entry.keepInOutbox, entry.status)
            XCTAssertEqual(item.isRetry, entry.keepInOutbox, entry.status)
        }

        let unknown = SyncPushResultItem(opID: "vector-op", status: "status-from-a-newer-server")
        XCTAssertTrue(unknown.isRetry)
    }
}
