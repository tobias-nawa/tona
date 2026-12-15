// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

/// Runs the shared paired-device redaction vectors against `ChatDetail.filteringLocalScope`.
final class PairedRedactionVectorTests: XCTestCase {
    private struct VectorFile: Decodable {
        struct Case: Decodable {
            let name: String
            let input: [ChatMessage]
            let expected: [ChatMessage]
        }
        let cases: [Case]
    }

    private func summary(_ messages: [ChatMessage]) -> [String] {
        messages.map { message in
            let names = (message.attachments ?? []).map(\.name).joined(separator: ",")
            return "\(message.role)|\(message.content)|\(names)"
        }
    }

    func testPairedRedactionVectors() throws {
        let data = try ContractVectorTests.vectorData("paired_redaction_vectors.json")
        let file = try TonaJSONCoding.makeDecoder().decode(VectorFile.self, from: data)
        XCTAssertFalse(file.cases.isEmpty)

        for tc in file.cases {
            let detail = ChatDetail(id: "vector", title: "Vector", messages: tc.input)
            let filtered = detail.filteringLocalScope()
            XCTAssertEqual(summary(filtered.messages), summary(tc.expected), tc.name)
        }
    }
}
