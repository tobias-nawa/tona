// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

/// Checks the mirrored todo limits against the shared vectors, so a server change cannot leave iOS queueing input the
/// server rejects.
final class TodoLimitsVectorTests: XCTestCase {
    private struct VectorFile: Decodable {
        let maxTitle: Int
        let maxSubtasks: Int
        let maxListName: Int
        let maxSubtaskText: Int

        enum CodingKeys: String, CodingKey {
            case maxTitle = "max_title"
            case maxSubtasks = "max_subtasks"
            case maxListName = "max_list_name"
            case maxSubtaskText = "max_subtask_text"
        }
    }

    func testTodoLimitsMatchSharedVectors() throws {
        let data = try ContractVectorTests.vectorData("todo_limits_vectors.json")
        let file = try JSONDecoder().decode(VectorFile.self, from: data)
        XCTAssertEqual(TodoLimits.maxTitle, file.maxTitle)
        XCTAssertEqual(TodoLimits.maxSubtasks, file.maxSubtasks)
        XCTAssertEqual(TodoLimits.maxListName, file.maxListName)
        // Subtask text uses the title cap on iOS.
        XCTAssertEqual(TodoLimits.maxTitle, file.maxSubtaskText)
    }
}
