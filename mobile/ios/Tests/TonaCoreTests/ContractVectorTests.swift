// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

final class ContractVectorTests: XCTestCase {
    private static func vectorData(_ filename: String, filePath: String = #filePath) throws -> Data {
        var dir = URL(fileURLWithPath: filePath).deletingLastPathComponent()
        for _ in 0..<8 {
            let candidate = dir.appendingPathComponent("data/contracts/vectors/\(filename)")
            if FileManager.default.fileExists(atPath: candidate.path) {
                return try Data(contentsOf: candidate)
            }
            let parent = dir.deletingLastPathComponent()
            if parent.path == dir.path {
                break
            }
            dir = parent
        }
        throw NSError(
            domain: "ContractVectorTests",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "Contract vector file not found: \(filename)"]
        )
    }

    // MARK: - API Compatibility Vectors

    private struct APICompatVectorFile: Decodable {
        struct Case: Decodable {
            let name: String
            let clientAPI: Int
            let minServerAPI: Int
            let expectedCapabilities: [String]
            let server: ServerCompatibilityInfo
            let expectedStatus: String
            let expectedMissingCapabilities: [String]
            let expectedMinClientAPI: Int?
            let expectedServerAPI: Int?

            enum CodingKeys: String, CodingKey {
                case name, server
                case clientAPI = "client_api"
                case minServerAPI = "min_server_api"
                case expectedCapabilities = "expected_capabilities"
                case expectedStatus = "expected_status"
                case expectedMissingCapabilities = "expected_missing_capabilities"
                case expectedMinClientAPI = "expected_min_client_api"
                case expectedServerAPI = "expected_server_api"
            }
        }
        let cases: [Case]
    }

    func testAPICompatibilityVectors() throws {
        let data = try Self.vectorData("api_compat_vectors.json")
        let file = try JSONDecoder().decode(APICompatVectorFile.self, from: data)
        XCTAssertFalse(file.cases.isEmpty)

        for tc in file.cases {
            let status = APICompatibility.evaluateCompatibility(
                server: tc.server,
                clientVersion: tc.clientAPI,
                minServerVersion: tc.minServerAPI,
                expectedCapabilities: Set(tc.expectedCapabilities)
            )
            switch tc.expectedStatus {
            case "compatible":
                XCTAssertEqual(status, .compatible, tc.name)
            case "degraded":
                XCTAssertEqual(
                    status,
                    .degraded(missingCapabilities: Set(tc.expectedMissingCapabilities)),
                    tc.name
                )
            case "server_update_required":
                XCTAssertEqual(
                    status,
                    .serverUpdateRequired(
                        serverVersion: tc.server.serverVersion,
                        serverAPI: tc.expectedServerAPI ?? tc.server.apiVersion
                    ),
                    tc.name
                )
            case "app_update_required":
                XCTAssertEqual(
                    status,
                    .appUpdateRequired(minClientAPI: tc.expectedMinClientAPI ?? tc.server.minClientAPI),
                    tc.name
                )
            default:
                XCTFail("Unknown expected_status \(tc.expectedStatus) in \(tc.name)")
            }
        }
    }

    // MARK: - Fractional Index Vectors

    private struct FracIndexVectorFile: Decodable {
        struct ValidityCase: Decodable {
            let key: String
            let valid: Bool
        }
        struct BetweenCase: Decodable {
            let name: String
            let prev: String
            let next: String
            let expected: String
        }
        struct BisectionCase: Decodable {
            let name: String
            let prev: String
            let next: String
            let steps: Int
            let move: String
        }
        let alphabet: String
        let validity: [ValidityCase]
        let between: [BetweenCase]
        let initialCounts: [Int]
        let bisections: [BisectionCase]

        enum CodingKeys: String, CodingKey {
            case alphabet, validity, between, bisections
            case initialCounts = "initial_counts"
        }
    }

    func testFractionalIndexVectors() throws {
        let data = try Self.vectorData("fracindex_vectors.json")
        let file = try JSONDecoder().decode(FracIndexVectorFile.self, from: data)
        XCTAssertEqual(FractionalIndex.alphabet, file.alphabet)

        for tc in file.validity {
            XCTAssertEqual(FractionalIndex.isValid(tc.key), tc.valid, "validity for \(tc.key)")
        }

        for tc in file.between {
            let prev: String? = tc.prev.isEmpty ? nil : tc.prev
            let next: String? = tc.next.isEmpty ? nil : tc.next
            let mid = FractionalIndex.between(prev, next)
            XCTAssertEqual(mid, tc.expected, tc.name)
            XCTAssertTrue(FractionalIndex.isValid(mid), tc.name)
            if !tc.prev.isEmpty { XCTAssertLessThan(tc.prev, mid, tc.name) }
            if !tc.next.isEmpty { XCTAssertLessThan(mid, tc.next, tc.name) }
        }

        for count in file.initialCounts {
            let keys = FractionalIndex.initial(count: count)
            XCTAssertEqual(keys.count, count)
            for idx in keys.indices {
                XCTAssertTrue(FractionalIndex.isValid(keys[idx]))
                if idx > 0 { XCTAssertLessThan(keys[idx - 1], keys[idx]) }
            }
        }

        for bi in file.bisections {
            var lo = bi.prev
            var hi = bi.next
            for _ in 0..<bi.steps {
                let mid = FractionalIndex.between(lo, hi)
                XCTAssertTrue(FractionalIndex.isValid(mid), bi.name)
                XCTAssertLessThan(lo, mid, bi.name)
                XCTAssertLessThan(mid, hi, bi.name)
                if bi.move == "prev" { lo = mid } else { hi = mid }
            }
        }
    }

    // MARK: - Sync Merge and Sorting Vectors

    private struct SyncMergeVectorFile: Decodable {
        struct TSCase: Decodable {
            let name: String
            let a: String
            let b: String
            let expected: Int
        }
        struct ExpectedTodo: Decodable {
            let title: String
            let done: Bool
            let dueDate: String
            let dueBucket: String
            let listName: String
            let sortKey: String
            let subtasks: [TodoSubtask]
            let deleted: Bool
            let syncRev: Int64
            let fieldClocks: [String: String]

            enum CodingKeys: String, CodingKey {
                case title, done, subtasks, deleted
                case dueDate = "due_date"
                case dueBucket = "due_bucket"
                case listName = "list_name"
                case sortKey = "sort_key"
                case syncRev = "sync_rev"
                case fieldClocks = "field_clocks"
            }
        }
        struct MergeCase: Decodable {
            let name: String
            let hasPendingLocal: Bool
            let local: TodoItem
            let remote: TodoItem
            let expected: ExpectedTodo

            enum CodingKeys: String, CodingKey {
                case name, local, remote, expected
                case hasPendingLocal = "has_pending_local"
            }
        }
        struct SortItem: Decodable {
            let id: String
            let sortKey: String
            enum CodingKeys: String, CodingKey {
                case id
                case sortKey = "sort_key"
            }
        }
        struct SortCase: Decodable {
            let name: String
            let items: [SortItem]
            let expectedIDs: [String]
            enum CodingKeys: String, CodingKey {
                case name, items
                case expectedIDs = "expected_ids"
            }
        }

        let timestampComparisons: [TSCase]
        let todoMerges: [MergeCase]
        let todoSorts: [SortCase]

        enum CodingKeys: String, CodingKey {
            case timestampComparisons = "timestamp_comparisons"
            case todoMerges = "todo_merges"
            case todoSorts = "todo_sorts"
        }
    }

    func testSyncMergeAndSortVectors() throws {
        let data = try Self.vectorData("sync_merge_vectors.json")
        let decoder = TonaJSONCoding.makeDecoder()
        let file = try decoder.decode(SyncMergeVectorFile.self, from: data)

        for tc in file.timestampComparisons {
            XCTAssertEqual(SyncMerge.compareTS(tc.a, tc.b), tc.expected, tc.name)
        }

        for tc in file.todoMerges {
            let merged = SyncMerge.mergeTodo(
                local: tc.local,
                remote: tc.remote,
                hasPendingLocal: tc.hasPendingLocal
            )
            XCTAssertEqual(merged.title, tc.expected.title, tc.name)
            XCTAssertEqual(merged.done, tc.expected.done, tc.name)
            XCTAssertEqual(merged.dueDate ?? "", tc.expected.dueDate, tc.name)
            XCTAssertEqual(merged.dueBucket, tc.expected.dueBucket, tc.name)
            XCTAssertEqual(merged.listName ?? "", tc.expected.listName, tc.name)
            XCTAssertEqual(merged.sortKey ?? "", tc.expected.sortKey, tc.name)
            XCTAssertEqual(merged.subtasks, tc.expected.subtasks, tc.name)
            XCTAssertEqual(merged.isDeleted, tc.expected.deleted, tc.name)
            XCTAssertEqual(merged.syncRev ?? 0, tc.expected.syncRev, tc.name)
            XCTAssertEqual(merged.fieldClocks ?? [:], tc.expected.fieldClocks, tc.name)
        }

        for tc in file.todoSorts {
            let todos = tc.items.map { item in
                TodoItem(id: item.id, title: item.id, sortKey: item.sortKey)
            }
            let sortedIDs = SyncMerge.sortTodos(todos).map(\.id)
            XCTAssertEqual(sortedIDs, tc.expectedIDs, tc.name)
        }
    }

    // MARK: - Sync Wire Vectors

    private struct SyncWireVectorFile: Decodable {
        struct PullExpected: Decodable {
            let protocolVersion: Int
            let cursor: Int64
            let epoch: String
            let reset: Bool
            let todoCount: Int
            let deletedTodoIDs: [String]
            let noteCount: Int
            let deletedNotePaths: [String]
            let documentCount: Int
            let deletedDocumentIDs: [String]
            let chatCount: Int
            let deletedChatIDs: [String]

            enum CodingKeys: String, CodingKey {
                case protocolVersion = "protocol_version"
                case cursor, epoch, reset
                case todoCount = "todo_count"
                case deletedTodoIDs = "deleted_todo_ids"
                case noteCount = "note_count"
                case deletedNotePaths = "deleted_note_paths"
                case documentCount = "document_count"
                case deletedDocumentIDs = "deleted_document_ids"
                case chatCount = "chat_count"
                case deletedChatIDs = "deleted_chat_ids"
            }
        }
        struct PullCase: Decodable {
            let name: String
            let payload: SyncPullResponse
            let expected: PullExpected
        }
        struct PushExpected: Decodable {
            let protocolVersion: Int
            let cursor: Int64
            let resultCount: Int
            let conflictOpID: String
            let conflictPath: String
            let conflictNoteRev: Int64
            let rejectedOpID: String
            let rejectedError: String

            enum CodingKeys: String, CodingKey {
                case protocolVersion = "protocol_version"
                case cursor
                case resultCount = "result_count"
                case conflictOpID = "conflict_op_id"
                case conflictPath = "conflict_path"
                case conflictNoteRev = "conflict_note_rev"
                case rejectedOpID = "rejected_op_id"
                case rejectedError = "rejected_error"
            }
        }
        struct PushCase: Decodable {
            let name: String
            let payload: SyncPushResponse
            let expected: PushExpected
        }
        let pullPayloads: [PullCase]
        let pushResponses: [PushCase]

        enum CodingKeys: String, CodingKey {
            case pullPayloads = "pull_payloads"
            case pushResponses = "push_responses"
        }
    }

    func testSyncWireVectors() throws {
        let data = try Self.vectorData("sync_wire_vectors.json")
        let decoder = TonaJSONCoding.makeDecoder()
        let file = try decoder.decode(SyncWireVectorFile.self, from: data)

        for tc in file.pullPayloads {
            let p = tc.payload
            let e = tc.expected
            XCTAssertEqual(p.protocolVersion, e.protocolVersion, tc.name)
            XCTAssertEqual(p.cursor, e.cursor, tc.name)
            XCTAssertEqual(p.epoch, e.epoch, tc.name)
            XCTAssertEqual(p.reset, e.reset, tc.name)
            XCTAssertEqual(p.todos.count, e.todoCount, tc.name)
            XCTAssertEqual(p.todos.filter(\.isDeleted).map(\.id), e.deletedTodoIDs, tc.name)
            XCTAssertEqual(p.notes.count, e.noteCount, tc.name)
            XCTAssertEqual(p.notes.filter { $0.deletedAt != nil }.map(\.path), e.deletedNotePaths, tc.name)
            XCTAssertEqual(p.documents.count, e.documentCount, tc.name)
            XCTAssertEqual(p.documents.filter(\.isDeleted).map(\.id), e.deletedDocumentIDs, tc.name)
            XCTAssertEqual(p.chats.count, e.chatCount, tc.name)
            XCTAssertEqual(p.chats.filter(\.isDeleted).map(\.id), e.deletedChatIDs, tc.name)
        }

        for tc in file.pushResponses {
            let p = tc.payload
            let e = tc.expected
            XCTAssertEqual(p.protocolVersion, e.protocolVersion, tc.name)
            XCTAssertEqual(p.cursor, e.cursor, tc.name)
            XCTAssertEqual(p.results.count, e.resultCount, tc.name)
            let byID = Dictionary(uniqueKeysWithValues: p.results.map { ($0.opID, $0) })
            let conf = try XCTUnwrap(byID[e.conflictOpID], tc.name)
            XCTAssertTrue(conf.isConflictCopy, tc.name)
            XCTAssertEqual(conf.conflictCopy, e.conflictPath, tc.name)
            XCTAssertEqual(conf.resolvedNoteSyncRev, e.conflictNoteRev, tc.name)
            let rej = try XCTUnwrap(byID[e.rejectedOpID], tc.name)
            XCTAssertTrue(rej.isRejected, tc.name)
            XCTAssertEqual(rej.message, e.rejectedError, tc.name)
        }

        let pushReq = SyncPushRequest(clientID: "ios-contract-test", ops: [])
        let encodedPush = try TonaJSONCoding.makeEncoder().encode(pushReq)
        let decodedPush = try decoder.decode(SyncPushRequest.self, from: encodedPush)
        XCTAssertEqual(decodedPush.protocolVersion, SyncProtocol.version)
        XCTAssertEqual(decodedPush.clientID, "ios-contract-test")
    }

    // MARK: - Formula Evaluator Vectors

    private struct FormulaVectorFile: Decodable {
        struct Case: Decodable {
            let name: String
            let expression: String
            let ok: Bool
            let expected: String?
        }
        let core: [Case]
    }

    func testFormulaEvaluatorCoreVectors() throws {
        let data = try Self.vectorData("formula_eval_vectors.json")
        let file = try JSONDecoder().decode(FormulaVectorFile.self, from: data)
        XCTAssertFalse(file.core.isEmpty)

        for tc in file.core {
            let got = FormulaEvaluator.evaluate(tc.expression)
            if tc.ok {
                XCTAssertEqual(got, tc.expected, tc.name)
            } else {
                XCTAssertNil(got, "\(tc.name) should fail but returned \(got ?? "nil")")
            }
        }
    }

    // MARK: - Live Go-to-Mobile Wire Responses

    private struct LiveWireVectorFile: Decodable {
        struct SearchResp: Decodable {
            let hits: [SearchHit]
        }
        struct NotesTreeResp: Decodable {
            let tree: [NoteNode]
        }
        struct Endpoints: Decodable {
            let search: SearchResp
            let documentsList: DocumentListResponse
            let documentDetail: DocumentDetailResponse
            let todosList: TodoListResponse
            let chatDetail: ChatDetail
            let notesTree: NotesTreeResp
            let syncPull: SyncPullResponse

            enum CodingKeys: String, CodingKey {
                case search
                case documentsList = "documents_list"
                case documentDetail = "document_detail"
                case todosList = "todos_list"
                case chatDetail = "chat_detail"
                case notesTree = "notes_tree"
                case syncPull = "sync_pull"
            }
        }
        let endpoints: Endpoints
    }

    func testLiveGoWireResponsesDecodeWithProductionTypes() throws {
        let data = try Self.vectorData("live_wire_responses.json")
        let decoder = TonaJSONCoding.makeDecoder()
        let file = try decoder.decode(LiveWireVectorFile.self, from: data)
        let ep = file.endpoints

        XCTAssertGreaterThanOrEqual(ep.search.hits.count, 3)
        XCTAssertTrue(ep.search.hits.allSatisfy { !$0.src.isEmpty })
        XCTAssertEqual(Set(ep.search.hits.map(\.src)).count, ep.search.hits.count)
        let hitKinds = Set(ep.search.hits.map(\.kind))
        XCTAssertTrue(hitKinds.isSuperset(of: ["note", "document", "chat"]))
        XCTAssertEqual(ep.search.hits.first { $0.kind == "document" }?.src, "doc_contract_pdf_001")

        XCTAssertTrue(ep.documentsList.documents.contains { $0.id == "doc_contract_local_001" && $0.scope == "local" })
        let visibleDocs = ep.documentsList.sharedDocuments
        XCTAssertEqual(visibleDocs.count, 1)
        XCTAssertEqual(visibleDocs[0].origName, "acme-q4-invoice.pdf")
        XCTAssertEqual(visibleDocs[0].pageCount, 3)

        let detail = ep.documentDetail.document
        XCTAssertEqual(detail.origName, "acme-q4-invoice.pdf")
        XCTAssertEqual(detail.pageCount, 3)
        XCTAssertEqual(detail.lineItems?.count, 2)
        XCTAssertEqual(detail.lineItems?.first?.service, "Compute Cluster")

        let noDue = try XCTUnwrap(ep.todosList.todos.first { $0.id == "0194f100-0001-7000-8000-000000000001" })
        XCTAssertEqual(noDue.dueBucket, "none")
        XCTAssertEqual(noDue.effectiveDueText, "")
        XCTAssertEqual(noDue.sortKey, "V")
        XCTAssertFalse((noDue.fieldClocks ?? [:]).isEmpty)
        let dated = try XCTUnwrap(ep.todosList.todos.first { $0.id == "0194f100-0002-7000-8000-000000000002" })
        XCTAssertEqual(dated.dueDate, "2099-12-31")
        XCTAssertEqual(dated.subtasks.count, 1)

        XCTAssertEqual(ep.chatDetail.id, "0123456789abcdef0123456789abcdef")
        XCTAssertEqual(ep.chatDetail.title, "Beacon Architecture Review")
        XCTAssertEqual(ep.chatDetail.messages.count, 2)
        XCTAssertEqual(ep.chatDetail.messages[1].citations?.first?.id, "doc_contract_pdf_001")
        XCTAssertGreaterThan(ep.chatDetail.updated.timeIntervalSince1970, 1_700_000_000)

        XCTAssertTrue(ep.notesTree.tree.contains { $0.path == "Private" && $0.scope == "local" })
        XCTAssertTrue(ep.notesTree.tree.contains { $0.path == "Projects" && $0.virtual == true })
        let flatPages = ep.notesTree.tree.flatMap { $0.flattenedPages() }.map(\.path)
        XCTAssertEqual(flatPages, ["Projects/Roadmap", "Welcome"])

        XCTAssertEqual(ep.syncPull.protocolVersion, 1)
        XCTAssertGreaterThan(ep.syncPull.cursor, 0)
        XCTAssertEqual(ep.syncPull.epoch, "epoch-contract-v1")
        XCTAssertEqual(ep.syncPull.notes.count, 2)
        XCTAssertEqual(ep.syncPull.documents.count, 1)
        XCTAssertEqual(ep.syncPull.chats.count, 1)
        XCTAssertTrue(ep.syncPull.todos.contains { $0.id == "0194f100-0001-7000-8000-000000000001" && $0.dueBucket == "none" })
    }
}
