// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import TonaCore

extension ContractVectorTests {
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
