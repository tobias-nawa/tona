// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class TodoSearchHardeningTests: XCTestCase {
    private final class CapturedBodyBox: @unchecked Sendable {
        private let lock = NSLock()
        private var bodies: [Data] = []

        func append(_ data: Data) {
            lock.lock()
            bodies.append(data)
            lock.unlock()
        }

        func last() -> Data? {
            lock.lock()
            defer { lock.unlock() }
            return bodies.last
        }

        func reset() {
            lock.lock()
            bodies.removeAll()
            lock.unlock()
        }
    }

    private final class NoteSaveMockProtocol: URLProtocol, @unchecked Sendable {
        private static let box = CapturedBodyBox()
        static var lastBody: Data? { box.last() }
        static func reset() { box.reset() }

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            Self.box.append(Self.readBody(from: request))
            let json = #"{"path":"notes/plan","name":"Plan","text":"Updated","rev":"2"}"#
            let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(json.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }

        override func stopLoading() {}

        private static func readBody(from request: URLRequest) -> Data {
            if let body = request.httpBody {
                return body
            }
            guard let stream = request.httpBodyStream else { return Data() }
            stream.open()
            defer { stream.close() }
            var data = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let count = stream.read(&buffer, maxLength: buffer.count)
                if count <= 0 { break }
                data.append(buffer, count: count)
            }
            return data
        }
    }

    override func tearDown() {
        NoteSaveMockProtocol.reset()
        super.tearDown()
    }

    private func makeTempDir() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-todo-search-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRoot(_ filePath: String = #filePath) -> URL {
        URL(fileURLWithPath: filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    func testCachedTodoFindsNonTodayItemsAndExcludesDeletedAndLocal() async throws {
        let dir = makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let todayTodo = TodoItem(id: "t-today", title: "Pay invoice", dueBucket: "today", listName: "Finance")
        let upcomingTodo = TodoItem(id: "t-week", title: "Renew certificate", dueBucket: "week", listName: "Ops")
        let unscheduledTodo = TodoItem(id: "t-none", title: "Read spec", dueBucket: "none", listName: "Backlog")
        let deletedTodo = TodoItem(id: "t-del", title: "Gone", dueBucket: "today", deletedAt: Date())
        let localTodo = TodoItem(id: "t-local", title: "Desktop only", dueBucket: "today", scope: "local")

        try await store.seedIfEmpty(
            todos: [todayTodo, upcomingTodo, unscheduledTodo, deletedTodo, localTodo],
            notes: [],
            documents: [],
            chats: []
        )

        let fetchedWeek = await store.cachedTodo(id: "t-week")
        let fetchedNone = await store.cachedTodo(id: "t-none")
        let fetchedDel = await store.cachedTodo(id: "t-del")
        let fetchedLocal = await store.cachedTodo(id: "t-local")
        let fetchedMissing = await store.cachedTodo(id: "t-missing")

        XCTAssertEqual(fetchedWeek?.id, "t-week")
        XCTAssertEqual(fetchedNone?.id, "t-none")
        XCTAssertNil(fetchedDel)
        XCTAssertNil(fetchedLocal)
        XCTAssertNil(fetchedMissing)
    }

    func testSearchOfflineMatchesTodosAndExcludesDeletedAndLocal() async throws {
        let dir = makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        let visible = TodoItem(
            id: "t-helios",
            title: "Torque-check Helios-9 flange",
            dueBucket: "week",
            dueLabel: "Apr 21",
            listName: "Workshop",
            subtasks: [TodoSubtask(text: "Verify Viton seal", done: false)]
        )
        let deleted = TodoItem(id: "t-del", title: "Helios-9 deleted task", dueBucket: "today", deletedAt: Date())
        let local = TodoItem(id: "t-local", title: "Helios-9 secret local task", dueBucket: "today", scope: "local")

        try await store.seedIfEmpty(
            todos: [visible, deleted, local],
            notes: [],
            documents: [],
            chats: []
        )

        let titleHits = await store.searchOffline(query: "Helios-9", limit: 6)
        XCTAssertEqual(titleHits.map(\.kind), ["todo"])
        XCTAssertEqual(titleHits.map(\.src), ["t-helios"])
        XCTAssertEqual(titleHits.first?.snippet, "Workshop \u{00B7} Apr 21")

        let stepHits = await store.searchOffline(query: "Viton", limit: 6)
        XCTAssertEqual(stepHits.map(\.src), ["t-helios"])

        let listHits = await store.searchOffline(query: "Workshop", limit: 6)
        XCTAssertEqual(listHits.map(\.src), ["t-helios"])
    }

    func testFilterAvailableSearchHitsPrunesDeletedAndLocalTodos() async throws {
        let dir = makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir, cachePersistDebounceNanoseconds: 0)

        try await store.seedIfEmpty(
            todos: [
                TodoItem(id: "t-keep", title: "Keep", dueBucket: "week"),
                TodoItem(id: "t-del", title: "Delete via pull", dueBucket: "today"),
                TodoItem(id: "t-local", title: "Turn local via pull", dueBucket: "today"),
            ],
            notes: [],
            documents: [],
            chats: []
        )

        let delta = SyncPullResponse(
            cursor: 12,
            todos: [
                TodoItem(id: "t-del", title: "Delete via pull", dueBucket: "today", deletedAt: Date()),
                TodoItem(id: "t-local", title: "Turn local via pull", dueBucket: "today", scope: "local"),
            ]
        )
        try await store.applyPullDelta(delta)

        let hits = [
            SearchHit(kind: "todo", src: "t-keep", title: "Keep"),
            SearchHit(kind: "todo", src: "t-del", title: "Delete via pull"),
            SearchHit(kind: "todo", src: "t-local", title: "Turn local via pull"),
        ]
        let filtered = await store.filterAvailableSearchHits(hits)
        XCTAssertEqual(filtered.map(\.src), ["t-keep"])

        let keepHit = hits[0]
        XCTAssertTrue(keepHit.matches(kind: "todo", src: "t-keep"))
        XCTAssertFalse(keepHit.matches(kind: "note", src: "t-keep"))
    }

    func testSaveNotePageUsesLowercaseJSONKeys() async throws {
        NoteSaveMockProtocol.reset()
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [NoteSaveMockProtocol.self]
        let session = PairedSession(
            serverName: "Home",
            baseURL: URL(string: "https://tona.ts.net")!,
            cookieHeader: "tona_app_8667=abc",
            transport: .https
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: URLSession(configuration: config))

        _ = try await client.saveNotePage(path: "notes/plan", text: "Updated", rev: "1")
        let body = try XCTUnwrap(NoteSaveMockProtocol.lastBody)
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: Any])
        XCTAssertEqual(obj["path"] as? String, "notes/plan")
        XCTAssertEqual(obj["text"] as? String, "Updated")
        XCTAssertEqual(obj["rev"] as? String, "1")
        XCTAssertNil(obj["Path"])
        XCTAssertNil(obj["Text"])
        XCTAssertNil(obj["Rev"])
    }

    func testTodoSearchNavigationAndPruningWiringInvariants() throws {
        let root = iosRoot()

        let todosView = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/Views/Todos/TodosView.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(todosView.contains("workspaceVM.cachedTodo(id: id)"))
        XCTAssertTrue(todosView.contains(".navigationDestination(for: TodoItem.self)"))
        XCTAssertTrue(todosView.contains(".id(todo.id)"))
        XCTAssertFalse(todosView.contains("workspaceVM.todos.first(where: { $0.id == todoID })"))

        let vmTodos = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel+Todos.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(vmTodos.contains("public func cachedTodo(id: String) async -> TodoItem?"))
        XCTAssertTrue(vmTodos.contains("removeSearchHit(kind: \"todo\", src: id)"))

        let vm = try String(
            contentsOf: root.appendingPathComponent("Sources/TonaApp/State/WorkspaceViewModel.swift"),
            encoding: .utf8
        )
        let loadTodosStart = try XCTUnwrap(vm.range(of: "public func loadTodos("))
        let loadDocsStart = try XCTUnwrap(
            vm.range(of: "public func loadDocuments(", range: loadTodosStart.upperBound..<vm.endIndex)
        )
        let loadTodosSlice = String(vm[loadTodosStart.lowerBound..<loadDocsStart.lowerBound])
        XCTAssertTrue(loadTodosSlice.contains("await pruneUnavailableSearchHits()"))
    }
}
