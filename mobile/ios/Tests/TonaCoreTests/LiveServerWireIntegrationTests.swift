// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif
import XCTest
@testable import TonaCore

final class LiveServerWireIntegrationTests: XCTestCase {
    private actor RecordingSyncTransport: SyncTransportProtocol {
        private let delegate: TonaHTTPClient
        private(set) var pushResponses: [SyncPushResponse] = []

        init(delegate: TonaHTTPClient) {
            self.delegate = delegate
        }

        func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
            let response = try await delegate.pushSyncOps(request)
            pushResponses.append(response)
            return response
        }

        func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
            try await delegate.pullSyncDelta(since: cursor, epoch: epoch)
        }

        func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
            try await delegate.uploadPendingDocument(filename: filename, data: data)
        }
    }

#if os(macOS) || os(Linux)
    private final class LiveTonaAppProcess: @unchecked Sendable {
        let port: Int
        let baseURL: URL
        let origin: String
        let tokenFile: URL

        private let binaryURL: URL
        private let dataDir: URL
        private let logFile: URL
        private let probeSession: URLSession
        private var process: Process?

        init(binaryPath: String, port: Int, rootDir: URL, probeSession: URLSession) throws {
            self.binaryURL = URL(fileURLWithPath: binaryPath)
            self.port = port
            self.origin = "http://127.0.0.1:\(port)"
            self.baseURL = URL(string: self.origin)!
            self.dataDir = rootDir.appendingPathComponent("tona-data", isDirectory: true)
            let cfgDir = rootDir.appendingPathComponent("tona-cfg", isDirectory: true)
            self.tokenFile = cfgDir.appendingPathComponent("app-token")
            self.logFile = rootDir.appendingPathComponent("tona-app.log")
            self.probeSession = probeSession
            try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: cfgDir, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: logFile.path, contents: nil)
        }

        func start() async throws {
            stop()
            let proc = Process()
            proc.executableURL = binaryURL
            proc.arguments = [
                "--port", String(port),
                "--host", "127.0.0.1",
                "--data-dir", dataDir.path,
                "--token-file", tokenFile.path,
                "--engine-key-file", "none",
                "--engine-control", "off",
            ]
            let logHandle = try FileHandle(forWritingTo: logFile)
            _ = try logHandle.seekToEnd()
            proc.standardOutput = logHandle
            proc.standardError = logHandle
            try proc.run()
            try? logHandle.close()
            self.process = proc
            try await waitForReady(proc)
        }

        func restart() async throws {
            stop()
            try await start()
        }

        func stop() {
            guard let proc = process else { return }
            process = nil
            if proc.isRunning {
                proc.terminate()
                let deadline = ProcessInfo.processInfo.systemUptime + 5.0
                while proc.isRunning && ProcessInfo.processInfo.systemUptime < deadline {
                    Thread.sleep(forTimeInterval: 0.05)
                }
                if proc.isRunning {
                    #if canImport(Darwin)
                    _ = Darwin.kill(proc.processIdentifier, SIGKILL)
                    #elseif canImport(Glibc)
                    _ = Glibc.kill(proc.processIdentifier, SIGKILL)
                    #endif
                }
                proc.waitUntilExit()
            }
        }

        private func waitForReady(_ proc: Process) async throws {
            let deadline = Date().addingTimeInterval(15)
            var probe = URLRequest(url: baseURL.appendingPathComponent("api/session"))
            probe.httpMethod = "GET"
            probe.httpShouldHandleCookies = false
            probe.setValue("1", forHTTPHeaderField: "X-Tona-App")

            while Date() < deadline {
                if !proc.isRunning {
                    let logs = (try? String(contentsOf: logFile, encoding: .utf8)) ?? "(no log)"
                    throw NSError(
                        domain: "LiveServerWireIntegrationTests",
                        code: 10,
                        userInfo: [NSLocalizedDescriptionKey: "tona-app exited early (\(proc.terminationStatus)):\n\(logs)"]
                    )
                }
                if let (_, response) = try? await probeSession.data(for: probe),
                   let http = response as? HTTPURLResponse,
                   (http.statusCode == 401 || http.statusCode == 200),
                   FileManager.default.fileExists(atPath: tokenFile.path) {
                    return
                }
                try await Task.sleep(nanoseconds: 50_000_000)
            }
            let logs = (try? String(contentsOf: logFile, encoding: .utf8)) ?? "(no log)"
            throw NSError(
                domain: "LiveServerWireIntegrationTests",
                code: 11,
                userInfo: [NSLocalizedDescriptionKey: "tona-app did not become ready on \(origin) within 15 s:\n\(logs)"]
            )
        }
    }
#endif

    func testLiveWireProtocolLifecycle() async throws {
#if !(os(macOS) || os(Linux))
        throw XCTSkip("Skipping live wire test: Process requires macOS or Linux.")
#else
        guard let serverBin = ProcessInfo.processInfo.environment["TONA_LIVE_SERVER_BIN"],
              !serverBin.isEmpty else {
            throw XCTSkip("Skipping live wire test: TONA_LIVE_SERVER_BIN is not set.")
        }
        XCTAssertTrue(
            FileManager.default.isExecutableFile(atPath: serverBin),
            "TONA_LIVE_SERVER_BIN is not executable: \(serverBin)"
        )

        let baseTemp = ProcessInfo.processInfo.environment["TONA_LIVE_SERVER_TMPDIR"]
            .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
            ?? FileManager.default.temporaryDirectory
        let rootDir = baseTemp.appendingPathComponent("ios-wire-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: rootDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rootDir) }

        let adminSession = TonaHTTPClient.makeHardenedSession()
        let port = try allocateFreePort()
        let server = try LiveTonaAppProcess(
            binaryPath: serverBin,
            port: port,
            rootDir: rootDir,
            probeSession: adminSession
        )
        defer { server.stop() }

        try await server.start()
        let masterToken = try String(contentsOf: server.tokenFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertEqual(masterToken.count, 64)

        // 1. Mint a real single-use pairing URL via POST /api/session + POST /api/pair/create.
        let adminCookie = try await signInAdmin(baseURL: server.baseURL, origin: server.origin, token: masterToken, session: adminSession)
        let pairURL = try await createPairingURL(baseURL: server.baseURL, origin: server.origin, cookie: adminCookie, session: adminSession)
        let parsed = try PairingURLParser.parse(pairURL)
        XCTAssertEqual(parsed.origin, server.origin)
        XCTAssertNotNil(parsed.token)

        // 2. Pair via real TonaHTTPClient.pair -> POST /api/pair/exchange -> persistent device_token.
        let paired = try await TonaHTTPClient.pair(
            link: parsed,
            serverName: "Live Wire CI",
            deviceName: "iOS Wire CI",
            platform: "ios"
        )
        let deviceToken = try XCTUnwrap(paired.deviceToken, "Expected persistent device_token from /api/pair/exchange.")
        let deviceID = try XCTUnwrap(paired.deviceID, "Expected device_id from /api/pair/exchange.")
        XCTAssertTrue(deviceToken.hasPrefix("tona_dev_"), "Unexpected device token prefix: \(deviceToken)")
        XCTAssertFalse(deviceID.isEmpty)

        let client = TonaHTTPClient(pairedSession: paired)

        // 3. Handshake via real GET /api/devices/info.
        let devicesInfo = try await client.fetchDevicesInfo()
        XCTAssertEqual(devicesInfo.apiVersion, 1)
        XCTAssertEqual(devicesInfo.minClientAPI, 1)
        XCTAssertTrue(devicesInfo.capabilities.contains("sync_v1"))
        XCTAssertTrue(devicesInfo.capabilities.contains("device_tokens_v1"))
        XCTAssertEqual(APICompatibility.evaluateCompatibility(server: devicesInfo.compatibilityInfo), .compatible)

        // 4. Queue todo.upsert, todo.patch, todo.reorder, note.save offline and push via real SyncEngine + TonaHTTPClient.
        let storeDir = rootDir.appendingPathComponent("ios-offline-store", isDirectory: true)
        let store = OfflineWorkspaceStore(directoryURL: storeDir)
        let baseDate = Date()
        let t1 = SyncClock.nowTimestamp(date: baseDate.addingTimeInterval(1))
        let t2 = SyncClock.nowTimestamp(date: baseDate.addingTimeInterval(2))
        let t3 = SyncClock.nowTimestamp(date: baseDate.addingTimeInterval(3))
        let t4 = SyncClock.nowTimestamp(date: baseDate.addingTimeInterval(4))

        let (created, firstOp) = try await store.createTodoOffline(
            title: "Live iOS Todo",
            dueBucket: "today",
            listName: "WireQA",
            timestamp: t1
        )
        let patchedPair = try await store.updateTodoOffline(
            id: created.id,
            request: TodoUpdateRequest(title: "Live iOS Todo Patched", done: true),
            timestamp: t2
        )
        XCTAssertNotNil(patchedPair)
        let reorderedPair = try await store.reorderTodoOffline(
            id: created.id,
            beforeID: created.id,
            afterID: nil,
            timestamp: t3
        )
        let reorderedTodo = try XCTUnwrap(reorderedPair?.0)
        let reorderedKey = try XCTUnwrap(reorderedTodo.sortKey)
        XCTAssertNotEqual(created.sortKey, reorderedKey)

        _ = try await store.saveNoteOffline(
            path: "LiveIOSNote",
            name: "LiveIOSNote",
            text: "# Live iOS Note\nSynced over localhost wire.",
            baseRev: "0",
            timestamp: t4
        )

        let queuedKinds = await store.outbox().map(\.kind)
        XCTAssertEqual(queuedKinds, [.todoUpsert, .todoPatch, .todoReorder, .noteSave])

        let spy = RecordingSyncTransport(delegate: client)
        let engine = SyncEngine(store: store, transport: spy, initialOffline: true)
        await engine.setManualOffline(false)

        let syncedSnap = await engine.snapshot()
        XCTAssertEqual(syncedSnap.syncState, .synced)
        XCTAssertEqual(syncedSnap.pendingCount, 0)

        let pushes = await spy.pushResponses
        XCTAssertEqual(pushes.count, 1)
        let pushResults = pushes[0].results
        XCTAssertEqual(pushResults.count, 4)
        for result in pushResults {
            XCTAssertEqual(result.status, "applied", "Op \(result.opID) failed: \(result.message ?? "")")
        }

        // 5. Verify idempotent replay of the first op returns duplicate.
        let clientID = await store.clientID()
        let replay = try await client.pushSyncOps(SyncPushRequest(clientID: clientID, ops: [firstOp]))
        XCTAssertEqual(replay.results.count, 1)
        XCTAssertEqual(replay.results.first?.status, "duplicate")

        // 6. Pull full snapshot from GET /api/sync?since=0 and verify todo fields, sort_key, and note.
        let pulled = try await client.pullSyncDelta(since: 0)
        XCTAssertGreaterThan(pulled.cursor, 0)
        let syncedTodo = try XCTUnwrap(pulled.todos.first(where: { $0.id == created.id }))
        XCTAssertEqual(syncedTodo.title, "Live iOS Todo Patched")
        XCTAssertTrue(syncedTodo.done)
        XCTAssertEqual(syncedTodo.sortKey, reorderedKey)
        XCTAssertTrue(pulled.notes.contains(where: { $0.path == "LiveIOSNote" }))

        // 7. Restart tona-app on the same data-dir; verify cookie-less Bearer device_token survives restart.
        try await server.restart()
        let cookieLessSession = PairedSession(
            serverName: "Live Wire CI",
            baseURL: server.baseURL,
            cookieHeader: "",
            transport: .lan,
            deviceToken: deviceToken,
            deviceID: deviceID,
            deviceName: "iOS Wire CI"
        )
        let bearerClient = TonaHTTPClient(pairedSession: cookieLessSession)
        XCTAssertTrue(bearerClient.currentSession.cookieHeader.isEmpty)

        // GET /api/todos?view=completed verifies completed todo persisted across restart with Bearer auth only.
        let completedAfterRestart = try await bearerClient.listTodos(view: "completed", listName: nil)
        let persistedTodo = try XCTUnwrap(completedAfterRestart.todos.first(where: { $0.id == created.id }))
        XCTAssertEqual(persistedTodo.title, "Live iOS Todo Patched")
        XCTAssertTrue(persistedTodo.done)

        let postRestartID = UUIDv7.generate()
        let postRestartOp = SyncOperation(
            kind: .todoUpsert,
            entityID: postRestartID,
            clientTS: SyncClock.nowTimestamp(date: baseDate.addingTimeInterval(10)),
            payload: SyncOpPayload(
                title: "Post-restart Bearer todo",
                dueBucket: "today",
                listName: "WireQA",
                done: false
            )
        )
        let postRestartPush = try await bearerClient.pushSyncOps(
            SyncPushRequest(clientID: "ios-wire-ci", ops: [postRestartOp])
        )
        XCTAssertEqual(postRestartPush.results.count, 1)
        XCTAssertEqual(postRestartPush.results.first?.status, "applied")

        let openAfterRestart = try await bearerClient.listTodos(view: "all", listName: nil)
        XCTAssertTrue(
            openAfterRestart.todos.contains(where: { $0.id == postRestartID && $0.title == "Post-restart Bearer todo" })
        )
        XCTAssertTrue(bearerClient.currentSession.cookieHeader.isEmpty)

        // 8. Revoke device via DELETE /api/devices/{id} and assert subsequent Bearer requests return 401.
        let adminCookieAfterRestart = try await signInAdmin(
            baseURL: server.baseURL,
            origin: server.origin,
            token: masterToken,
            session: adminSession
        )
        try await revokeDevice(
            baseURL: server.baseURL,
            origin: server.origin,
            cookie: adminCookieAfterRestart,
            deviceID: deviceID,
            session: adminSession
        )

        let revokedClient = TonaHTTPClient(pairedSession: cookieLessSession)
        await assertUnauthorized("GET /api/todos with revoked device_token") {
            _ = try await revokedClient.listTodos(view: "all", listName: nil)
        }
        let revokedOp = SyncOperation(
            kind: .todoUpsert,
            entityID: UUIDv7.generate(),
            clientTS: SyncClock.nowTimestamp(date: baseDate.addingTimeInterval(11)),
            payload: SyncOpPayload(title: "Should fail", dueBucket: "today")
        )
        await assertUnauthorized("POST /api/sync/push with revoked device_token") {
            _ = try await revokedClient.pushSyncOps(SyncPushRequest(clientID: "ios-wire-ci", ops: [revokedOp]))
        }
#endif
    }

    private func assertUnauthorized(_ label: String, _ block: () async throws -> Void) async {
        do {
            try await block()
            XCTFail("Expected HTTP 401 for \(label), but request succeeded.")
        } catch let err as TonaAPIError {
            XCTAssertEqual(err.statusCode, 401, "Expected 401 for \(label), got \(err.statusCode): \(err.message)")
        } catch {
            XCTFail("Expected TonaAPIError(401) for \(label), got \(error)")
        }
    }

    private func signInAdmin(baseURL: URL, origin: String, token: String, session: URLSession) async throws -> String {
        var req = URLRequest(url: baseURL.appendingPathComponent("api/session"))
        req.httpMethod = "POST"
        req.httpShouldHandleCookies = false
        req.setValue("1", forHTTPHeaderField: "X-Tona-App")
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: ["token": token])

        let (_, response) = try await session.data(for: req)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        XCTAssertTrue((200...299).contains(http.statusCode), "POST /api/session failed with \(http.statusCode)")
        let rawSetCookie = http.value(forHTTPHeaderField: "Set-Cookie") ?? ""
        let cookie = try XCTUnwrap(
            PairingURLParser.extractSessionCookie(from: rawSetCookie),
            "POST /api/session did not return a session cookie."
        )
        return cookie
    }

    private func createPairingURL(baseURL: URL, origin: String, cookie: String, session: URLSession) async throws -> String {
        var req = URLRequest(url: baseURL.appendingPathComponent("api/pair/create"))
        req.httpMethod = "POST"
        req.httpShouldHandleCookies = false
        req.setValue("1", forHTTPHeaderField: "X-Tona-App")
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue(cookie, forHTTPHeaderField: "Cookie")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data("{}".utf8)

        let (data, response) = try await session.data(for: req)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        XCTAssertEqual(http.statusCode, 200, "POST /api/pair/create failed with \(http.statusCode)")
        struct PairCreateResponse: Decodable { let url: String }
        return try JSONDecoder().decode(PairCreateResponse.self, from: data).url
    }

    private func revokeDevice(baseURL: URL, origin: String, cookie: String, deviceID: String, session: URLSession) async throws {
        var req = URLRequest(url: baseURL.appendingPathComponent("api/devices/\(TonaHTTPClient.escapePathSegment(deviceID))"))
        req.httpMethod = "DELETE"
        req.httpShouldHandleCookies = false
        req.setValue("1", forHTTPHeaderField: "X-Tona-App")
        req.setValue(origin, forHTTPHeaderField: "Origin")
        req.setValue(cookie, forHTTPHeaderField: "Cookie")

        let (_, response) = try await session.data(for: req)
        let http = try XCTUnwrap(response as? HTTPURLResponse)
        XCTAssertEqual(http.statusCode, 200, "DELETE /api/devices/\(deviceID) failed with \(http.statusCode)")
    }

    private func allocateFreePort() throws -> Int {
        for _ in 0..<20 {
            #if canImport(Darwin)
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            #else
            let fd = Glibc.socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
            #endif
            guard fd >= 0 else { continue }
            defer {
                #if canImport(Darwin)
                Darwin.close(fd)
                #else
                Glibc.close(fd)
                #endif
            }

            var addr = sockaddr_in()
            #if canImport(Darwin)
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            #endif
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = 0
            addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

            let bindOK: Int32 = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                    #if canImport(Darwin)
                    return Darwin.bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
                    #else
                    return Glibc.bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
                    #endif
                }
            }
            guard bindOK == 0 else { continue }

            var bound = sockaddr_in()
            var len = socklen_t(MemoryLayout<sockaddr_in>.size)
            let nameOK: Int32 = withUnsafeMutablePointer(to: &bound) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                    #if canImport(Darwin)
                    return Darwin.getsockname(fd, sockPtr, &len)
                    #else
                    return Glibc.getsockname(fd, sockPtr, &len)
                    #endif
                }
            }
            guard nameOK == 0 else { continue }
            let port = Int(UInt16(bigEndian: bound.sin_port))
            if port >= 1024 && port != 8662 {
                return port
            }
        }
        throw NSError(
            domain: "LiveServerWireIntegrationTests",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "Could not allocate a free localhost port."]
        )
    }
}
