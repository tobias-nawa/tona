// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import TonaCore

final class AuditA35HardeningTests: XCTestCase {
    override func tearDown() {
        UploadMock.reset()
        super.tearDown()
    }

    private func tempDir() -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-a35-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func iosRoot(_ filePath: String = #filePath) -> URL {
        URL(fileURLWithPath: filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    // MARK: - 1. "+" in query values

    private struct QueryVectors: Decodable {
        struct Case: Decodable {
            let name: String
            let raw: String
            let encoded: String
            let decoded: String
        }
        let cases: [Case]
    }

    /// Decodes a query value the way Go's url.ParseQuery does: '+' is a space, then percent-decoding.
    private func goDecode(_ encoded: String) -> String? {
        encoded.replacingOccurrences(of: "+", with: " ").removingPercentEncoding
    }

    private func makeClient() -> TonaHTTPClient {
        let session = PairedSession(
            serverName: "Home", baseURL: URL(string: "https://tona.ts.net")!, cookieHeader: "tona_app_8667=a",
            transport: .https
        )
        return TonaHTTPClient(pairedSession: session)
    }

    func testQueryValuesRoundTripThroughGoDecoding() throws {
        let data = try ContractVectorTests.vectorData("query_encoding_vectors.json")
        let vectors = try JSONDecoder().decode(QueryVectors.self, from: data)
        XCTAssertFalse(vectors.cases.isEmpty)
        let client = makeClient()
        for tc in vectors.cases {
            XCTAssertEqual(goDecode(tc.encoded), tc.decoded, "vector \(tc.name) is not a valid wire form")
            let request = client.makeRequest(
                path: "/api/documents", method: "GET", queryItems: [URLQueryItem(name: "name", value: tc.raw)]
            )
            let query = try XCTUnwrap(request.url?.query, tc.name)
            XCTAssertTrue(query.hasPrefix("name="), tc.name)
            XCTAssertFalse(query.dropFirst(5).contains("+"), "literal '+' left in query for \(tc.name)")
            XCTAssertEqual(goDecode(String(query.dropFirst(5))), tc.decoded, "case \(tc.name)")
        }
    }

    func testPlusInSearchTermIsEncodedForEveryCaller() throws {
        let client = makeClient()
        let request = client.makeRequest(
            path: "/api/todos", method: "GET",
            queryItems: [URLQueryItem(name: "view", value: "all"), URLQueryItem(name: "list", value: "C++ & Co")]
        )
        let query = try XCTUnwrap(request.url?.query)
        XCTAssertFalse(query.contains("+"))
        XCTAssertTrue(query.contains("C%2B%2B"))
    }

    // MARK: - 2. ATS vs cleartext hosts

    func testLanAndHomeArpaCleartextIsRejected() {
        XCTAssertFalse(PairingURLParser.isPrivateLANHost("box.lan"))
        XCTAssertFalse(PairingURLParser.isPrivateLANHost("nas.home.arpa"))
        XCTAssertTrue(PairingURLParser.isPrivateLANHost("mac.local"))
        XCTAssertThrowsError(try PairingURLParser.parse("http://box.lan:8667/#token=\(String(repeating: "a1", count: 8))")) {
            XCTAssertEqual($0 as? PairingURLError, .publicHTTPBlocked)
        }
    }

    func testEveryCleartextSuffixIsCoveredByAtsInBothPlists() throws {
        let plists = [
            iosRoot().appendingPathComponent("Sources/TonaApp/Info.plist"),
            iosRoot().appendingPathComponent("Sources/TonaShareExtension/Info.plist"),
        ]
        XCTAssertFalse(PairingURLParser.cleartextHostSuffixes.isEmpty)
        for url in plists {
            let data = try Data(contentsOf: url)
            let plist = try XCTUnwrap(
                try PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any]
            )
            let ats = try XCTUnwrap(plist["NSAppTransportSecurity"] as? [String: Any], url.lastPathComponent)
            let localNetworking = ats["NSAllowsLocalNetworking"] as? Bool ?? false
            let exceptions = ats["NSExceptionDomains"] as? [String: Any] ?? [:]
            for suffix in PairingURLParser.cleartextHostSuffixes {
                let host = "box\(suffix)"
                guard PairingURLParser.isPrivateLANHost(host) else { continue }
                let viaLocalNetworking = localNetworking && suffix == ".local"
                let viaException = exceptions.contains { domain, raw in
                    let insecure = (raw as? [String: Any])?["NSExceptionAllowsInsecureHTTPLoads"] as? Bool ?? false
                    return insecure && (host == domain || host.hasSuffix("." + domain))
                }
                XCTAssertTrue(
                    viaLocalNetworking || viaException,
                    "cleartext suffix \(suffix) is accepted by isPrivateLANHost but ATS blocks it (\(url.path))"
                )
            }
        }
    }

    // MARK: - 4. Upload idempotency

    private final class UploadRequestBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [URLRequest] = []

        func append(_ request: URLRequest) {
            lock.lock()
            stored.append(request)
            lock.unlock()
        }

        func snapshot() -> [URLRequest] {
            lock.lock()
            defer { lock.unlock() }
            return stored
        }

        func reset() {
            lock.lock()
            stored.removeAll()
            lock.unlock()
        }
    }

    private final class UploadMock: URLProtocol, @unchecked Sendable {
        private static let requestBox = UploadRequestBox()
        static var requests: [URLRequest] { requestBox.snapshot() }
        static func reset() { requestBox.reset() }
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func startLoading() {
            Self.requestBox.append(request)
            let json = #"{"document":{"id":"d1","state":"filed","orig_name":"a.pdf","title":"A","sender":"","doc_type":"invoice","folder":"Inbox","doc_date":"2026-04-11","amount":"1.00","currency":"EUR"}}"#
            let response = HTTPURLResponse(url: request.url!, statusCode: 201, httpVersion: nil, headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(json.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
        override func stopLoading() {}
    }

    func testUploadSendsIdempotencyKeyAndFiveMinuteTimeout() async throws {
        UploadMock.reset()
        let sharedID = "upload-retry-0001"
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [UploadMock.self]
        let session = PairedSession(
            serverName: "Home", baseURL: URL(string: "https://tona.ts.net")!, cookieHeader: "tona_app_8667=a",
            transport: .https
        )
        let client = TonaHTTPClient(pairedSession: session, urlSession: URLSession(configuration: config))
        _ = try await client.uploadDocument(filename: "a.pdf", data: Data([1]), idempotencyKey: sharedID)
        _ = try await client.uploadDocument(filename: "a.pdf", data: Data([1]), idempotencyKey: sharedID)
        XCTAssertEqual(UploadMock.requests.count, 2)
        for req in UploadMock.requests {
            XCTAssertEqual(req.value(forHTTPHeaderField: "Idempotency-Key"), sharedID)
            XCTAssertGreaterThanOrEqual(req.timeoutInterval, 300)
        }
        _ = try await client.uploadDocument(filename: "a.pdf", data: Data([1]))
        let generated = try XCTUnwrap(UploadMock.requests.last?.value(forHTTPHeaderField: "Idempotency-Key"))
        XCTAssertTrue((8...64).contains(generated.count))
        XCTAssertTrue(generated.allSatisfy { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" })
    }

    func testIdempotencyConflictIsPermanentUploadFailure() {
        let conflict = TonaAPIError(statusCode: 409, code: "idempotency_conflict", message: "different bytes")
        XCTAssertTrue(conflict.isPermanentUploadFailure)
        XCTAssertFalse(TonaAPIError(statusCode: 409, code: "conflict", message: "x").isPermanentUploadFailure)
    }

    private actor KeyRecordingTransport: SyncTransportProtocol {
        var keys: [String] = []
        var failures: [Error]
        init(failures: [Error]) { self.failures = failures }

        func pushSyncOps(_ request: SyncPushRequest) async throws -> SyncPushResponse {
            SyncPushResponse(cursor: 0, results: [])
        }
        func pullSyncDelta(since cursor: Int64, epoch: String?) async throws -> SyncPullResponse {
            SyncPullResponse(cursor: 0, epoch: epoch)
        }
        func uploadPendingDocument(filename: String, data: Data) async throws -> TonaDocument {
            XCTFail("the keyed overload must be used")
            return TonaDocument(id: "x", origName: filename, title: filename, folder: "Inbox", docDate: "", amount: "")
        }
        func uploadPendingDocument(filename: String, data: Data, idempotencyKey: String) async throws -> TonaDocument {
            keys.append(idempotencyKey)
            if !failures.isEmpty { throw failures.removeFirst() }
            return TonaDocument(id: "d", origName: filename, title: filename, folder: "Inbox", docDate: "", amount: "")
        }
    }

    func testQueuedUploadRetriesReuseTheSameKey() async throws {
        let dir = tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir)
        let transport = KeyRecordingTransport(failures: [URLError(.timedOut), URLError(.timedOut)])
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let outcome = try await engine.queueDocumentUpload(filename: "a.pdf", data: Data("%PDF".utf8))
        _ = await engine.syncNow()
        _ = await engine.syncNow()
        let keys = await transport.keys
        XCTAssertEqual(keys.count, 3)
        XCTAssertEqual(Set(keys), [outcome.upload.id])
    }

    func testIdempotencyConflictDropsQueuedUploadWithVisibleError() async throws {
        let dir = tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = OfflineWorkspaceStore(directoryURL: dir)
        let conflict = TonaAPIError(statusCode: 409, code: "idempotency_conflict", message: "different bytes")
        let transport = KeyRecordingTransport(failures: [conflict])
        let engine = SyncEngine(store: store, transport: transport, initialOffline: false)
        let outcome = try await engine.queueDocumentUpload(filename: "a.pdf", data: Data("%PDF".utf8))
        let pending = await store.pendingUploads()
        XCTAssertTrue(pending.isEmpty)
        let disposition = await store.uploadDisposition(id: outcome.upload.id)
        guard case let .rejected(reason) = disposition else { return XCTFail("expected rejected, got \(disposition)") }
        XCTAssertNotNil(reason)
    }

    func testShareExtensionOfflineFallbackKeepsItemKeyThroughInboxDrain() async throws {
        let dir = tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("scan.pdf")
        try Data("%PDF".utf8).write(to: file)
        let item = ShareUploadBatchItem(fileURL: file, filename: "scan.pdf", mimeType: "application/pdf")
        var seenKeys: [String] = []
        let session = PairedSession(
            serverName: "Home", baseURL: URL(string: "http://192.168.1.5:8667")!, cookieHeader: "c=1", transport: .lan
        )
        let summary = await ShareUploadPolicy.processBatch(
            items: [item], unauthorizedMessage: "x", baseDirectory: dir, expectedSession: session
        ) { batchItem in
            seenKeys.append(batchItem.id)
            throw URLError(.timedOut)
        }
        XCTAssertEqual(summary.queuedCount, 1)
        let store = OfflineWorkspaceStore(directoryURL: dir)
        let ingested = try await store.drainShareInbox(
            expectedOrigin: PairingURLParser.originString(for: session.baseURL), expectedDeviceID: session.deviceID
        )
        XCTAssertEqual(ingested.map(\.id), [item.id])
        XCTAssertEqual(seenKeys, [item.id])
    }

    // MARK: - 5. Share extension skipped items

    func testSkippedItemsMessageNamesEveryReasonInBothLanguages() throws {
        XCTAssertNil(ShareSkippedItems().message(language: .en))
        XCTAssertTrue(ShareSkippedItems().allowsAutoClose())
        let skipped = ShareSkippedItems(tooLarge: 2, overCountLimit: 1, unreadable: 3)
        XCTAssertEqual(skipped.total, 6)
        XCTAssertFalse(skipped.allowsAutoClose())
        for language in [AppLanguage.en, .de] {
            let text = try XCTUnwrap(skipped.message(language: language))
            XCTAssertEqual(text.split(separator: "\n").count, 3)
            XCTAssertFalse(text.contains("share."), "missing translation in \(language)")
            XCTAssertFalse(text.contains("{n}"))
        }
        XCTAssertTrue(try XCTUnwrap(skipped.message(language: .en)).contains("2 skipped"))
        XCTAssertTrue(try XCTUnwrap(skipped.message(language: .de)).contains("3 \u{00fc}bersprungen"))
    }
}
