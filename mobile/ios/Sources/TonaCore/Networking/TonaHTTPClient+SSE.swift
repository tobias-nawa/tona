// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

extension TonaHTTPClient {
    internal func runSSEStream(
        chatID: String,
        content: String,
        attachments: [ChatAttachment],
        continuation: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation
    ) async throws {
        struct SendBody: Encodable {
            let content: String
            let attachments: [ChatAttachment]?
        }
        if isDetached {
            throw CancellationError()
        }
        var request = try makeJSONRequest(
            path: "/api/chats/\(escapePath(chatID))/messages",
            method: "POST",
            body: SendBody(content: content, attachments: attachments.isEmpty ? nil : attachments)
        )
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")

        #if canImport(Darwin)
        let (bytes, http) = try await openSSEStreamBytes(for: request)
        if (300...399).contains(http.statusCode) {
            throw TonaAPIError(
                statusCode: http.statusCode,
                code: "redirect_blocked",
                message: L10n.t("error.api.redirectBlocked", language: L10n.systemDefault())
            )
        }
        guard (200...299).contains(http.statusCode) else {
            let errorData = try await collectErrorBytes(from: bytes)
            throw TonaAPIError.decode(statusCode: http.statusCode, response: http, data: errorData)
        }
        try Self.ensureEventStreamContentType(http: http)
        try await consumeSSEBytes(bytes, continuation: continuation)
        #else
        let (data, http) = try await sendRaw(request)
        try ensureSuccess(http: http, data: data)
        try Self.ensureEventStreamContentType(http: http)
        let text = String(data: data, encoding: .utf8) ?? ""
        var parser = SSEParser()
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let frame = parser.feedLine(String(line))
            try Self.ensureFrameWithinLimit(parser)
            if let frame, let event = parser.decodeChatEvent(from: frame) {
                continuation.yield(event)
            }
        }
        if let frame = parser.finish(), let event = parser.decodeChatEvent(from: frame) {
            continuation.yield(event)
        }
        #endif
    }

    #if canImport(Darwin)
    private func consumeSSEBytes(
        _ bytes: URLSession.AsyncBytes,
        continuation: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation
    ) async throws {
        var parser = SSEParser()
        var accumulator = SSELineAccumulator()
        // Iterate raw bytes rather than AsyncBytes.lines because Darwin's AsyncLineSequence
        // skips empty lines, preventing SSEParser from flushing frames on blank line separators.
        for try await byte in bytes {
            guard let line = try accumulator.append(byte) else { continue }
            let frame = parser.feedLine(line)
            try Self.ensureFrameWithinLimit(parser)
            if let frame, let event = parser.decodeChatEvent(from: frame) {
                continuation.yield(event)
            }
        }
        if let tail = accumulator.takeRemainder() {
            let frame = parser.feedLine(tail)
            try Self.ensureFrameWithinLimit(parser)
            if let frame, let event = parser.decodeChatEvent(from: frame) {
                continuation.yield(event)
            }
        }
        if let frame = parser.finish(), let event = parser.decodeChatEvent(from: frame) {
            continuation.yield(event)
        }
    }

    private func openSSEStreamBytes(
        for request: URLRequest
    ) async throws -> (URLSession.AsyncBytes, HTTPURLResponse) {
        if isDetached {
            throw CancellationError()
        }
        let (initialBytes, initialResponse) = try await urlSession.bytes(for: request)
        if isDetached {
            throw CancellationError()
        }
        guard let initialHTTP = initialResponse as? HTTPURLResponse else {
            throw TonaAPIError(
                statusCode: 0,
                code: "network",
                message: L10n.t("error.api.invalidStream", language: L10n.systemDefault())
            )
        }
        if initialHTTP.statusCode == 401 {
            let errorData = try await collectErrorBytes(from: initialBytes)
            guard TonaAPIError.isServerAuthRevocation(
                statusCode: initialHTTP.statusCode,
                response: initialHTTP,
                data: errorData
            ) else {
                throw TonaAPIError.decode(statusCode: initialHTTP.statusCode, response: initialHTTP, data: errorData)
            }
            let outcome = await attemptSilentDeviceTokenRefresh(
                failedCookie: request.value(forHTTPHeaderField: "Cookie") ?? "",
                failedAuthorization: request.value(forHTTPHeaderField: "Authorization")
            )
            if isDetached {
                throw CancellationError()
            }
            switch outcome {
            case let .refreshed(refreshed):
                var retried = request
                replaceAuthHeaders(on: &retried, with: refreshed)
                let (retryBytes, retryResponse) = try await urlSession.bytes(for: retried)
                if isDetached {
                    throw CancellationError()
                }
                guard let retryHTTP = retryResponse as? HTTPURLResponse else {
                    throw TonaAPIError(
                        statusCode: 0,
                        code: "network",
                        message: L10n.t("error.api.invalidStream", language: L10n.systemDefault())
                    )
                }
                return (retryBytes, retryHTTP)
            case .detached:
                throw CancellationError()
            case let .transientFailure(refreshError):
                throw refreshError
            case .revoked:
                throw TonaAPIError.decode(statusCode: initialHTTP.statusCode, response: initialHTTP, data: errorData)
            }
        }
        return (initialBytes, initialHTTP)
    }

    private func collectErrorBytes(
        from bytes: URLSession.AsyncBytes,
        limit: Int = 65_536
    ) async throws -> Data {
        try await Self.collectBoundedBytes(from: bytes, limit: limit)
    }
    #endif

    internal static func ensureFrameWithinLimit(_ parser: SSEParser) throws {
        if parser.overflowed { throw SSELineAccumulator.overflowError() }
    }

    internal static func ensureEventStreamContentType(http: HTTPURLResponse) throws {
        guard TonaAPIError.isEventStreamContentType(in: http) else {
            throw TonaAPIError(
                statusCode: http.statusCode,
                code: "invalid_stream",
                message: L10n.t("error.api.invalidStream", language: L10n.systemDefault())
            )
        }
    }

    internal static func collectBoundedBytes<S: AsyncSequence>(
        from bytes: S,
        limit: Int = 65_536
    ) async throws -> Data where S.Element == UInt8 {
        var errorData = Data()
        if limit <= 0 {
            return errorData
        }
        for try await byte in bytes {
            errorData.append(byte)
            if errorData.count >= limit {
                break
            }
        }
        return errorData
    }
}
