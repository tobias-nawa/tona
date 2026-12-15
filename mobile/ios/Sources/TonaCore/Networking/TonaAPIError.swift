// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

public struct TonaAPIError: Error, Equatable, LocalizedError, Sendable {
    public static let revocationErrorCodes: Set<String> = ["signed_out", "bad_token"]

    private struct Envelope: Decodable {
        let error: String?
        let message: String?
    }

    public let statusCode: Int
    public let code: String
    public let message: String
    public let isServerAuthRevocation: Bool

    public init(
        statusCode: Int,
        code: String,
        message: String,
        isServerAuthRevocation: Bool? = nil
    ) {
        self.statusCode = statusCode
        self.code = code
        self.message = message
        self.isServerAuthRevocation = isServerAuthRevocation
            ?? (statusCode == 401 && Self.revocationErrorCodes.contains(code))
    }

    public var errorDescription: String? {
        if !message.isEmpty {
            return message
        }
        return L10n.t(
            "error.api.requestFailed",
            language: L10n.systemDefault(),
            args: ["code": String(statusCode)]
        )
    }

    public var isUnauthorized: Bool {
        statusCode == 401 || code == "signed_out"
    }

    public var isPermanentUploadFailure: Bool {
        statusCode == 400 || statusCode == 413 || statusCode == 415 || statusCode == 422
    }

    /// Returns true when the response declares a JSON media type (`application/json` or `*+json`).
    public static func isJSONContentType(in response: HTTPURLResponse?) -> Bool {
        guard let raw = response?.value(forHTTPHeaderField: "Content-Type") else {
            return false
        }
        let mediaType = raw
            .split(separator: ";", maxSplits: 1)
            .first?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        return mediaType == "application/json" || mediaType.hasSuffix("+json")
    }

    /// Returns true when the response declares an SSE media type (`text/event-stream`).
    public static func isEventStreamContentType(in response: HTTPURLResponse?) -> Bool {
        guard let raw = response?.value(forHTTPHeaderField: "Content-Type") else {
            return false
        }
        let mediaType = raw
            .split(separator: ";", maxSplits: 1)
            .first?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        return mediaType == "text/event-stream"
    }

    /// Returns true only for HTTP 401 responses carrying a Tona JSON error envelope whose `error`
    /// code is `"signed_out"` or `"bad_token"`. Rejects HTTP 403, HTML/text captive portals,
    /// Basic-Auth challenges, and foreign LAN hosts so credentials and offline data stay intact.
    public static func isServerAuthRevocation(
        statusCode: Int,
        response: HTTPURLResponse?,
        data: Data
    ) -> Bool {
        guard statusCode == 401, isJSONContentType(in: response) else {
            return false
        }
        guard let decoded = try? JSONDecoder().decode(Envelope.self, from: data),
              let rawCode = decoded.error?.trimmingCharacters(in: .whitespacesAndNewlines) else {
            return false
        }
        return revocationErrorCodes.contains(rawCode)
    }

    public static func decode(statusCode: Int, data: Data) -> TonaAPIError {
        decode(statusCode: statusCode, response: nil, data: data)
    }

    public static func decode(
        statusCode: Int,
        response: HTTPURLResponse?,
        data: Data
    ) -> TonaAPIError {
        let isRevocation = isServerAuthRevocation(statusCode: statusCode, response: response, data: data)
        let localizedFallback = L10n.t(
            "error.api.httpStatus",
            language: L10n.systemDefault(),
            args: ["code": String(statusCode)]
        )
        if let decoded = decodeEnvelope(from: data) {
            return TonaAPIError(
                statusCode: statusCode,
                code: decoded.code ?? "http_\(statusCode)",
                message: decoded.message ?? localizedFallback,
                isServerAuthRevocation: isRevocation
            )
        }
        let fallback = String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return TonaAPIError(
            statusCode: statusCode,
            code: "http_\(statusCode)",
            message: fallback.isEmpty ? localizedFallback : fallback,
            isServerAuthRevocation: isRevocation
        )
    }

    private static func decodeEnvelope(from data: Data) -> (code: String?, message: String?)? {
        guard let decoded = try? JSONDecoder().decode(Envelope.self, from: data) else {
            return nil
        }
        let trimmedCode = decoded.error?.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedMessage = decoded.message?.trimmingCharacters(in: .whitespacesAndNewlines)
        let code = (trimmedCode?.isEmpty == false) ? trimmedCode : nil
        let message = (trimmedMessage?.isEmpty == false) ? trimmedMessage : nil
        guard code != nil || message != nil else {
            return nil
        }
        return (code, message)
    }
}

public enum TonaJSONCoding {
    public static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let raw = try container.decode(String.self)
            if let date = parseISO8601(raw) {
                return date
            }
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Invalid ISO8601 date: \(raw)"
            )
        }
        return decoder
    }

    public static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }

    private static func parseISO8601(_ value: String) -> Date? {
        let fractional = ISO8601DateFormatter()
        fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = fractional.date(from: value) {
            return date
        }
        let standard = ISO8601DateFormatter()
        standard.formatOptions = [.withInternetDateTime]
        return standard.date(from: value)
    }
}
