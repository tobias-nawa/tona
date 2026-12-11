// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public struct TonaAPIError: Error, Equatable, LocalizedError, Sendable {
    public let statusCode: Int
    public let code: String
    public let message: String

    public init(statusCode: Int, code: String, message: String) {
        self.statusCode = statusCode
        self.code = code
        self.message = message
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

    public static func decode(statusCode: Int, data: Data) -> TonaAPIError {
        struct Envelope: Decodable {
            let error: String?
            let message: String?
        }
        if let decoded = try? JSONDecoder().decode(Envelope.self, from: data),
           let msg = decoded.message, !msg.isEmpty {
            return TonaAPIError(
                statusCode: statusCode,
                code: decoded.error ?? "http_\(statusCode)",
                message: msg
            )
        }
        let fallback = String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let localizedFallback = L10n.t(
            "error.api.httpStatus",
            language: L10n.systemDefault(),
            args: ["code": String(statusCode)]
        )
        return TonaAPIError(
            statusCode: statusCode,
            code: "http_\(statusCode)",
            message: fallback.isEmpty ? localizedFallback : fallback
        )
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
