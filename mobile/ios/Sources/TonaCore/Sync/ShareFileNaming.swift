// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

/// File name and MIME type for a shared file. The server picks the parser from the extension of the uploaded name,
/// so the name must carry an extension that matches the real content, and the internal staging name must never
/// reach the user's library.
public struct ShareFileIdentity: Equatable, Sendable {
    public let filename: String
    public let mimeType: String
    /// Lowercase extension without a dot, for the staged copy on disk.
    public let fileExtension: String
}

public enum ShareFileNaming: Sendable {
    /// Bytes needed to recognize every supported format (the HEIC brand sits at offset 8 to 12).
    public static let sniffLength = 16

    private static let extensionToMime: [String: String] = [
        "pdf": "application/pdf",
        "jpg": "image/jpeg", "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
        "heic": "image/heic", "heif": "image/heif",
        "txt": "text/plain", "md": "text/markdown", "csv": "text/csv",
    ]
    /// Extensions that carry no type information, so a sniffed type replaces them.
    private static let placeholderExtensions: Set<String> = ["bin", "tmp", "dat"]
    private static let mimeToExtension: [String: String] = [
        "application/pdf": "pdf",
        "image/jpeg": "jpg",
        "image/png": "png",
        "image/gif": "gif",
        "image/webp": "webp",
        "image/heic": "heic",
        "image/heif": "heif",
        "text/plain": "txt",
        "text/markdown": "md",
        "text/csv": "csv",
    ]

    /// The format the leading bytes prove, or nil when they match no supported signature.
    public static func sniff(_ head: Data) -> (mimeType: String, fileExtension: String)? {
        let b = [UInt8](head.prefix(sniffLength))
        func starts(_ sig: [UInt8], at offset: Int = 0) -> Bool {
            b.count >= offset + sig.count && Array(b[offset..<(offset + sig.count)]) == sig
        }
        if starts([0x25, 0x50, 0x44, 0x46, 0x2D]) { return ("application/pdf", "pdf") }
        if starts([0xFF, 0xD8, 0xFF]) { return ("image/jpeg", "jpg") }
        if starts([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) { return ("image/png", "png") }
        if starts(Array("GIF8".utf8)) { return ("image/gif", "gif") }
        if starts(Array("RIFF".utf8)) && starts(Array("WEBP".utf8), at: 8) { return ("image/webp", "webp") }
        if starts(Array("ftyp".utf8), at: 4) {
            let brand = String(decoding: b[8..<min(b.count, 12)], as: UTF8.self)
            if ["heic", "heix", "hevc", "hevx"].contains(brand) { return ("image/heic", "heic") }
            if ["mif1", "msf1"].contains(brand) { return ("image/heif", "heif") }
        }
        return nil
    }

    private static func extensionOf(_ name: String) -> String {
        guard let dot = name.lastIndex(of: "."), dot != name.startIndex else { return "" }
        return String(name[name.index(after: dot)...]).lowercased()
    }

    private static func stemOf(_ name: String) -> String {
        guard let dot = name.lastIndex(of: "."), dot != name.startIndex else { return name }
        return String(name[..<dot])
    }

    /// Resolves the upload name and MIME type. `displayName` wins over the source file name (the raw-data path
    /// passes the provider fallback because its temp file name is internal). Content bytes win over any extension.
    public static func resolve(
        sourceName: String,
        displayName: String?,
        fallbackName: String,
        fallbackMimeType: String,
        head: Data
    ) -> ShareFileIdentity {
        let chosen = [displayName, sourceName].compactMap { $0 }.first { !$0.isEmpty } ?? fallbackName
        let rawExt = extensionOf(chosen)
        // Staged files are named after this extension, so keep it to plain ASCII letters and digits.
        let ext = rawExt.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber) } ? rawExt : "bin"
        let nameMime = extensionToMime[ext]

        if let sniffed = sniff(head) {
            if nameMime == sniffed.mimeType {
                return ShareFileIdentity(filename: chosen, mimeType: sniffed.mimeType, fileExtension: ext)
            }
            // A known or placeholder extension is replaced; any other ("v1.2") is part of the title and kept.
            let replaceable = nameMime != nil || placeholderExtensions.contains(ext)
            let stem = replaceable ? stemOf(chosen) : chosen
            return ShareFileIdentity(
                filename: stem + "." + sniffed.fileExtension,
                mimeType: sniffed.mimeType,
                fileExtension: sniffed.fileExtension
            )
        }
        if let nameMime {
            return ShareFileIdentity(filename: chosen, mimeType: nameMime, fileExtension: ext)
        }
        // No usable extension and unrecognized bytes: take the provider's declared type when it is specific.
        if let declaredExt = mimeToExtension[fallbackMimeType] {
            return ShareFileIdentity(filename: chosen + "." + declaredExt, mimeType: fallbackMimeType, fileExtension: declaredExt)
        }
        return ShareFileIdentity(filename: chosen, mimeType: fallbackMimeType, fileExtension: ext.isEmpty ? "bin" : ext)
    }
}
