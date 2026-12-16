// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.webkit.MimeTypeMap
import java.util.Locale

/**
 * Makes an uploaded file name carry an extension that matches its MIME type. The server picks the
 * parser from the extension, so a provider name such as "Invoice March" or "123.tmp" for a PDF
 * would be stored as an unsupported file.
 */
internal object ShareFilenames {
    fun withMimeExtension(name: String, mimeType: String): String {
        val mime = mimeType.substringBefore(';').trim().lowercase(Locale.US)
        if (mime.isEmpty() || mime == "application/octet-stream" || mime == "*/*") return name
        val map = MimeTypeMap.getSingleton()
        val canonical = map.getExtensionFromMimeType(mime) ?: return name
        val current = name.substringAfterLast('.', "").lowercase(Locale.US)
        if (current.isNotEmpty() && map.getMimeTypeFromExtension(current) == mime) return name
        return name.trimEnd('.', ' ') + "." + canonical
    }
}
