// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

/**
 * Scope and metadata redaction helpers mirroring Go `chats.Chat.SafeTitle`, `chats.TitleFrom`,
 * `chats.CleanTitle`, and `notes.HasLocalFrontmatter`.
 */
internal object LocalScopeFilters {
    private const val MAX_DERIVED_TITLE_CODE_POINTS = 60
    private const val MAX_CLEAN_TITLE_CODE_POINTS = 120
    private const val FRONTMATTER_SCAN_LINE_LIMIT = 40

    private fun isUnicodeSpace(cp: Int): Boolean =
        Character.isWhitespace(cp) || Character.isSpaceChar(cp) || cp == 0x85 || cp == 0xA0

    private fun isControlOrFormat(cp: Int): Boolean {
        val type = Character.getType(cp)
        return type == Character.CONTROL.toInt() ||
            type == Character.FORMAT.toInt() ||
            type == Character.SURROGATE.toInt()
    }

    private fun isTitleSplitCodePoint(cp: Int): Boolean =
        isUnicodeSpace(cp) || isControlOrFormat(cp)

    /**
     * Mirrors Go `chats.TitleFrom`: collapses whitespace, control, and format code points,
     * cutting at a word boundary before 60 Unicode scalar values.
     */
    fun titleFromMessage(text: String): String {
        val words = splitTitleWords(text)
        val out = StringBuilder()
        var outCount = 0
        for (word in words) {
            val wordCount = word.codePointCount(0, word.length)
            if (outCount > 0 && outCount + 1 + wordCount > MAX_DERIVED_TITLE_CODE_POINTS) {
                break
            }
            if (outCount > 0) {
                out.append(' ')
                outCount++
            }
            out.append(word)
            outCount += wordCount
        }
        if (outCount > MAX_DERIVED_TITLE_CODE_POINTS) {
            val endIdx = out.offsetByCodePoints(0, MAX_DERIVED_TITLE_CODE_POINTS)
            return out.substring(0, endIdx)
        }
        return out.toString()
    }

    private fun splitTitleWords(text: String): List<String> {
        val words = mutableListOf<String>()
        val cur = StringBuilder()
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            val width = Character.charCount(cp)
            if (isTitleSplitCodePoint(cp)) {
                if (cur.isNotEmpty()) {
                    words.add(cur.toString())
                    cur.setLength(0)
                }
            } else {
                cur.appendCodePoint(cp)
            }
            i += width
        }
        if (cur.isNotEmpty()) words.add(cur.toString())
        return words
    }

    /**
     * Mirrors Go `chats.CleanTitle`: trims Unicode whitespace and rejects empty, overlong,
     * or control/format titles.
     */
    fun cleanChatTitle(raw: String): String? {
        val trimmed = trimUnicodeSpace(raw)
        if (trimmed.isEmpty() || trimmed.codePointCount(0, trimmed.length) > MAX_CLEAN_TITLE_CODE_POINTS) {
            return null
        }
        var i = 0
        while (i < trimmed.length) {
            val cp = trimmed.codePointAt(i)
            if (isControlOrFormat(cp)) return null
            i += Character.charCount(cp)
        }
        return trimmed
    }

    private fun trimUnicodeSpace(raw: String): String {
        var start = 0
        while (start < raw.length) {
            val cp = raw.codePointAt(start)
            if (!isUnicodeSpace(cp)) break
            start += Character.charCount(cp)
        }
        var end = raw.length
        while (end > start) {
            val cp = raw.codePointBefore(end)
            if (!isUnicodeSpace(cp)) break
            end -= Character.charCount(cp)
        }
        return raw.substring(start, end)
    }

    /**
     * Mirrors Go `chats.Chat.SafeTitle`: inspects raw `messages[0]` before local-scope filtering
     * and returns `""` when `rawTitle` matches the auto-derived title of a local-scope first message.
     */
    fun safeChatTitle(root: JsonObject, rawTitle: String): String {
        val messages = root["messages"] as? JsonArray ?: return rawTitle
        val first = messages.firstOrNull() as? JsonObject ?: return rawTitle
        if (!isLocalScope(first)) return rawTitle
        val content = (first["content"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        val auto = titleFromMessage(content)
        if (rawTitle == auto) return ""
        val cleaned = cleanChatTitle(auto)
        if (cleaned != null && rawTitle == cleaned) return ""
        return rawTitle
    }

    /**
     * Mirrors Go `notes.HasLocalFrontmatter`: reports whether Markdown text opens with YAML
     * frontmatter declaring `scope: local` within the first 40 lines.
     */
    fun hasLocalNoteFrontmatter(text: String): Boolean {
        if (!text.startsWith("---\n") && !text.startsWith("---\r\n")) return false
        val lines = text.replace("\r\n", "\n").split('\n')
        val limit = minOf(lines.size, FRONTMATTER_SCAN_LINE_LIMIT)
        for (i in 1 until limit) {
            val line = lines[i].trim()
            if (line == "---" || line == "...") return false
            val colon = line.indexOf(':')
            if (colon >= 0) {
                val key = line.substring(0, colon).trim()
                val value = line.substring(colon + 1).trim().trim('"', '\'')
                if (key.equals("scope", ignoreCase = true) && value.equals("local", ignoreCase = true)) {
                    return true
                }
            }
        }
        return false
    }
}
