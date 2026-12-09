// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

enum class MainTab {
    CHAT,
    TODOS,
    DOCS,
    NOTES,
    SETTINGS,
}

enum class AppThemeMode(val id: String) {
    SYSTEM("system"),
    LIGHT("light"),
    DARK("dark"),
    ;

    companion object {
        fun fromId(value: String?): AppThemeMode =
            entries.firstOrNull { it.id == value } ?: SYSTEM
    }
}

enum class AppLanguage(val tag: String) {
    EN("en"),
    DE("de"),
    ;

    companion object {
        fun fromTag(value: String?): AppLanguage =
            if (value?.lowercase()?.startsWith("de") == true) DE else EN
    }
}

enum class TodoViewFilter {
    TODAY,
    UPCOMING,
    LISTS,
}

data class ServerProfile(
    val name: String,
    val baseUrl: String,
    val hostLabel: String,
    val transport: String,
)

data class DiscoveredServer(
    val name: String,
    val host: String,
    val port: Int,
    val transport: String = "LAN",
) {
    val baseUrl: String get() = "http://$host:$port"
    val hostLabel: String get() = "$host:$port"
}

data class ModelOption(
    val id: String,
    val name: String,
    val loaded: Boolean = false,
)

sealed interface MessageSegment {
    data class Plain(val text: String) : MessageSegment

    data class Strong(val text: String) : MessageSegment

    data class Citation(
        val label: String,
        val index: String,
        val docId: String,
    ) : MessageSegment
}

data class MessageSource(
    val docId: String,
    val label: String,
)

data class ChatMessage(
    val id: String,
    val role: String,
    val text: String = "",
    val paragraphs: List<List<MessageSegment>> = emptyList(),
    val sources: List<MessageSource> = emptyList(),
    val streaming: Boolean = false,
)

data class ChartPoint(
    val label: String,
    val value: Double,
    val display: String,
)

data class CalcHistoryEntry(
    val expr: String,
    val result: String,
)

data class KeyPointRow(
    val label: String,
    val value: String,
)

sealed interface CanvasWidget {
    val id: String
    val title: String

    data class Chart(
        override val id: String,
        override val title: String,
        val meta: String,
        val isBar: Boolean,
        val points: List<ChartPoint>,
        val maxValue: Double,
    ) : CanvasWidget

    data class Calculator(
        override val id: String,
        override val title: String,
        val expression: String,
        val history: List<CalcHistoryEntry>,
    ) : CanvasWidget

    data class KeyPoints(
        override val id: String,
        override val title: String,
        val meta: String,
        val rows: List<KeyPointRow>,
    ) : CanvasWidget
}

data class ChatThread(
    val id: String,
    val title: String,
    val group: String,
    val updated: String,
    val messages: List<ChatMessage>,
    val widgets: List<CanvasWidget>,
)

data class TodoStep(
    val text: String,
    val done: Boolean,
)

data class TodoItem(
    val id: String,
    val title: String,
    val done: Boolean,
    val bucket: String,
    val due: String,
    val listName: String,
    val sourceType: String? = null,
    val sourceId: String? = null,
    val sourceLabel: String? = null,
    val steps: List<TodoStep> = emptyList(),
    val sortKey: String = "V",
    val fieldClocks: Map<String, Long> = emptyMap(),
    val deletedAt: Long? = null,
    val syncRev: Long = 0L,
    val pendingSync: Boolean = false,
)

data class DocumentLineItem(
    val label: String,
    val amount: String,
)

data class DocumentItem(
    val id: String,
    val title: String,
    val filename: String,
    val folder: String,
    val date: String,
    val amount: String,
    val pages: Int,
    val summary: String,
    val lineItems: List<DocumentLineItem>,
)

data class NoteVersion(
    val id: String,
    val label: String,
    val body: String,
)

data class NoteItem(
    val id: String,
    val path: String,
    val title: String,
    val updated: String,
    val rev: String = "",
    val versions: List<NoteVersion>,
    val pendingSync: Boolean = false,
)

data class SearchHitItem(
    val kind: String,
    val id: String,
    val title: String,
    val subtitle: String,
)

data class PendingShareItem(
    val filename: String,
    val mimeType: String,
    val sizeBytes: Long,
    val bytes: ByteArray,
    val suggestedFolder: String = "Inbox",
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PendingShareItem) return false
        return filename == other.filename &&
            mimeType == other.mimeType &&
            sizeBytes == other.sizeBytes &&
            suggestedFolder == other.suggestedFolder &&
            bytes.contentEquals(other.bytes)
    }

    override fun hashCode(): Int {
        var result = filename.hashCode()
        result = 31 * result + mimeType.hashCode()
        result = 31 * result + sizeBytes.hashCode()
        result = 31 * result + bytes.contentHashCode()
        return result
    }
}
