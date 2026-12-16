// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.compose.runtime.Immutable
import dev.tona.mobile.sync.UuidV7
import java.io.File
import java.util.Locale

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
            if (value?.lowercase(Locale.ROOT)?.startsWith("de") == true) DE else EN
    }
}

enum class TodoViewFilter {
    TODAY,
    UPCOMING,
    LISTS,
}

@Immutable
data class ServerProfile(
    val name: String,
    val baseUrl: String,
    val hostLabel: String,
    val transport: String,
)

@Immutable
data class DiscoveredServer(
    val name: String,
    val host: String,
    val port: Int,
    val transport: String = "LAN",
) {
    private val formattedHost: String
        get() {
            val trimmed = host.trim().trim('[', ']')
            val beforeZone = trimmed.substringBefore('%')
            val clean = if (':' in beforeZone) beforeZone else trimmed
            return if (':' in clean) "[$clean]" else clean
        }

    val baseUrl: String get() = "http://$formattedHost:$port"
    val hostLabel: String get() = "$formattedHost:$port"
}

@Immutable
data class ModelOption(
    val id: String,
    val name: String,
    val loaded: Boolean = false,
)

@Immutable
sealed interface MessageSegment {
    @Immutable
    data class Plain(val text: String) : MessageSegment

    @Immutable
    data class Strong(val text: String) : MessageSegment

    @Immutable
    data class Citation(
        val label: String,
        val index: String,
        val docId: String,
    ) : MessageSegment
}

@Immutable
data class MessageSource(
    val docId: String,
    val label: String,
    val kind: String = "document",
)

@Immutable
data class ChatMessage(
    val id: String,
    val role: String,
    val text: String = "",
    val paragraphs: List<List<MessageSegment>> = emptyList(),
    val sources: List<MessageSource> = emptyList(),
    val streaming: Boolean = false,
)

@Immutable
data class ChartPoint(
    val label: String,
    val value: Double,
    val display: String,
)

@Immutable
data class CalcHistoryEntry(
    val expr: String,
    val result: String,
    val note: String = "",
)

@Immutable
data class KeyPointRow(
    val label: String,
    val value: String,
)

@Immutable
sealed interface CanvasWidget {
    val id: String
    val title: String

    @Immutable
    data class Chart(
        override val id: String,
        override val title: String,
        val meta: String,
        val isBar: Boolean,
        val points: List<ChartPoint>,
        val maxValue: Double,
    ) : CanvasWidget

    @Immutable
    data class Calculator(
        override val id: String,
        override val title: String,
        val expression: String,
        val history: List<CalcHistoryEntry>,
        val rev: String = "",
    ) : CanvasWidget

    @Immutable
    data class KeyPoints(
        override val id: String,
        override val title: String,
        val meta: String,
        val rows: List<KeyPointRow>,
    ) : CanvasWidget
}

@Immutable
data class CalculatorUpdateRequest(
    val chatId: String,
    val widgetId: String,
    val title: String,
    val expression: String,
    val result: String,
    val history: List<CalcHistoryEntry>,
    val rev: String = "",
)

@Immutable
data class ChatThread(
    val id: String,
    val title: String,
    val group: String,
    val updated: String,
    val messages: List<ChatMessage>,
    val widgets: List<CanvasWidget>,
    val messagesLoaded: Boolean = false,
    val widgetsLoadFailed: Boolean = false,
    val updatedAt: String = "",
)

@Immutable
data class TodoStep(
    val text: String,
    val done: Boolean,
)

@Immutable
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

@Immutable
data class DocumentLineItem(
    val label: String,
    val amount: String,
)

@Immutable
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

@Immutable
data class NoteVersion(
    val id: String,
    val label: String,
    val body: String,
    val loaded: Boolean = true,
)

@Immutable
data class NoteItem(
    val id: String,
    val path: String,
    val title: String,
    val updated: String,
    val rev: String = "",
    val syncRev: Long = 0L,
    val versions: List<NoteVersion>,
    val pendingSync: Boolean = false,
)

@Immutable
data class SearchHitItem(
    val kind: String,
    val id: String,
    val title: String,
    val subtitle: String,
)

/**
 * Shared item spooled to a private temp file on disk so multi-file shares never hold
 * multiple 50 MiB payloads in RAM simultaneously.
 */
@Immutable
data class PendingShareItem(
    val filename: String,
    val mimeType: String,
    val sizeBytes: Long,
    val spooledFile: File,
    val suggestedFolder: String = "Inbox",
    /** Generated once per shared item; reused by the direct upload and the offline queue so retries dedupe. */
    val idempotencyKey: String = UuidV7.generate(),
)
