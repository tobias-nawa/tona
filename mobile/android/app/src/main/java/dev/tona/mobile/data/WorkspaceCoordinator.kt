// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.update

/**
 * Coordinates workspace feature actions (chat streaming, model selection, calculator widgets,
 * voice transcription, todo mutations, document uploads, note saves, and debounced search).
 */
internal class WorkspaceCoordinator(
    private val host: SessionHost,
    private val syncEngine: SyncEngine,
    private val onSyncNow: () -> Unit,
    private val searchDebounceMs: Long = TonaAppViewModel.SEARCH_DEBOUNCE_MS,
) {
    private var streamJob: Job? = null
    private var searchJob: Job? = null

    init {
        host.registerSessionReset {
            streamJob = null
            searchJob = null
        }
    }

    fun selectModel(option: ModelOption) {
        host.state.update { it.copy(activeModel = option.name) }
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        host.launchSession { suspendRunCatching { activeClient.selectModel(option.id) } }
    }

    fun cancelActiveStream() {
        streamJob?.cancel()
        streamJob = null
        host.streamingText.value = ""
        if (host.state.value.isStreaming) {
            host.state.update { it.copy(isStreaming = false) }
        }
    }

    fun sendChatMessage(rawText: String) {
        val prompt = rawText.trim()
        if (prompt.isEmpty() || streamJob?.isActive == true) return
        if (host.state.value.hostOnlyActionsDisabled) {
            host.state.update { it.copy(statusBanner = host.str(R.string.offline_host_required)) }
            return
        }
        val activeClient = host.client
        if (host.state.value.offlineDemo || activeClient == null) {
            host.state.update {
                TonaStateReducers.appendDemoReply(it, prompt, System.currentTimeMillis().toString())
            }
            return
        }
        streamJob = host.launchSession {
            TonaRemoteActions.streamLiveMessage(activeClient, syncEngine, prompt, host.state, host.streamingText, host::str)
        }
    }

    fun updateCalculatorExpression(widgetId: String, expression: String, recordHistory: Boolean) {
        host.state.update { TonaStateReducers.updateCalculator(it, widgetId, expression, recordHistory) }
        if (!recordHistory) return
        val activeClient = host.client ?: return
        if (host.state.value.offlineDemo || !syncEngine.isOnline()) return
        val chatId = host.state.value.activeChatId ?: return
        val evaluated = FormulaEvaluator.evaluate(expression) ?: return
        val widget = host.state.value.chats
            .firstOrNull { it.id == chatId }
            ?.widgets
            ?.filterIsInstance<CanvasWidget.Calculator>()
            ?.firstOrNull { it.id == widgetId }
            ?: return
        val request = CalculatorUpdateRequest(
            chatId = chatId,
            widgetId = widgetId,
            title = widget.title,
            expression = expression,
            result = evaluated,
            history = widget.history,
            rev = widget.rev,
        )
        host.launchSession {
            val saved = suspendRunCatching { activeClient.updateCalculatorWidget(request) }.getOrNull() ?: return@launchSession
            host.state.update { cur -> TonaStateReducers.applySavedCalculator(cur, chatId, saved) }
        }
    }

    fun toggleTodo(id: String) = launchTodoMutation { syncEngine.toggleTodo(id) }

    fun addTodo(title: String) {
        val clean = title.trim()
        if (clean.isEmpty()) return
        val bucket = if (host.state.value.todoView == TodoViewFilter.UPCOMING) "week" else "today"
        val due = if (bucket == "week") host.str(R.string.next_week) else host.str(R.string.today)
        launchTodoMutation { syncEngine.upsertTodo(clean, bucket, due, CANONICAL_DEFAULT_LIST) }
    }

    fun updateTodo(updated: TodoItem) = launchTodoMutation { syncEngine.patchTodo(updated) }

    fun deleteTodo(id: String) {
        host.launchSession {
            syncEngine.deleteTodo(id)
            host.state.update { cur ->
                cur.copy(
                    todos = syncEngine.visibleTodos(),
                    activeTodoId = if (cur.activeTodoId == id) null else cur.activeTodoId,
                )
            }
            if (syncEngine.isOnline()) onSyncNow()
        }
    }

    fun moveTodo(id: String, moveUp: Boolean, siblingIds: List<String>? = null) = launchTodoMutation {
        val orderedIds = siblingIds ?: syncEngine.visibleTodos().map { it.id }
        val idx = orderedIds.indexOf(id)
        val targetIdx = if (moveUp) idx - 1 else idx + 1
        if (idx < 0 || targetIdx !in orderedIds.indices) return@launchTodoMutation
        val without = orderedIds.filterNot { it == id }
        val prevId = if (targetIdx > 0) without[targetIdx - 1] else null
        val nextId = if (targetIdx < without.size) without[targetIdx] else null
        syncEngine.reorderTodo(id = id, prevId = prevId, nextId = nextId)
    }

    private fun launchTodoMutation(action: suspend () -> Unit) {
        host.launchSession {
            action()
            host.state.update { it.copy(todos = syncEngine.visibleTodos()) }
            if (syncEngine.isOnline()) onSyncNow()
        }
    }

    fun uploadCapturedDocument(filename: String, bytes: ByteArray, mimeType: String = "image/jpeg") {
        val activeClient = host.client
        if (!syncEngine.isOnline()) {
            host.launchSession {
                syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox")
                host.state.update {
                    it.copy(
                        pendingUploads = syncEngine.snapshot.value.pendingUploads,
                        activeTab = MainTab.DOCS,
                        statusBanner = host.str(R.string.upload_queued_badge),
                    )
                }
            }
            return
        }
        if (host.state.value.offlineDemo || activeClient == null) {
            val base = DemoRepository.demoScannedDocument(System.currentTimeMillis().toString())
            val added = if (filename.isNotBlank()) base.copy(title = filename, filename = filename) else base
            host.state.update {
                it.copy(
                    documents = listOf(added) + it.documents,
                    activeTab = MainTab.DOCS,
                    selectedDocFolder = added.folder,
                )
            }
            return
        }
        host.launchSession {
            TonaRemoteActions.uploadOrQueueDocument(
                activeClient,
                syncEngine,
                host.state,
                filename,
                mimeType,
                bytes,
                host.str(R.string.upload_queued_badge),
            )
        }
    }

    fun saveNoteBody(noteId: String, versionIndex: Int, body: String) {
        val target = host.state.value.notes.firstOrNull { it.id == noteId } ?: return
        host.launchSession {
            syncEngine.saveNote(target, body, versionIndex)
            host.state.update { it.copy(notes = syncEngine.visibleNotes()) }
            if (syncEngine.isOnline()) onSyncNow()
        }
    }

    fun updateSearchQuery(query: String) {
        searchJob?.cancel()
        host.state.update { it.copy(searchQuery = query) }
        val trimmed = query.trim()
        if (trimmed.isEmpty()) {
            host.state.update { it.copy(searchHits = emptyList()) }
            return
        }
        val activeClient = host.client
        if (host.state.value.offlineDemo || activeClient == null || !syncEngine.isOnline()) {
            val s = host.state.value
            host.state.update {
                it.copy(searchHits = DemoRepository.demoSearch(trimmed, s.chats, s.documents, s.notes))
            }
            return
        }
        searchJob = host.launchSession {
            delay(searchDebounceMs)
            if (host.state.value.searchQuery.trim() != trimmed) return@launchSession
            val hits = suspendRunCatching { activeClient.search(trimmed) }.getOrDefault(emptyList())
            if (host.state.value.searchQuery.trim() == trimmed) {
                host.state.update { it.copy(searchHits = hits) }
            }
        }
    }

    suspend fun transcribeVoice(wavBytes: ByteArray): Result<String> {
        if (host.state.value.hostOnlyActionsDisabled) {
            return Result.failure(IllegalStateException(host.str(R.string.offline_host_required)))
        }
        val activeClient = host.client
        if (host.state.value.offlineDemo || activeClient == null) {
            return Result.success(host.str(R.string.voice_sample_transcript))
        }
        return suspendRunCatching { activeClient.transcribeAudio(wavBytes, host.state.value.language.tag) }
    }

    fun askAboutContext(prefix: String, question: String, onOpenChat: () -> Unit) {
        val clean = question.trim()
        if (clean.isEmpty()) return
        if (host.state.value.hostOnlyActionsDisabled) {
            host.state.update { it.copy(statusBanner = host.str(R.string.offline_host_required)) }
            return
        }
        onOpenChat()
        sendChatMessage("[$prefix] $clean")
    }

    companion object {
        internal const val CANONICAL_DEFAULT_LIST = "General"
    }
}
