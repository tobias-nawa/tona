// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.net.Uri
import dev.tona.mobile.R
import dev.tona.mobile.sync.PendingUpload
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.DraftEntry
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.TodoLimits
import dev.tona.mobile.sync.TodoFieldPatch
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Coordinates workspace feature actions (chat streaming, model selection, calculator widgets,
 * voice transcription, todo mutations, document uploads, note saves, and debounced search).
 */
internal class WorkspaceCoordinator(
    private val host: SessionHost,
    private val syncEngine: SyncEngine,
    private val onSyncNow: () -> Unit,
    private val searchDebounceMs: Long = TonaAppViewModel.SEARCH_DEBOUNCE_MS,
    private val spoolPickedUri: (Uri, String) -> PickedFileAttachment? = { _, _ -> null },
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    private var streamJob: Job? = null
    private var searchJob: Job? = null

    init {
        host.registerSessionReset {
            streamJob = null
            searchJob = null
        }
    }

    private fun isSessionWriteBlocked(): Boolean {
        val s = host.state.value
        return s.showOnboarding || s.authRevoked
    }

    fun selectModel(option: ModelOption) {
        if (host.state.value.authRevoked) return
        val activeClient = host.client
        if (host.state.value.showOnboarding && activeClient == null) return
        host.state.update { it.copy(activeModel = option.name) }
        if (activeClient == null || !syncEngine.isOnline()) return
        host.launchSession { suspendRunCatching { activeClient.selectModel(option.id) } }
    }

    fun cancelActiveStream() {
        streamJob?.cancel()
        streamJob = null
        // Clear the shared streaming indicator immediately for chat switches; streamLiveMessage
        // keeps its own snapshot so its CancellationException handler still commits partial text.
        host.streamingText.value = ""
        if (host.state.value.isStreaming) {
            host.state.update { it.copy(isStreaming = false) }
        }
    }

    fun sendChatMessage(rawText: String) {
        if (isSessionWriteBlocked()) return
        val prompt = rawText.trim()
        if (prompt.isEmpty() || streamJob?.isActive == true) return
        if (host.state.value.hostOnlyActionsDisabled) {
            host.state.update { it.copy(statusBanner = host.str(R.string.offline_host_required)) }
            return
        }
        if (host.state.value.offlineDemo) {
            host.state.update {
                TonaStateReducers.appendDemoReply(it, prompt, System.currentTimeMillis().toString())
            }
            return
        }
        val activeClient = host.client ?: return
        streamJob = host.launchSession {
            TonaRemoteActions.streamLiveMessage(activeClient, syncEngine, prompt, host.state, host.streamingText, host::str)
        }
    }

    fun updateCalculatorExpression(widgetId: String, expression: String, recordHistory: Boolean) {
        if (isSessionWriteBlocked()) return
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
        val sessionGen = host.sessionGeneration
        host.launchSession {
            val saved = suspendRunCatching { activeClient.updateCalculatorWidget(request) }.getOrNull() ?: return@launchSession
            if (isSessionWriteBlocked() || !host.isCurrentSession(sessionGen)) return@launchSession
            host.state.update { cur -> TonaStateReducers.applySavedCalculator(cur, chatId, saved) }
        }
    }

    fun toggleTodo(id: String) {
        if (isSessionWriteBlocked() || host.state.value.todos.none { it.id == id }) return
        launchTodoMutation { syncEngine.toggleTodo(id) }
    }

    /** Reports a todo limit violation as a visible message; returns true when the input must not be queued. */
    private fun rejectTodoViolation(violation: TodoLimits.Violation?): Boolean {
        if (violation == null) return false
        val (res, limit) = when (violation) {
            TodoLimits.Violation.TITLE -> R.string.todo_title_too_long to SyncMutations.MAX_TODO_TITLE
            TodoLimits.Violation.LIST_NAME -> R.string.todo_list_name_too_long to SyncMutations.MAX_TODO_LIST_NAME
            TodoLimits.Violation.SUBTASKS -> R.string.todo_too_many_steps to SyncMutations.MAX_TODO_SUBTASKS
            TodoLimits.Violation.SUBTASK_TEXT -> R.string.todo_step_too_long to SyncMutations.MAX_TODO_SUBTASK_TEXT
        }
        host.state.update { it.copy(errorMessage = String.format(host.str(res), limit)) }
        return true
    }

    fun addTodo(title: String) {
        if (isSessionWriteBlocked()) return
        val clean = title.trim()
        if (clean.isEmpty()) return
        if (rejectTodoViolation(TodoLimits.violation(clean, CANONICAL_DEFAULT_LIST, null))) return
        val bucket = if (host.state.value.todoView == TodoViewFilter.UPCOMING) "week" else "today"
        val due = if (bucket == "week") host.str(R.string.next_week) else host.str(R.string.today)
        launchTodoMutation { syncEngine.upsertTodo(clean, bucket, due, CANONICAL_DEFAULT_LIST) }
    }

    fun updateTodo(updated: TodoItem) {
        if (isSessionWriteBlocked() || host.state.value.todos.none { it.id == updated.id }) return
        if (rejectTodoViolation(TodoLimits.violation(updated.title, updated.listName, updated.steps.map { it.text }))) return
        launchTodoMutation { syncEngine.patchTodo(updated) }
    }

    fun patchTodo(id: String, patch: TodoFieldPatch) {
        val existing = host.state.value.todos.firstOrNull { it.id == id }
        if (isSessionWriteBlocked() || existing == null) return
        if (rejectTodoViolation(TodoLimits.violation(existing, patch))) return
        launchTodoMutation { syncEngine.patchTodoFields(id, patch) }
    }

    fun deleteTodo(id: String) {
        if (isSessionWriteBlocked() || host.state.value.todos.none { it.id == id }) return
        host.launchSession {
            if (isSessionWriteBlocked()) return@launchSession
            syncEngine.deleteTodo(id)
            if (isSessionWriteBlocked()) return@launchSession
            host.state.update { cur ->
                cur.copy(
                    todos = syncEngine.visibleTodos(),
                    activeTodoId = if (cur.activeTodoId == id) null else cur.activeTodoId,
                    searchHits = cur.searchHits.filterNot { it.kind == "todo" && it.id == id },
                )
            }
            if (syncEngine.isOnline()) onSyncNow()
        }
    }

    fun moveTodo(id: String, moveUp: Boolean, siblingIds: List<String>? = null) {
        if (isSessionWriteBlocked() || host.state.value.todos.none { it.id == id }) return
        launchTodoMutation {
            val orderedIds = siblingIds ?: syncEngine.visibleTodos().map { it.id }
            val idx = orderedIds.indexOf(id)
            val targetIdx = if (moveUp) idx - 1 else idx + 1
            if (idx < 0 || targetIdx !in orderedIds.indices) return@launchTodoMutation
            val without = orderedIds.filterNot { it == id }
            val prevId = if (targetIdx > 0) without[targetIdx - 1] else null
            val nextId = if (targetIdx < without.size) without[targetIdx] else null
            syncEngine.reorderTodo(id = id, prevId = prevId, nextId = nextId)
        }
    }

    private fun launchTodoMutation(action: suspend () -> Unit) {
        if (isSessionWriteBlocked()) return
        host.launchSession {
            if (isSessionWriteBlocked()) return@launchSession
            action()
            if (isSessionWriteBlocked()) return@launchSession
            host.state.update { it.copy(todos = syncEngine.visibleTodos()) }
            if (syncEngine.isOnline()) onSyncNow()
        }
    }

    private suspend fun commitOfflineUpload(syncGen: Long, enqueue: suspend () -> PendingUpload?) {
        if (isSessionWriteBlocked()) return
        val result = suspendRunCatching { enqueue() }
        val err = result.exceptionOrNull()
        if (err != null) {
            if (!isSessionWriteBlocked() && syncEngine.currentTransportGeneration() == syncGen) {
                val msg = err.message?.takeIf(String::isNotBlank)
                    ?: host.str(R.string.share_upload_failed).ifBlank { "Upload failed." }
                host.state.update { it.copy(errorMessage = msg, statusBanner = null) }
            }
            return
        }
        val queued = result.getOrNull() ?: return
        if (isSessionWriteBlocked() || queued.id.isBlank() || syncEngine.currentTransportGeneration() != syncGen) return
        host.state.update {
            it.copy(
                pendingUploads = syncEngine.snapshot.value.pendingUploads,
                activeTab = MainTab.DOCS,
                statusBanner = host.str(R.string.upload_queued_badge),
            )
        }
    }

    private fun queueOfflineUpload(filename: String, mimeType: String, bytes: ByteArray) {
        val syncGen = syncEngine.currentTransportGeneration()
        host.launchSession {
            commitOfflineUpload(syncGen) {
                syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox", expectedGeneration = syncGen)
            }
        }
    }

    fun handlePickedAttachment(uri: Uri, fallbackMime: String) {
        if (isSessionWriteBlocked()) return
        val sessionGen = host.sessionGeneration
        host.launchSession {
            val picked = withContext(ioDispatcher) { spoolPickedUri(uri, fallbackMime) }
            if (picked == null) {
                if (host.isCurrentSession(sessionGen) && !isSessionWriteBlocked()) {
                    host.state.update { it.copy(statusBanner = host.str(R.string.attach_file_too_large)) }
                }
                return@launchSession
            }
            try {
                if (!host.isCurrentSession(sessionGen) || isSessionWriteBlocked()) return@launchSession
                if (host.state.value.isLocked) {
                    host.state.first { !it.isLocked || it.showOnboarding || it.authRevoked }
                }
                if (!host.isCurrentSession(sessionGen) || isSessionWriteBlocked()) return@launchSession
                uploadSpooledDocumentFile(picked.filename, picked.tempFile, picked.mimeType)
            } finally {
                withContext(NonCancellable + ioDispatcher) { ShareSpoolRegistry.deleteAndRelease(picked.tempFile) }
            }
        }
    }

    private suspend fun uploadSpooledDocumentFile(filename: String, file: File, mimeType: String) {
        val syncGen = syncEngine.currentTransportGeneration()
        if (host.state.value.offlineDemo) {
            if (!syncEngine.isOnline()) {
                commitOfflineUpload(syncGen) {
                    syncEngine.queueUploadFile(filename, mimeType, file, suggestedFolder = "Inbox", expectedGeneration = syncGen)
                }
                return
            }
            addDemoScannedDocument(filename)
            return
        }
        val activeClient = host.client
        if (!syncEngine.isOnline()) {
            if (activeClient == null && !syncEngine.hasTransport()) return
            commitOfflineUpload(syncGen) {
                syncEngine.queueUploadFile(filename, mimeType, file, suggestedFolder = "Inbox", expectedGeneration = syncGen)
            }
            return
        }
        if (activeClient == null) return
        TonaRemoteDetailActions.uploadOrQueueDocumentFile(
            activeClient, syncEngine, host.state, filename, mimeType, file, host.str(R.string.upload_queued_badge),
        )
    }

    private fun addDemoScannedDocument(filename: String) {
        val base = DemoRepository.demoScannedDocument(System.currentTimeMillis().toString())
        val added = if (filename.isNotBlank()) base.copy(title = filename, filename = filename) else base
        host.state.update {
            it.copy(
                documents = listOf(added) + it.documents,
                activeTab = MainTab.DOCS,
                selectedDocFolder = added.folder,
            )
        }
    }

    fun uploadCapturedDocument(filename: String, bytes: ByteArray, mimeType: String = "image/jpeg") {
        if (isSessionWriteBlocked()) return
        if (host.state.value.offlineDemo) {
            if (!syncEngine.isOnline()) {
                queueOfflineUpload(filename, mimeType, bytes)
                return
            }
            addDemoScannedDocument(filename)
            return
        }
        val activeClient = host.client
        if (!syncEngine.isOnline()) {
            if (activeClient == null && !syncEngine.hasTransport()) return
            queueOfflineUpload(filename, mimeType, bytes)
            return
        }
        if (activeClient == null) return
        host.launchSession {
            if (isSessionWriteBlocked()) return@launchSession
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

    /**
     * Queues a note save. Returns false when the text was not queued (blocked session, unknown note,
     * or over the size cap); an oversize body is kept as a draft so the caller can keep the editor open.
     * [fallbackNote] is the editor's copy, used when a pull removed the note while the user was typing:
     * the save is queued anyway and the server recreates the note or makes a conflict copy.
     */
    fun saveNoteBody(
        noteId: String,
        versionIndex: Int,
        body: String,
        baseSyncRev: Long? = null,
        baseContentRev: String? = null,
        fallbackNote: NoteItem? = null,
    ): Boolean {
        if (isSessionWriteBlocked()) return false
        val target = host.state.value.notes.firstOrNull { it.id == noteId } ?: fallbackNote?.takeIf { it.id == noteId } ?: return false
        if (body.toByteArray(Charsets.UTF_8).size > SyncMutations.MAX_NOTE_BYTES) {
            host.state.update { it.copy(errorMessage = host.str(R.string.note_too_large)) }
            host.launchSession {
                syncEngine.saveDraft(
                    DraftEntry("oversize:${target.path}", SyncOpKind.NOTE_SAVE, target.path, body, "too large", System.currentTimeMillis()),
                )
            }
            return false
        }
        host.launchSession {
            if (isSessionWriteBlocked()) return@launchSession
            syncEngine.saveNote(target, body, versionIndex, baseSyncRev, baseContentRev)
            if (isSessionWriteBlocked()) return@launchSession
            host.state.update { it.copy(notes = syncEngine.visibleNotes()) }
            if (syncEngine.isOnline()) onSyncNow()
        }
        return true
    }

    fun updateSearchQuery(query: String) {
        searchJob?.cancel()
        if (isSessionWriteBlocked()) {
            host.state.update { it.copy(searchQuery = "", searchHits = emptyList()) }
            return
        }
        host.state.update { it.copy(searchQuery = query) }
        val trimmed = query.trim()
        if (trimmed.isEmpty()) {
            host.state.update { it.copy(searchHits = emptyList()) }
            return
        }
        if (host.state.value.offlineDemo || !syncEngine.isOnline()) {
            val s = host.state.value
            host.state.update {
                it.copy(searchHits = DemoRepository.demoSearch(trimmed, s.chats, s.documents, s.notes, s.todos))
            }
            return
        }
        val activeClient = host.client ?: run {
            host.state.update { it.copy(searchHits = emptyList()) }
            return
        }
        val sessionGen = host.sessionGeneration
        val transportGen = syncEngine.currentTransportGeneration()
        searchJob = host.launchSession {
            delay(searchDebounceMs)
            fun stale() = isSessionWriteBlocked() || !host.isCurrentSession(sessionGen) ||
                syncEngine.currentTransportGeneration() != transportGen
            if (stale() || host.state.value.searchQuery.trim() != trimmed) return@launchSession
            val hits = suspendRunCatching { activeClient.search(trimmed) }.getOrDefault(emptyList())
            if (stale() || host.state.value.searchQuery.trim() != trimmed) return@launchSession
            // Entries evicted or turned local during the request must not reappear as hits.
            val evicted = syncEngine.evictedNoteKeys()
            host.state.update { cur ->
                val live = TonaStateReducers.pruneSearchHitsForCollections(hits, cur.notes, cur.documents, cur.chats, cur.todos)
                cur.copy(searchHits = live.filterNot { it.kind == "note" && it.id.substringBefore("#") in evicted })
            }
        }
    }

    suspend fun transcribeVoice(wavBytes: ByteArray): Result<String> {
        if (isSessionWriteBlocked() || host.state.value.hostOnlyActionsDisabled) {
            return Result.failure(IllegalStateException(host.str(R.string.offline_host_required)))
        }
        if (host.state.value.offlineDemo) {
            return Result.success(host.str(R.string.voice_sample_transcript))
        }
        val activeClient = host.client
            ?: return Result.failure(IllegalStateException(host.str(R.string.offline_host_required)))
        return suspendRunCatching { activeClient.transcribeAudio(wavBytes, host.state.value.language.tag) }
    }

    fun askAboutContext(prefix: String, question: String, onOpenChat: () -> Unit) {
        if (isSessionWriteBlocked()) return
        val clean = question.trim()
        if (clean.isEmpty()) return
        if (host.state.value.hostOnlyActionsDisabled) {
            host.state.update { it.copy(statusBanner = host.str(R.string.offline_host_required)) }
            return
        }
        if (!host.state.value.offlineDemo && host.client == null) return
        onOpenChat()
        sendChatMessage("[$prefix] $clean")
    }

    companion object {
        internal const val CANONICAL_DEFAULT_LIST = "General"
    }
}
