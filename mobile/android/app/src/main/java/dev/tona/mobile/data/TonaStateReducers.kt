// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update

internal object TonaStateReducers {
    fun appendDemoReply(state: TonaUiState, prompt: String, idStamp: String): TonaUiState {
        val userMsg = ChatMessage(id = "u-$idStamp", role = "user", text = prompt)
        val replyMsg = DemoRepository.demoReplyFor(prompt, idStamp)
        val target = state.activeChat
        if (target == null) {
            val created = ChatThread(
                id = "c-$idStamp",
                title = prompt.take(36),
                group = "today",
                updated = CachedNote.LABEL_JUST_NOW,
                messages = listOf(userMsg, replyMsg),
                widgets = emptyList(),
            )
            return state.copy(chats = listOf(created) + state.chats, activeChatId = created.id)
        }
        val updated = target.copy(messages = target.messages + userMsg + replyMsg)
        return state.copy(chats = state.chats.map { if (it.id == updated.id) updated else it })
    }

    fun appendMessages(state: TonaUiState, chatId: String, extra: List<ChatMessage>): TonaUiState =
        state.copy(
            chats = state.chats.map { c ->
                if (c.id == chatId) c.copy(messages = c.messages + extra) else c
            },
        )

    fun updateStreaming(
        state: TonaUiState,
        chatId: String,
        msgId: String,
        text: String,
        streaming: Boolean,
    ): TonaUiState = state.copy(
        chats = state.chats.map { c ->
            if (c.id != chatId) {
                c
            } else {
                c.copy(
                    messages = c.messages.map { m ->
                        if (m.id == msgId) {
                            m.copy(
                                text = text,
                                paragraphs = TonaJsonMappers.textToParagraphs(text),
                                streaming = streaming,
                            )
                        } else {
                            m
                        }
                    },
                )
            }
        },
    )

    fun updateCalculator(
        state: TonaUiState,
        widgetId: String,
        expression: String,
        recordHistory: Boolean,
    ): TonaUiState {
        val chatId = state.activeChatId ?: return state
        return state.copy(
            chats = state.chats.map { c ->
                if (c.id != chatId) {
                    c
                } else {
                    c.copy(widgets = updateCalcWidget(c.widgets, widgetId, expression, recordHistory))
                }
            },
        )
    }

    private fun updateCalcWidget(
        widgets: List<CanvasWidget>,
        widgetId: String,
        expression: String,
        recordHistory: Boolean,
    ): List<CanvasWidget> = widgets.map { w ->
        if (w is CanvasWidget.Calculator && w.id == widgetId) {
            val evaluated = FormulaEvaluator.evaluate(expression)
            val newHistory = if (recordHistory && evaluated != null) {
                (listOf(CalcHistoryEntry(expression, evaluated)) + w.history).take(6)
            } else {
                w.history
            }
            w.copy(expression = expression, history = newHistory)
        } else {
            w
        }
    }

    fun applySavedCalculator(
        state: TonaUiState,
        chatId: String,
        saved: CanvasWidget.Calculator,
    ): TonaUiState = state.copy(
        chats = state.chats.map { c ->
            if (c.id != chatId) {
                c
            } else {
                c.copy(
                    widgets = c.widgets.map { w ->
                        if (w is CanvasWidget.Calculator && w.id == saved.id) {
                            if (w.expression == saved.expression) saved else w.copy(rev = saved.rev.ifBlank { w.rev })
                        } else {
                            w
                        }
                    },
                )
            }
        },
    )

    fun updateNoteBody(
        state: TonaUiState,
        noteId: String,
        @Suppress("UNUSED_PARAMETER") versionIndex: Int,
        body: String,
    ): TonaUiState = state.copy(
        notes = state.notes.map { note ->
            if (note.id != noteId) {
                note
            } else {
                val targetIdx = note.versions.indexOfLast { it.id == "current" }.takeIf { it >= 0 } ?: note.versions.lastIndex
                val versions = note.versions.mapIndexed { idx, v ->
                    if (idx == targetIdx) v.copy(body = body, loaded = true) else v
                }
                note.copy(versions = versions, updated = CachedNote.LABEL_JUST_NOW)
            }
        },
    )

    fun upsertNote(state: TonaUiState, requested: NoteItem, resolved: NoteItem): TonaUiState {
        val exists = state.notes.any { it.id == resolved.id || it.path == resolved.path }
        val nextNotes = if (exists) {
            state.notes.map { if (it.id == resolved.id || it.path == resolved.path) resolved else it }
        } else {
            listOf(resolved) + state.notes
        }
        val nextActive = if (state.activeNoteId == requested.id || state.activeNoteId == requested.path) {
            resolved.id
        } else {
            state.activeNoteId
        }
        return state.copy(notes = nextNotes, activeNoteId = nextActive)
    }

    fun clearMissingActiveNote(state: TonaUiState, requested: NoteItem): TonaUiState {
        val missing = state.notes.none { it.id == requested.id || it.path == requested.path }
        val stale = state.activeNoteId == requested.id || state.activeNoteId == requested.path
        return if (missing && stale) state.copy(activeNoteId = null) else state
    }

    fun evictDocument(state: TonaUiState, docId: String): TonaUiState = state.copy(
        documents = state.documents.filterNot { it.id == docId },
        activeDocId = if (state.activeDocId == docId) null else state.activeDocId,
    )

    fun evictNote(state: TonaUiState, note: NoteItem): TonaUiState = state.copy(
        notes = state.notes.filterNot { it.id == note.id || it.path == note.path },
        activeNoteId = if (state.activeNoteId == note.id || state.activeNoteId == note.path) null else state.activeNoteId,
    )

    fun evictChat(state: TonaUiState, chatId: String): TonaUiState = state.copy(
        chats = state.chats.filterNot { it.id == chatId },
        activeChatId = if (state.activeChatId == chatId) null else state.activeChatId,
    )

    fun mergeDocumentDetail(existing: DocumentItem, detailed: DocumentItem): DocumentItem = existing.copy(
        title = detailed.title.ifBlank { existing.title },
        filename = detailed.filename.ifBlank { existing.filename },
        folder = detailed.folder.ifBlank { existing.folder },
        date = detailed.date.ifBlank { existing.date },
        amount = detailed.amount.ifBlank { existing.amount },
        pages = if (detailed.pages > 0) detailed.pages else existing.pages,
        summary = detailed.summary.ifBlank { existing.summary },
        lineItems = detailed.lineItems.ifEmpty { existing.lineItems },
    )

    fun mergeSnapshotIntoUiState(
        cur: TonaUiState,
        snap: dev.tona.mobile.sync.WorkspaceSnapshot,
        syncEngine: SyncEngine,
    ): TonaUiState {
        val authoritative = snap.syncCursor > 0L || snap.lastSyncEpochMs > 0L
        val todos = syncEngine.visibleTodos()
        val notes = syncEngine.visibleNotes()
        val docs = syncEngine.visibleDocuments()
        val chats = syncEngine.visibleChats()
        val nextChats = if (authoritative) {
            mergeChatsPreservingDetails(cur.chats, chats, cur.isStreaming, cur.activeChatId)
        } else {
            cur.chats
        }
        val nextActiveChatId = if (authoritative) {
            resolveActiveChatId(cur.activeChatId, nextChats, cur.isStreaming)
        } else {
            cur.activeChatId
        }
        return cur.copy(
            todos = if (authoritative || todos.isNotEmpty() || snap.todos.isNotEmpty()) todos else cur.todos,
            notes = if (authoritative || notes.isNotEmpty() || snap.notes.isNotEmpty()) notes else cur.notes,
            documents = if (authoritative || docs.isNotEmpty() || snap.documents.isNotEmpty()) docs else cur.documents,
            chats = nextChats,
            activeChatId = nextActiveChatId,
            pendingUploads = snap.pendingUploads,
        )
    }

    fun mergeChatsPreservingDetails(
        existing: List<ChatThread>,
        incoming: List<ChatThread>,
        isStreaming: Boolean = false,
        activeChatId: String? = null,
        hydratedChatIds: Set<String> = emptySet(),
    ): List<ChatThread> {
        val existingById = existing.associateBy { it.id }
        val merged = incoming.map { snapChat ->
            val prev = existingById[snapChat.id] ?: return@map snapChat
            val incomingHydrated = snapChat.messagesLoaded || snapChat.id in hydratedChatIds
            val keepPrevMessages = prev.messages.any { it.streaming } ||
                (prev.messages.isNotEmpty() && !incomingHydrated)
            val keepPrevWidgets = !incomingHydrated || snapChat.widgetsLoadFailed
            snapChat.copy(
                title = snapChat.title.ifBlank { prev.title },
                group = snapChat.group.ifBlank { prev.group },
                updated = snapChat.updated.ifBlank { prev.updated },
                messages = if (keepPrevMessages) prev.messages else snapChat.messages,
                widgets = if (keepPrevWidgets) snapChat.widgets.ifEmpty { prev.widgets } else snapChat.widgets,
                messagesLoaded = if (keepPrevMessages) prev.messagesLoaded else incomingHydrated,
                widgetsLoadFailed = false,
            )
        }
        if (isStreaming && activeChatId != null && merged.none { it.id == activeChatId }) {
            val active = existingById[activeChatId]
            if (active != null) return listOf(active) + merged
        }
        return merged
    }

    fun resolveActiveChatId(
        currentActiveId: String?,
        refreshedChats: List<ChatThread>,
        isStreaming: Boolean,
    ): String? {
        if (currentActiveId != null && (isStreaming || refreshedChats.any { it.id == currentActiveId })) {
            return currentActiveId
        }
        return refreshedChats.firstOrNull()?.id
    }

    fun clearWorkspaceFields(state: TonaUiState, clearModels: Boolean = true): TonaUiState = state.copy(
        isBusy = false,
        isStreaming = false,
        canvasOpen = false,
        compatibility = CompatibilityState.Unknown,
        models = if (clearModels) emptyList() else state.models,
        chats = emptyList(),
        activeChatId = null,
        todos = emptyList(),
        activeTodoId = null,
        documents = emptyList(),
        activeDocId = null,
        selectedDocFolder = "all",
        pendingUploads = emptyList(),
        notes = emptyList(),
        activeNoteId = null,
        searchQuery = "",
        searchHits = emptyList(),
    )

    internal data class SeededWorkspace(
        val todos: List<TodoItem>,
        val notes: List<NoteItem>,
        val documents: List<DocumentItem>,
        val chats: List<ChatThread>,
    )

    fun applySeededWorkspace(
        state: MutableStateFlow<TonaUiState>,
        syncEngine: SyncEngine,
        offlineDemo: Boolean,
        server: ServerProfile,
    ): SeededWorkspace {
        val chats = DemoRepository.initialChats()
        val todos = DemoRepository.initialTodos()
        val docs = DemoRepository.initialDocuments()
        val notes = DemoRepository.initialNotes()
        state.update {
            it.copy(
                isInitializing = false,
                isBusy = false,
                showOnboarding = false,
                offlineDemo = offlineDemo,
                authRevoked = false,
                isStreaming = false,
                activeTab = MainTab.CHAT,
                server = server,
                compatibility = CompatibilityState.Unknown,
                models = DemoRepository.demoModels,
                activeModel = DemoRepository.demoModels.first().name,
                chats = chats,
                activeChatId = chats.firstOrNull()?.id,
                canvasOpen = false,
                todos = todos,
                activeTodoId = null,
                documents = docs,
                selectedDocFolder = "all",
                activeDocId = null,
                pendingUploads = if (offlineDemo) emptyList() else syncEngine.snapshot.value.pendingUploads,
                notes = notes,
                activeNoteId = null,
                searchQuery = "",
                searchHits = emptyList(),
                statusBanner = null,
                errorMessage = null,
            )
        }
        return SeededWorkspace(todos, notes, docs, chats)
    }

    fun buildInitialUiState(
        bootstrap: SessionBootstrap,
        syncEngine: SyncEngine,
        keystoreNotice: String,
    ): TonaUiState {
        val saved = bootstrap.session
        val keystoreErr = if (bootstrap.keystoreUnavailable) keystoreNotice else null
        if (saved == null) {
            return TonaUiState(
                isInitializing = false,
                showOnboarding = true,
                biometricEnabled = bootstrap.biometricEnabled,
                language = bootstrap.language,
                themeMode = bootstrap.themeMode,
                syncStatus = syncEngine.status.value,
                errorMessage = keystoreErr,
            )
        }
        val parsed = PairingUrl.parse(saved.baseUrl)
        val hostLabel = (parsed as? PairingParseResult.Valid)?.value?.hostLabel ?: saved.baseUrl
        return TonaUiState(
            isInitializing = false,
            showOnboarding = false,
            isLocked = bootstrap.biometricEnabled,
            biometricEnabled = bootstrap.biometricEnabled,
            language = bootstrap.language,
            themeMode = bootstrap.themeMode,
            server = ServerProfile(saved.serverName, saved.baseUrl, hostLabel, saved.transport),
            syncStatus = syncEngine.status.value,
            errorMessage = keystoreErr,
        )
    }
}
