// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMerge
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

    fun removeMessage(state: TonaUiState, chatId: String, msgId: String): TonaUiState =
        state.copy(
            chats = state.chats.map { c ->
                if (c.id == chatId) c.copy(messages = c.messages.filterNot { it.id == msgId }) else c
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
        searchHits = state.searchHits.filterNot { it.kind == "document" && it.id == docId },
    )

    fun evictNote(state: TonaUiState, note: NoteItem): TonaUiState = state.copy(
        notes = state.notes.filterNot { it.id == note.id || it.path == note.path },
        activeNoteId = if (state.activeNoteId == note.id || state.activeNoteId == note.path) null else state.activeNoteId,
        searchHits = state.searchHits.filterNot {
            it.kind == "note" && (it.id.substringBefore("#") == note.id || it.id.substringBefore("#") == note.path)
        },
    )

    fun evictChat(state: TonaUiState, chatId: String): TonaUiState = state.copy(
        chats = state.chats.filterNot { it.id == chatId },
        activeChatId = if (state.activeChatId == chatId) null else state.activeChatId,
        canvasOpen = if (state.activeChatId == chatId) false else state.canvasOpen,
        searchHits = state.searchHits.filterNot { it.kind == "chat" && it.id == chatId },
    )

    internal data class RemoteRefreshUpdate(
        val models: List<ModelOption>,
        val activeModel: String,
        val todos: List<TodoItem>,
        val documents: List<DocumentItem>,
        val notes: List<NoteItem>,
        val chats: List<ChatThread>?,
        val todosAuthoritative: Boolean,
        val notesAuthoritative: Boolean,
        val docsAuthoritative: Boolean,
    )

    fun applyRemoteRefresh(cur: TonaUiState, update: RemoteRefreshUpdate): TonaUiState {
        val chatsAuthoritative = update.chats != null
        val nextChats = if (chatsAuthoritative) {
            mergeChatsPreservingDetails(cur.chats, update.chats.orEmpty(), cur.isStreaming, cur.activeChatId)
        } else {
            cur.chats
        }
        val nextTodos = if (update.todosAuthoritative) update.todos else update.todos.ifEmpty { cur.todos }
        val nextDocs = if (update.docsAuthoritative) update.documents else update.documents.ifEmpty { cur.documents }
        val nextNotes = if (update.notesAuthoritative) update.notes else update.notes.ifEmpty { cur.notes }
        val nextHits = pruneSearchHitsForCollections(
            hits = cur.searchHits,
            notes = if (update.notesAuthoritative) nextNotes else null,
            documents = if (update.docsAuthoritative) nextDocs else null,
            chats = if (chatsAuthoritative) nextChats else null,
            todos = if (update.todosAuthoritative) nextTodos else null,
        )
        return cur.copy(
            models = update.models.ifEmpty { cur.models },
            activeModel = update.activeModel,
            chats = nextChats,
            activeChatId = resolveActiveChatId(cur.activeChatId, nextChats, cur.isStreaming),
            todos = nextTodos,
            activeTodoId = resolveSurvivingId(cur.activeTodoId, update.todosAuthoritative, cur.todos, nextTodos) { it.id },
            documents = nextDocs,
            activeDocId = resolveSurvivingId(cur.activeDocId, update.docsAuthoritative, cur.documents, nextDocs) { it.id },
            notes = nextNotes,
            activeNoteId = resolveSurvivingNoteId(cur.activeNoteId, update.notesAuthoritative, cur.notes, nextNotes),
            searchHits = nextHits,
        )
    }

    internal fun pruneSearchHitsForCollections(
        hits: List<SearchHitItem>,
        notes: List<NoteItem>?,
        documents: List<DocumentItem>?,
        chats: List<ChatThread>?,
        todos: List<TodoItem>? = null,
    ): List<SearchHitItem> {
        if (hits.isEmpty()) return hits
        val noteKeys = notes?.let { list ->
            buildSet { list.forEach { add(it.id); add(it.path) } }
        }
        val docIds = documents?.mapTo(HashSet()) { it.id }
        val chatIds = chats?.mapTo(HashSet()) { it.id }
        val todoIds = todos?.mapTo(HashSet()) { it.id }
        return hits.filter { hit ->
            when (hit.kind) {
                "note" -> noteKeys == null || hit.id.substringBefore("#") in noteKeys
                "document" -> docIds == null || hit.id in docIds
                "chat" -> chatIds == null || hit.id in chatIds
                "todo" -> todoIds == null || hit.id in todoIds
                else -> true
            }
        }
    }

    private fun <T> resolveSurvivingId(
        activeId: String?,
        authoritative: Boolean,
        previous: List<T>,
        next: List<T>,
        idOf: (T) -> String,
    ): String? {
        if (!authoritative || activeId == null) return activeId
        val wasPresent = previous.any { idOf(it) == activeId }
        val stillPresent = next.any { idOf(it) == activeId }
        return if (wasPresent && !stillPresent) null else activeId
    }

    private fun resolveSurvivingNoteId(
        activeId: String?,
        authoritative: Boolean,
        previous: List<NoteItem>,
        next: List<NoteItem>,
    ): String? {
        if (!authoritative || activeId == null) return activeId
        val wasPresent = previous.any { it.id == activeId || it.path == activeId }
        val stillPresent = next.any { it.id == activeId || it.path == activeId }
        return if (wasPresent && !stillPresent) null else activeId
    }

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
        val authoritative = snap.syncCursor > 0L || snap.lastSyncEpochMs > 0L || snap.syncEpoch.isNotBlank()
        val evictedNotes = syncEngine.evictedNoteKeys()
        val todos = syncEngine.visibleTodos()
        val notes = syncEngine.visibleNotes()
        val docs = syncEngine.visibleDocuments()
        val chats = syncEngine.visibleChats()
        val nextTodos = if (authoritative || todos.isNotEmpty() || snap.todos.isNotEmpty()) todos else cur.todos
        val notesAuthoritative = authoritative || notes.isNotEmpty() || snap.notes.isNotEmpty() || evictedNotes.isNotEmpty()
        val nextNotes = if (notesAuthoritative) notes else cur.notes
        val nextDocs = if (authoritative || docs.isNotEmpty() || snap.documents.isNotEmpty()) docs else cur.documents
        val invalidatedChatIds = snap.chats.asSequence()
            .filter { !it.deleted && it.detailInvalidated }
            .mapTo(HashSet()) { it.id }
        val nextChats = if (authoritative) {
            mergeChatsPreservingDetails(cur.chats, chats, cur.isStreaming, cur.activeChatId, invalidatedChatIds = invalidatedChatIds)
        } else {
            cur.chats
        }
        val nextActiveChatId = if (authoritative) {
            resolveActiveChatId(cur.activeChatId, nextChats, cur.isStreaming)
        } else {
            cur.activeChatId
        }
        val nextSearchHits = when {
            authoritative -> pruneSearchHitsForCollections(cur.searchHits, nextNotes, nextDocs, nextChats, nextTodos)
            evictedNotes.isNotEmpty() -> cur.searchHits.filterNot { it.kind == "note" && it.id.substringBefore("#") in evictedNotes }
            else -> cur.searchHits
        }
        return cur.copy(
            todos = nextTodos,
            activeTodoId = resolveSurvivingId(cur.activeTodoId, authoritative, cur.todos, nextTodos) { it.id },
            notes = nextNotes,
            activeNoteId = resolveSurvivingNoteId(cur.activeNoteId, notesAuthoritative, cur.notes, nextNotes),
            documents = nextDocs,
            activeDocId = resolveSurvivingId(cur.activeDocId, authoritative, cur.documents, nextDocs) { it.id },
            chats = nextChats,
            activeChatId = nextActiveChatId,
            searchHits = nextSearchHits,
            pendingUploads = snap.pendingUploads,
        )
    }

    fun mergeChatsPreservingDetails(
        existing: List<ChatThread>,
        incoming: List<ChatThread>,
        isStreaming: Boolean = false,
        activeChatId: String? = null,
        hydratedChatIds: Set<String> = emptySet(),
        invalidatedChatIds: Set<String> = emptySet(),
    ): List<ChatThread> {
        val existingById = existing.associateBy { it.id }
        val merged = incoming.map { snapChat ->
            val prev = existingById[snapChat.id] ?: return@map snapChat
            val incomingHydrated = snapChat.messagesLoaded || snapChat.id in hydratedChatIds
            val isStreamingChat = prev.messages.any { it.streaming }
            val invalidated = !incomingHydrated && !isStreamingChat && (
                snapChat.id in invalidatedChatIds ||
                    SyncMerge.isChatTimestampUpdated(prev.updatedAt, snapChat.updatedAt)
            )
            val keepPrevMessages = isStreamingChat || (!invalidated && prev.messages.isNotEmpty() && !incomingHydrated)
            val keepPrevWidgets = !invalidated && (!incomingHydrated || snapChat.widgetsLoadFailed)
            snapChat.copy(
                title = snapChat.title.ifBlank { prev.title },
                group = snapChat.group.ifBlank { prev.group },
                updated = snapChat.updated.ifBlank { prev.updated },
                updatedAt = snapChat.updatedAt.ifBlank { prev.updatedAt },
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
