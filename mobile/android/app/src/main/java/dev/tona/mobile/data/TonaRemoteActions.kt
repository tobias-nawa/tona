// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncPhase
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Remote server operations (pairing, full refresh, and live SSE chat streaming) extracted from
 * [TonaAppViewModel] to keep each file concise and modular.
 */
internal object TonaRemoteActions {
    fun buildClient(
        session: StoredSession,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        syncEngine: SyncEngine? = null,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
    ): TonaClient = TonaClient(
        baseUrl = session.baseUrl,
        cookieHeader = session.cookieHeader,
        deviceToken = session.deviceToken,
        deviceId = session.deviceId,
        onSessionRefreshed = { auth ->
            store.saveSession(
                session.copy(
                    cookieHeader = auth.cookieHeader,
                    deviceToken = auth.deviceToken ?: session.deviceToken,
                    deviceId = auth.deviceId ?: session.deviceId,
                ),
            )
            state.update { it.copy(authRevoked = false) }
        },
        onAuthRevoked = {
            onRevoked()
            store.clearSession()
            syncEngine?.attachTransport(null)
            syncEngine?.setOfflineOverride(null)
            if (syncEngine != null) {
                runBlocking { syncEngine.clearLocalWorkspace() }
            }
            state.update { TonaStateReducers.clearWorkspaceFields(it).copy(authRevoked = true) }
        },
    ).also { it.stringProvider = stringProvider }

    suspend fun pairWithHost(
        config: PairingConfig,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        syncEngine: SyncEngine? = null,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
    ): Result<Pair<TonaClient, StoredSession>> = suspendRunCatching {
        val info = config.info
        val candidate = TonaClient(info.baseUrl).also { it.stringProvider = stringProvider }
        val token = info.token
        val auth = if (token != null) {
            candidate.exchangePairingToken(token)
        } else {
            if (!candidate.checkSession()) throw TonaApiException(401, config.qrHint)
            PairingAuthResult(cookieHeader = "")
        }
        val name = config.displayName?.ifBlank { null } ?: info.host
        val session = StoredSession(
            serverName = name,
            baseUrl = info.baseUrl,
            cookieHeader = auth.cookieHeader,
            transport = info.transport,
            deviceToken = auth.deviceToken,
            deviceId = auth.deviceId,
        )
        val wired = buildClient(session, store, state, syncEngine, stringProvider, onRevoked)
        wired to session
    }

    internal data class PairingConfig(
        val info: ParsedPairingUrl,
        val displayName: String?,
        val qrHint: String,
        val keystoreNotice: String,
        val connectionFailed: String,
        val pairedBannerOf: (String, String) -> String,
    )

    suspend fun completePairing(
        config: PairingConfig,
        store: SessionStore,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
    ): TonaClient? {
        val wasOfflineDemo = state.value.offlineDemo
        val previousBaseUrl = state.value.server.baseUrl.trimEnd('/')
        state.update { it.copy(isBusy = true, errorMessage = null, authRevoked = false) }
        val result = pairWithHost(config, store, state, syncEngine, stringProvider, onRevoked)
        return result.fold(
            onSuccess = { (candidate, session) ->
                val nextBaseUrl = config.info.baseUrl.trimEnd('/')
                val resetWorkspace = wasOfflineDemo ||
                    previousBaseUrl.isEmpty() ||
                    !previousBaseUrl.equals(nextBaseUrl, ignoreCase = true)
                if (resetWorkspace) {
                    syncEngine.clearLocalWorkspace()
                }
                syncEngine.setOfflineOverride(null)
                syncEngine.attachTransport(candidate)
                val persisted = store.saveSessionAsync(session)
                val banner = if (persisted) {
                    config.pairedBannerOf(session.serverName, config.info.hostLabel)
                } else {
                    config.keystoreNotice
                }
                state.update { cur ->
                    val base = if (resetWorkspace) {
                        TonaStateReducers.clearWorkspaceFields(cur)
                    } else {
                        cur.copy(isStreaming = false, compatibility = CompatibilityState.Unknown)
                    }
                    base.copy(
                        isInitializing = false,
                        isBusy = false,
                        showOnboarding = false,
                        offlineDemo = false,
                        activeTab = MainTab.CHAT,
                        server = ServerProfile(session.serverName, config.info.baseUrl, config.info.hostLabel, config.info.transport),
                        statusBanner = banner,
                    )
                }
                candidate
            },
            onFailure = { err ->
                val msg = (err as? TonaApiException)?.resolveMessage(stringProvider)?.ifBlank { null }
                    ?: err.message
                    ?: config.connectionFailed
                state.update { it.copy(isBusy = false, errorMessage = msg) }
                null
            },
        )
    }

    suspend fun fetchRemoteSnapshot(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
    ) {
        state.update { it.copy(isBusy = true) }
        try {
            val compat = suspendRunCatching {
                ApiCompatibility.evaluateServerCompatibility(activeClient.fetchServerInfo())
            }.getOrDefault(CompatibilityState.Unknown)
            if (state.value.authRevoked) return
            state.update { if (it.authRevoked) it else it.copy(compatibility = compat) }

            val syncSupported = compat !is CompatibilityState.ServerUpdateRequired &&
                compat !is CompatibilityState.AppUpdateRequired &&
                !(compat is CompatibilityState.Degraded && ApiCompatibility.CAP_SYNC_V1 in compat.missingCapabilities)
            val syncStatus = if (syncSupported) syncEngine.syncNow() else null
            val syncSucceeded = syncStatus != null &&
                syncStatus.phase is SyncPhase.Synced &&
                syncStatus.lastSyncEpochMs > 0L
            if (state.value.authRevoked) return
            val models = suspendRunCatching { activeClient.listModels() }.getOrDefault(emptyList())
            val mergedChats = if (syncSucceeded) {
                val (hydratedChats, hydratedActive) = hydrateActiveChat(activeClient, syncEngine.visibleChats(), state.value.activeChatId)
                if (state.value.authRevoked) return
                if (hydratedActive != null) syncEngine.upsertCachedChat(hydratedActive)
                hydratedChats
            } else {
                refreshFromRestFallback(activeClient, syncEngine, state) ?: return
            }
            if (state.value.authRevoked) return
            val modelName = models.firstOrNull { it.loaded }?.name
                ?: models.firstOrNull()?.name
                ?: state.value.activeModel
            state.update {
                if (it.authRevoked) return@update it
                val nextChats = if (syncSucceeded || mergedChats.isNotEmpty()) {
                    mergeChatsPreservingDetails(it.chats, mergedChats, it.isStreaming, it.activeChatId)
                } else {
                    it.chats
                }
                it.copy(
                    models = models.ifEmpty { it.models },
                    activeModel = modelName,
                    chats = nextChats,
                    activeChatId = TonaStateReducers.resolveActiveChatId(it.activeChatId, nextChats, it.isStreaming),
                    todos = syncEngine.visibleTodos(),
                    documents = syncEngine.visibleDocuments(),
                    notes = syncEngine.visibleNotes(),
                )
            }
        } finally {
            state.update { it.copy(isBusy = false) }
        }
    }

    private suspend fun refreshFromRestFallback(
        activeClient: TonaClient, syncEngine: SyncEngine, state: MutableStateFlow<TonaUiState>,
    ): List<ChatThread>? {
        val chats = suspendRunCatching { activeClient.listChats() }.getOrDefault(emptyList())
        val todos = suspendRunCatching { activeClient.listTodos() }.getOrDefault(emptyList())
        val docs = suspendRunCatching { activeClient.listDocuments() }.getOrDefault(emptyList())
        val notes = suspendRunCatching { activeClient.listNotes() }.getOrDefault(emptyList())
        if (state.value.authRevoked) return null
        val (mergedChats, _) = hydrateActiveChat(activeClient, chats, state.value.activeChatId)
        if (state.value.authRevoked) return null
        if (todos.isNotEmpty() || notes.isNotEmpty() || docs.isNotEmpty() || mergedChats.isNotEmpty()) {
            syncEngine.mergeRemoteRefresh(todos = todos, notes = notes, documents = docs, chats = mergedChats)
        }
        return mergedChats
    }

    private suspend fun hydrateActiveChat(
        activeClient: TonaClient, chats: List<ChatThread>, activeChatId: String?,
    ): Pair<List<ChatThread>, ChatThread?> {
        val target = activeChatId?.let { id -> chats.firstOrNull { it.id == id } } ?: chats.firstOrNull()
        val hydrated = target?.let { c -> suspendRunCatching { activeClient.getChat(c.id) }.getOrDefault(c) }
            ?: return chats to null
        return chats.map { if (it.id == hydrated.id) hydrated else it } to hydrated
    }

    suspend fun streamLiveMessage(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
        streamingText: MutableStateFlow<String>,
        stringProvider: (Int) -> String = { "" },
    ) {
        val chatId = ensureLiveChat(activeClient, syncEngine, prompt, state) ?: return
        val stamp = System.currentTimeMillis().toString()
        val userMsg = ChatMessage(id = "u-$stamp", role = "user", text = prompt)
        val draftMsg = ChatMessage(id = "a-$stamp", role = "assistant", streaming = true)
        streamingText.value = ""
        state.update {
            TonaStateReducers.appendMessages(it, chatId, listOf(userMsg, draftMsg)).copy(isStreaming = true)
        }
        try {
            val full = activeClient.streamMessage(chatId, prompt) { snapshot ->
                streamingText.value = snapshot
            }
            streamingText.value = ""
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, full, false).copy(isStreaming = false)
            }
            val synced = suspendRunCatching { activeClient.getChat(chatId) }.getOrNull()
            if (synced != null) {
                syncEngine.upsertCachedChat(synced)
                state.update { cur -> cur.copy(chats = cur.chats.map { if (it.id == synced.id) synced else it }) }
            } else {
                state.value.chats.firstOrNull { it.id == chatId }?.let { syncEngine.upsertCachedChat(it) }
            }
        } catch (err: CancellationException) {
            val partial = streamingText.value
            streamingText.value = ""
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, partial, false).copy(isStreaming = false)
            }
            throw err
        } catch (err: Exception) {
            val resolved = (err as? TonaApiException)?.resolveMessage(stringProvider)?.takeIf(String::isNotBlank)
            val fallback = resolveLocalizedString(R.string.error_server_unreachable, stringProvider, "Could not reach server.")
            val msg = resolved ?: err.message?.takeIf(String::isNotBlank) ?: fallback
            streamingText.value = ""
            state.update {
                TonaStateReducers.updateStreaming(it, chatId, draftMsg.id, msg, false).copy(isStreaming = false)
            }
        }
    }

    private suspend fun ensureLiveChat(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        prompt: String,
        state: MutableStateFlow<TonaUiState>,
    ): String? {
        state.value.activeChat?.id?.let { return it }
        val created = suspendRunCatching { activeClient.createChat(prompt.take(48)) }
            .onFailure { err -> state.update { it.copy(errorMessage = err.message) } }
            .getOrNull() ?: return null
        syncEngine.upsertCachedChat(created)
        state.update { cur -> cur.copy(chats = listOf(created) + cur.chats.filterNot { it.id == created.id }, activeChatId = created.id) }
        return created.id
    }

    suspend fun uploadOrQueueDocument(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        filename: String,
        mimeType: String,
        bytes: ByteArray,
        queuedBanner: String,
    ) {
        state.update { it.copy(isBusy = true) }
        try {
            suspendRunCatching { activeClient.uploadDocument(filename, bytes) }.onSuccess { doc ->
                syncEngine.updateCachedDocument(doc)
                state.update {
                    it.copy(
                        documents = listOf(doc) + it.documents.filterNot { existing -> existing.id == doc.id },
                        activeTab = MainTab.DOCS,
                        selectedDocFolder = doc.folder,
                    )
                }
            }.onFailure { err ->
                val apiCode = (err as? TonaApiException)?.code
                if (state.value.authRevoked || apiCode in ShareBatchUploader.NON_QUEUEABLE_HTTP_CODES) {
                    if (!state.value.authRevoked) {
                        state.update { it.copy(errorMessage = err.message ?: "HTTP ${apiCode ?: 0}") }
                    }
                    return@onFailure
                }
                syncEngine.queueUpload(filename, mimeType, bytes, suggestedFolder = "Inbox")
                state.update {
                    it.copy(
                        pendingUploads = syncEngine.snapshot.value.pendingUploads,
                        activeTab = MainTab.DOCS,
                        statusBanner = queuedBanner,
                    )
                }
            }
        } finally {
            state.update { it.copy(isBusy = false) }
        }
    }

    suspend fun signOutAndClear(
        activeClient: TonaClient?,
        revokeAll: Boolean,
        syncEngine: SyncEngine,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        banner: String,
    ) {
        clearLocalSignOutState(syncEngine, store, state, banner)
        if (activeClient != null) {
            revokeRemoteBestEffort(activeClient, revokeAll)
        }
    }

    internal suspend fun clearLocalSignOutState(
        syncEngine: SyncEngine,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        banner: String,
    ) {
        syncEngine.setOfflineOverride(null)
        syncEngine.clearLocalWorkspace()
        store.clearSessionAsync()
        state.update {
            TonaStateReducers.clearWorkspaceFields(it).copy(
                isInitializing = false,
                showOnboarding = true,
                offlineDemo = false,
                statusBanner = banner,
            )
        }
    }

    internal suspend fun revokeRemoteBestEffort(
        activeClient: TonaClient,
        revokeAll: Boolean,
        timeoutMs: Long = TonaClient.SIGN_OUT_TIMEOUT_MS,
    ) {
        withTimeoutOrNull(timeoutMs) {
            suspendRunCatching {
                if (revokeAll) activeClient.revokeAllSessions() else activeClient.signOut()
            }
        }
    }

    suspend fun loadDocumentDetailAndCache(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        docId: String,
        state: MutableStateFlow<TonaUiState>,
    ) {
        val detailed = suspendRunCatching { activeClient.getDocument(docId) }.getOrNull() ?: return
        syncEngine.updateCachedDocument(detailed)
        state.update { cur ->
            val exists = cur.documents.any { it.id == detailed.id }
            val nextDocs = if (exists) {
                cur.documents.map { if (it.id == detailed.id) mergeDocumentDetail(it, detailed) else it }
            } else {
                listOf(detailed) + cur.documents
            }
            cur.copy(documents = nextDocs)
        }
    }

    private fun mergeDocumentDetail(existing: DocumentItem, detailed: DocumentItem): DocumentItem = existing.copy(
        title = detailed.title.ifBlank { existing.title },
        filename = detailed.filename.ifBlank { existing.filename },
        folder = detailed.folder.ifBlank { existing.folder },
        date = detailed.date.ifBlank { existing.date },
        amount = detailed.amount.ifBlank { existing.amount },
        pages = if (detailed.pages > 0) detailed.pages else existing.pages,
        summary = detailed.summary.ifBlank { existing.summary },
        lineItems = detailed.lineItems.ifEmpty { existing.lineItems },
    )

    suspend fun loadNoteDetailAndCache(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        note: NoteItem,
        state: MutableStateFlow<TonaUiState>,
    ) {
        suspendRunCatching { activeClient.loadNoteDetail(note) }.onSuccess { loaded ->
            syncEngine.updateCachedNote(loaded)
            val resolved = syncEngine.visibleNotes()
                .firstOrNull { it.id == loaded.id || it.path == loaded.path } ?: loaded
            state.update { cur -> TonaStateReducers.upsertNote(cur, note, resolved) }
        }.onFailure {
            state.update { cur -> TonaStateReducers.clearMissingActiveNote(cur, note) }
        }
    }

    suspend fun loadNoteVersionBody(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        note: NoteItem,
        versionId: String,
        state: MutableStateFlow<TonaUiState>,
    ) {
        suspendRunCatching { activeClient.loadNoteVersion(note.path, versionId) }.onSuccess { body ->
            val current = state.value.notes.firstOrNull { it.id == note.id } ?: note
            val updatedNote = current.copy(
                versions = current.versions.map { v ->
                    if (v.id == versionId) v.copy(body = body, loaded = true) else v
                },
            )
            syncEngine.updateCachedNote(updatedNote)
            state.update { cur ->
                cur.copy(notes = cur.notes.map { n -> if (n.id == updatedNote.id) updatedNote else n })
            }
        }
    }

    fun mergeSnapshotIntoUiState(
        cur: TonaUiState, snap: dev.tona.mobile.sync.WorkspaceSnapshot, syncEngine: SyncEngine,
    ): TonaUiState {
        val authoritative = snap.syncCursor > 0L || snap.lastSyncEpochMs > 0L
        val todos = syncEngine.visibleTodos()
        val notes = syncEngine.visibleNotes()
        val docs = syncEngine.visibleDocuments()
        val chats = syncEngine.visibleChats()
        val nextChats = if (authoritative) mergeChatsPreservingDetails(cur.chats, chats, cur.isStreaming, cur.activeChatId) else cur.chats
        val nextActiveChatId = if (authoritative) TonaStateReducers.resolveActiveChatId(cur.activeChatId, nextChats, cur.isStreaming) else cur.activeChatId
        return cur.copy(
            todos = if (authoritative || todos.isNotEmpty() || snap.todos.isNotEmpty()) todos else cur.todos,
            notes = if (authoritative || notes.isNotEmpty() || snap.notes.isNotEmpty()) notes else cur.notes,
            documents = if (authoritative || docs.isNotEmpty() || snap.documents.isNotEmpty()) docs else cur.documents,
            chats = nextChats,
            activeChatId = nextActiveChatId,
            pendingUploads = snap.pendingUploads,
        )
    }

    internal fun mergeChatsPreservingDetails(
        existing: List<ChatThread>,
        incoming: List<ChatThread>,
        isStreaming: Boolean = false,
        activeChatId: String? = null,
    ): List<ChatThread> {
        val existingById = existing.associateBy { it.id }
        val merged = incoming.map { snapChat ->
            val prev = existingById[snapChat.id] ?: return@map snapChat
            val keepPrevMessages = prev.messages.any { it.streaming } ||
                (prev.messages.isNotEmpty() && (snapChat.messages.isEmpty() || prev.messages.size >= snapChat.messages.size))
            snapChat.copy(
                title = snapChat.title.ifBlank { prev.title },
                group = snapChat.group.ifBlank { prev.group },
                updated = snapChat.updated.ifBlank { prev.updated },
                messages = if (keepPrevMessages) prev.messages else snapChat.messages,
                widgets = snapChat.widgets.ifEmpty { prev.widgets },
            )
        }
        if (isStreaming && activeChatId != null && merged.none { it.id == activeChatId }) {
            val active = existingById[activeChatId]
            if (active != null) return listOf(active) + merged
        }
        return merged
    }
}
