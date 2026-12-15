// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncPhase
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.atomic.AtomicReference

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
    ): TonaClient = buildClientInternal(
        session = session,
        store = store,
        state = state,
        syncEngine = syncEngine,
        hooks = ClientHooks(
            stringProvider = stringProvider,
            onRevoked = {
                state.update {
                    TonaStateReducers.clearWorkspaceFields(it).copy(
                        authRevoked = true,
                        isLocked = false,
                        biometricError = null,
                    )
                }
                onRevoked()
            },
        ),
    )

    internal fun buildClientForHost(
        session: StoredSession,
        host: SessionHost,
        store: SessionStore,
        syncEngine: SyncEngine,
        onRevoked: () -> Unit,
    ): TonaClient = buildClientInternal(
        session = session,
        store = store,
        state = host.state,
        syncEngine = syncEngine,
        hooks = ClientHooks(
            stringProvider = host::str,
            onRevoked = onRevoked,
            isClientActive = { c -> host.client === c && !c.isDetached() },
        ),
    )

    internal data class ClientHooks(
        val stringProvider: (Int) -> String = { "" },
        val onRevoked: () -> Unit = {},
        val isClientActive: (TonaClient) -> Boolean = { !it.isDetached() },
    )

    private fun buildClientInternal(
        session: StoredSession,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        syncEngine: SyncEngine?,
        hooks: ClientHooks,
    ): TonaClient {
        val clientRef = AtomicReference<TonaClient?>(null)
        val expectedDeviceId = AtomicReference<String?>(session.deviceId)
        val expectedDeviceToken = AtomicReference<String?>(session.deviceToken)
        val client = TonaClient(
            baseUrl = session.baseUrl,
            cookieHeader = session.cookieHeader,
            deviceToken = session.deviceToken,
            deviceId = session.deviceId,
            onSessionRefreshed = { auth ->
                val self = clientRef.get()
                if (self != null && hooks.isClientActive(self)) {
                    val nextToken = auth.deviceToken ?: expectedDeviceToken.get()
                    val nextId = auth.deviceId ?: expectedDeviceId.get()
                    val updated = session.copy(
                        cookieHeader = auth.cookieHeader,
                        deviceToken = nextToken,
                        deviceId = nextId,
                        tokenlessLan = session.tokenlessLan && auth.cookieHeader.isBlank() && nextToken == null,
                    )
                    if (store.saveSessionIfMatching(updated, session.baseUrl, expectedDeviceId.get())) {
                        expectedDeviceId.set(nextId)
                        expectedDeviceToken.set(nextToken)
                        if (hooks.isClientActive(self)) state.update { it.copy(authRevoked = false) }
                    }
                }
            },
            onAuthRevoked = {
                val self = clientRef.get()
                if (self != null && hooks.isClientActive(self)) {
                    val devId = self.lastKnownDeviceId() ?: expectedDeviceId.get()
                    val devToken = self.lastKnownDeviceToken()
                    val cleared = store.clearSessionIfMatching(session.baseUrl, devId, expectedDeviceToken = devToken)
                    if (cleared) {
                        syncEngine?.attachTransport(null)
                        syncEngine?.setOfflineOverride(null)
                        if (syncEngine != null) runBlocking { syncEngine.clearLocalWorkspace() }
                        store.notifyAuthRevoked()
                        hooks.onRevoked()
                    }
                }
            },
        )
        client.stringProvider = hooks.stringProvider
        client.sessionStore = store
        client.tokenlessLan = session.tokenlessLan
        clientRef.set(client)
        return client
    }

    internal data class PairingConfig(
        val info: ParsedPairingUrl,
        val displayName: String?,
        val qrHint: String,
        val keystoreNotice: String,
        val connectionFailed: String,
        val pairedBannerOf: (String, String) -> String,
    )

    internal data class PairingLifecycle(
        val isClientActive: (TonaClient) -> Boolean = { !it.isDetached() },
        val isPairingActive: () -> Boolean = { true },
        val onBeforeCommit: suspend () -> Unit = {},
        val withStorageLock: suspend (suspend () -> TonaClient?) -> TonaClient? = { block -> block() },
        val onClientReady: (TonaClient) -> Unit = {},
        val revokeStale: suspend (StoredSession, StoredSession) -> Unit = { old, new -> StaleSessionRevoker.revoke(old, new) },
    )

    private data class PairedCandidate(val client: TonaClient, val session: StoredSession, val wasOfflineDemo: Boolean)

    @Volatile
    internal var pairingProbeClientForTest: ((String) -> TonaClient)? = null

    suspend fun pairWithHost(
        config: PairingConfig,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        syncEngine: SyncEngine? = null,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
        isClientActive: (TonaClient) -> Boolean = { !it.isDetached() },
    ): Result<Pair<TonaClient, StoredSession>> = suspendRunCatching {
        val info = config.info
        val candidate = (pairingProbeClientForTest?.invoke(info.baseUrl) ?: TonaClient(info.baseUrl))
            .also { it.stringProvider = stringProvider }
        val token = info.token
        val auth = if (token != null) {
            candidate.exchangePairingToken(token)
        } else {
            if (!candidate.checkSession()) throw TonaApiException(401, config.qrHint)
            PairingAuthResult(
                cookieHeader = candidate.currentCookie(),
                deviceToken = candidate.currentDeviceToken(),
                deviceId = candidate.currentDeviceId(),
            )
        }
        val name = config.displayName?.ifBlank { null } ?: info.host
        val isTokenless = token == null && auth.cookieHeader.isBlank() && auth.deviceToken == null
        if (isTokenless && (!PairingUrl.isPrivateLanHost(info.host) || !SessionStore.isPrivateLanBaseUrl(info.baseUrl))) {
            throw TonaApiException(401, config.qrHint)
        }
        val session = StoredSession(
            serverName = name,
            baseUrl = info.baseUrl,
            cookieHeader = auth.cookieHeader,
            transport = info.transport,
            deviceToken = auth.deviceToken,
            deviceId = auth.deviceId,
            tokenlessLan = isTokenless,
        )
        val hooks = ClientHooks(
            stringProvider = stringProvider,
            onRevoked = onRevoked,
            isClientActive = isClientActive,
        )
        val wired = buildClientInternal(session, store, state, syncEngine, hooks)
        wired to session
    }

    suspend fun completePairing(
        config: PairingConfig,
        store: SessionStore,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        stringProvider: (Int) -> String = { "" },
        onRevoked: () -> Unit = {},
        lifecycle: PairingLifecycle = PairingLifecycle(),
    ): TonaClient? {
        if (!lifecycle.isPairingActive()) return null
        val wasOfflineDemo = state.value.offlineDemo
        var finished = false
        state.update { if (!lifecycle.isPairingActive()) it else it.copy(isBusy = true, errorMessage = null, authRevoked = false) }
        try {
            val result = pairWithHost(config, store, state, syncEngine, stringProvider, onRevoked, lifecycle.isClientActive)
            return result.fold(
                onSuccess = { (candidate, session) ->
                    val paired = PairedCandidate(candidate, session, wasOfflineDemo)
                    commitPairedSession(config, store, syncEngine, state, lifecycle, paired)?.also { finished = true }
                },
                onFailure = { err ->
                    if (!lifecycle.isPairingActive()) return@fold null
                    val msg = (err as? TonaApiException)?.resolveMessage(stringProvider)?.ifBlank { null }
                        ?: err.message
                        ?: config.connectionFailed
                    state.update { it.copy(isBusy = false, errorMessage = msg) }
                    finished = true
                    null
                },
            )
        } finally {
            if (!finished && lifecycle.isPairingActive()) {
                state.update { it.copy(isBusy = false) }
            }
        }
    }

    private suspend fun commitPairedSession(
        config: PairingConfig,
        store: SessionStore,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        lifecycle: PairingLifecycle,
        paired: PairedCandidate,
    ): TonaClient? {
        if (!lifecycle.isPairingActive()) return null
        lifecycle.onBeforeCommit()
        return lifecycle.withStorageLock {
            if (!lifecycle.isPairingActive()) return@withStorageLock null
            val previousSession = store.loadSessionAsync()
            val previousBaseUrl = previousSession?.baseUrl?.trim()?.trimEnd('/').orEmpty()
            val nextBaseUrl = config.info.baseUrl.trim().trimEnd('/')
            val resetWorkspace = paired.wasOfflineDemo ||
                previousBaseUrl.isEmpty() ||
                !previousBaseUrl.equals(nextBaseUrl, ignoreCase = true)
            if (resetWorkspace) syncEngine.clearLocalWorkspace()
            if (!lifecycle.isPairingActive()) return@withStorageLock null
            syncEngine.setOfflineOverride(null)
            lifecycle.onClientReady(paired.client)
            syncEngine.attachTransport(paired.client)
            val persisted = store.saveSessionAsync(paired.session)
            previousSession?.let { lifecycle.revokeStale(it, paired.session) }
            val banner = if (persisted) config.pairedBannerOf(paired.session.serverName, config.info.hostLabel) else config.keystoreNotice
            if (!lifecycle.isPairingActive()) return@withStorageLock null
            state.update { cur ->
                if (!lifecycle.isPairingActive()) return@update cur
                val base = if (resetWorkspace) {
                    TonaStateReducers.clearWorkspaceFields(cur)
                } else {
                    cur.copy(
                        isStreaming = false,
                        compatibility = CompatibilityState.Unknown,
                        canvasOpen = false,
                        activeTodoId = null,
                        activeDocId = null,
                        activeNoteId = null,
                    )
                }
                base.copy(
                    isInitializing = false,
                    isBusy = false,
                    showOnboarding = false,
                    offlineDemo = false,
                    activeTab = MainTab.CHAT,
                    server = ServerProfile(paired.session.serverName, config.info.baseUrl, config.info.hostLabel, config.info.transport),
                    statusBanner = banner,
                )
            }
            paired.client
        }
    }

    suspend fun fetchRemoteSnapshot(
        activeClient: TonaClient,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        isSessionCurrent: () -> Boolean = { true },
    ) {
        val syncGen = syncEngine.currentTransportGeneration()
        fun isCurrent(): Boolean = !activeClient.isDetached() &&
            !state.value.authRevoked &&
            syncEngine.currentTransportGeneration() == syncGen &&
            isSessionCurrent()
        if (!isCurrent()) return
        state.update { it.copy(isBusy = true) }
        try {
            val compat = suspendRunCatching {
                ApiCompatibility.evaluateServerCompatibility(activeClient.fetchServerInfo())
            }.getOrDefault(CompatibilityState.Unknown)
            if (!isCurrent()) return
            state.update { if (!isCurrent()) it else it.copy(compatibility = compat) }

            val syncSupported = compat !is CompatibilityState.ServerUpdateRequired &&
                compat !is CompatibilityState.AppUpdateRequired &&
                !(compat is CompatibilityState.Degraded && ApiCompatibility.CAP_SYNC_V1 in compat.missingCapabilities)
            val prevPullGen = syncEngine.currentPullGeneration()
            val syncStatus = if (syncSupported) syncEngine.syncNow() else null
            val pullAdvanced = syncStatus != null && syncStatus.pullGeneration != prevPullGen
            val syncSucceeded = syncStatus != null &&
                (pullAdvanced || (syncStatus.phase is SyncPhase.Synced && syncStatus.lastSyncEpochMs > 0L))
            if (!isCurrent()) return
            val models = suspendRunCatching { activeClient.listModels() }.getOrDefault(emptyList())
            val refresh = if (syncSucceeded) {
                val chats = hydrateActiveChat(activeClient, syncEngine, state, syncGen, ::isCurrent) ?: return
                RestFallbackOutcome(chats, todosUpdated = true, notesUpdated = true, docsUpdated = true)
            } else {
                refreshFromRestFallback(activeClient, syncEngine, state, syncGen, ::isCurrent) ?: return
            }
            if (!isCurrent()) return
            val modelName = models.firstOrNull { it.loaded }?.name
                ?: models.firstOrNull()?.name
                ?: state.value.activeModel
            val update = TonaStateReducers.RemoteRefreshUpdate(
                models, modelName, syncEngine.visibleTodos(), syncEngine.visibleDocuments(), syncEngine.visibleNotes(),
                refresh.chats, refresh.todosUpdated, refresh.notesUpdated, refresh.docsUpdated,
            )
            state.update { if (!isCurrent()) it else TonaStateReducers.applyRemoteRefresh(it, update) }
        } finally {
            if (isCurrent() || state.value.authRevoked) {
                state.update { it.copy(isBusy = false) }
            }
        }
    }

    private data class RestFallbackOutcome(
        val chats: List<ChatThread>?, val todosUpdated: Boolean, val notesUpdated: Boolean, val docsUpdated: Boolean,
    )

    private suspend fun refreshFromRestFallback(
        activeClient: TonaClient, syncEngine: SyncEngine, state: MutableStateFlow<TonaUiState>,
        syncGen: Long, isCurrent: () -> Boolean,
    ): RestFallbackOutcome? {
        val expectedSyncGen = syncEngine.currentSyncMutationGeneration()
        val chatsRes = suspendRunCatching { activeClient.listChats() }
        val todos = fetchAllRestTodos(activeClient)
        val docsRes = suspendRunCatching { activeClient.listDocuments() }
        val notesRes = suspendRunCatching { activeClient.listNotes() }
        if (!isCurrent()) return null
        var selfEvictions = 0
        val mergedChats = chatsRes.getOrNull()?.let { fetchedChats ->
            val ctx = ChatFallbackHydrator.HydrationContext(
                syncEngine, state, syncGen, expectedSyncGen, isCurrent, onEvicted = { selfEvictions++ },
            )
            ChatFallbackHydrator.loadVerifiedSharedChats(activeClient, fetchedChats, ctx)
                ?: if (!isCurrent()) return null else null
        }
        val notes = notesRes.getOrNull()
        val docs = docsRes.getOrNull()
        if (todos != null || notes != null || docs != null || mergedChats != null) {
            val committed = syncEngine.mergeRemoteRefresh(
                todos, notes, docs, mergedChats, syncGen, expectedSyncGen + selfEvictions,
            )
            if (!committed) return null
        }
        return RestFallbackOutcome(mergedChats, todos != null, notes != null, docs != null)
    }

    private suspend fun fetchAllRestTodos(activeClient: TonaClient): List<TodoItem>? {
        val open = suspendRunCatching { activeClient.listTodos("all") }.getOrNull() ?: return null
        val completed = suspendRunCatching { activeClient.listTodos("completed") }.getOrNull() ?: return null
        val byId = LinkedHashMap<String, TodoItem>(open.size + completed.size)
        for (item in open) byId[item.id] = item
        for (item in completed) byId[item.id] = item
        return byId.values.toList()
    }

    private suspend fun hydrateActiveChat(
        activeClient: TonaClient, syncEngine: SyncEngine, state: MutableStateFlow<TonaUiState>,
        syncGen: Long, isCurrent: () -> Boolean,
    ): List<ChatThread>? {
        val hydrateSyncGen = syncEngine.currentSyncMutationGeneration()
        val chats = syncEngine.visibleChats()
        val target = state.value.activeChatId?.let { id -> chats.firstOrNull { it.id == id } } ?: chats.firstOrNull()
            ?: return chats
        return try {
            val hydrated = activeClient.getChat(target.id)
            if (!isCurrent()) return null
            val committed = syncEngine.upsertCachedChat(hydrated, expectedGeneration = syncGen, expectedSyncGeneration = hydrateSyncGen)
            if (committed) chats.map { if (it.id == hydrated.id) hydrated else it } else syncEngine.visibleChats()
        } catch (err: CancellationException) {
            throw err
        } catch (err: Exception) {
            if (!isCurrent()) return null
            if (isEntityEvictionError(err)) {
                syncEngine.evictCachedChat(target.id, expectedGeneration = syncGen)
                state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, target.id) }
            }
            syncEngine.visibleChats()
        }
    }

    suspend fun streamLiveMessage(
        activeClient: TonaClient, syncEngine: SyncEngine, prompt: String,
        state: MutableStateFlow<TonaUiState>, streamingText: MutableStateFlow<String>,
        stringProvider: (Int) -> String = { "" },
    ) = TonaRemoteDetailActions.streamLiveMessage(activeClient, syncEngine, prompt, state, streamingText, stringProvider)

    suspend fun uploadOrQueueDocument(
        activeClient: TonaClient, syncEngine: SyncEngine, state: MutableStateFlow<TonaUiState>,
        filename: String, mimeType: String, bytes: ByteArray, queuedBanner: String,
    ) = TonaRemoteDetailActions.uploadOrQueueDocument(activeClient, syncEngine, state, filename, mimeType, bytes, queuedBanner)

    suspend fun signOutAndClear(
        activeClient: TonaClient?,
        revokeAll: Boolean,
        syncEngine: SyncEngine,
        store: SessionStore,
        state: MutableStateFlow<TonaUiState>,
        banner: String,
    ): Boolean {
        if (revokeAll) {
            val revoked = activeClient != null && activeClient.revokeAllSessions()
            if (!revoked) return false
            clearLocalSignOutState(syncEngine, store, state, banner)
            return true
        }
        activeClient?.syncCredentialsFromStore(store)
        clearLocalSignOutState(syncEngine, store, state, banner)
        if (activeClient != null) revokeRemoteBestEffort(activeClient, revokeAll = false)
        return true
    }

    internal suspend fun clearLocalSignOutState(
        syncEngine: SyncEngine, store: SessionStore, state: MutableStateFlow<TonaUiState>,
        banner: String, isCurrent: () -> Boolean = { true },
    ) {
        syncEngine.setOfflineOverride(null)
        syncEngine.clearLocalWorkspace()
        store.clearSessionAsync()
        if (!isCurrent()) return
        state.update {
            if (!isCurrent()) return@update it
            TonaStateReducers.clearWorkspaceFields(it).copy(
                isInitializing = false, isBusy = false, isLocked = false, biometricError = null,
                showOnboarding = true, offlineDemo = false, statusBanner = banner,
            )
        }
        if (isCurrent()) store.notifyAuthRevoked()
    }

    internal suspend fun revokeRemoteBestEffort(
        activeClient: TonaClient, revokeAll: Boolean, timeoutMs: Long = TonaClient.SIGN_OUT_TIMEOUT_MS,
    ) {
        withTimeoutOrNull(timeoutMs) {
            suspendRunCatching { if (revokeAll) activeClient.revokeAllSessions() else activeClient.signOut() }
        }
    }

    suspend fun loadDocumentDetailAndCache(
        activeClient: TonaClient, syncEngine: SyncEngine, docId: String,
        state: MutableStateFlow<TonaUiState>, docPreview: MutableStateFlow<DocumentPreviewData?>? = null,
    ): Boolean = TonaRemoteDetailActions.loadDocumentDetailAndCache(activeClient, syncEngine, docId, state, docPreview)

    suspend fun loadNoteDetailAndCache(
        activeClient: TonaClient, syncEngine: SyncEngine, note: NoteItem, state: MutableStateFlow<TonaUiState>,
    ) = TonaRemoteDetailActions.loadNoteDetailAndCache(activeClient, syncEngine, note, state)

    suspend fun loadNoteVersionBody(
        activeClient: TonaClient, syncEngine: SyncEngine, note: NoteItem, versionId: String,
        state: MutableStateFlow<TonaUiState>,
    ) = TonaRemoteDetailActions.loadNoteVersionBody(activeClient, syncEngine, note, versionId, state)

    fun mergeSnapshotIntoUiState(
        cur: TonaUiState, snap: dev.tona.mobile.sync.WorkspaceSnapshot, syncEngine: SyncEngine,
    ): TonaUiState = TonaStateReducers.mergeSnapshotIntoUiState(cur, snap, syncEngine)

    internal fun mergeChatsPreservingDetails(
        existing: List<ChatThread>, incoming: List<ChatThread>,
        isStreaming: Boolean = false, activeChatId: String? = null, hydratedChatIds: Set<String> = emptySet(),
    ): List<ChatThread> =
        TonaStateReducers.mergeChatsPreservingDetails(existing, incoming, isStreaming, activeChatId, hydratedChatIds)
}
