// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.ConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/**
 * Coordinates [SyncEngine] observation, connectivity reconnect refreshes, cached snapshot hydration,
 * manual offline overrides, and remote refresh calls for [TonaAppViewModel].
 */
internal class SyncCoordinator(
    private val host: SessionHost,
    private val connectivity: ConnectivityObserver,
    private val syncEngine: SyncEngine,
    private val onActiveNoteInvalidated: (String) -> Unit = {},
    private val onActiveChatInvalidated: (String) -> Unit = {},
) {
    private var refreshJob: Job? = null
    private var syncJob: Job? = null

    init {
        host.registerSessionReset {
            refreshJob = null
            syncJob = null
        }
    }

    fun observe() {
        host.scope.launch {
            syncEngine.status.collect { status ->
                host.state.update { it.copy(syncStatus = status) }
            }
        }
        host.scope.launch {
            syncEngine.snapshot.collect { snap ->
                if (!host.state.value.showOnboarding && !host.state.value.isInitializing && !host.state.value.authRevoked) {
                    host.state.update { cur ->
                        if (cur.authRevoked) cur else TonaRemoteActions.mergeSnapshotIntoUiState(cur, snap, syncEngine)
                    }
                    val previewDocId = host.docPreview.value?.docId
                    if (previewDocId != null && host.state.value.documents.none { it.id == previewDocId }) {
                        host.docPreview.value = null
                    }
                    reloadActiveNoteIfUnloaded()
                    reloadActiveChatIfInvalidated(snap)
                }
            }
        }
        host.scope.launch {
            connectivity.isOnline.drop(1).collect { online ->
                syncEngine.refreshStatus()
                if (
                    online &&
                    !host.state.value.showOnboarding &&
                    !host.state.value.isInitializing &&
                    !host.state.value.authRevoked &&
                    !host.state.value.isLocked
                ) {
                    if (host.client != null) refreshFromServer() else syncNow()
                    reloadActiveNoteIfUnloaded()
                    reloadActiveChatIfInvalidated(syncEngine.snapshot.value)
                }
            }
        }
    }

    private fun reloadActiveChatIfInvalidated(snap: WorkspaceSnapshot) {
        val state = host.state.value
        val activeId = state.activeChatId ?: return
        if (state.showOnboarding || state.isInitializing || state.offlineDemo || state.isLocked || state.isStreaming) return
        val cached = snap.chats.firstOrNull { it.id == activeId && !it.deleted } ?: return
        if (cached.detailInvalidated) {
            onActiveChatInvalidated(activeId)
        }
    }

    private fun reloadActiveNoteIfUnloaded() {
        val state = host.state.value
        val activeId = state.activeNoteId ?: return
        if (state.showOnboarding || state.isInitializing || state.offlineDemo || state.isLocked) return
        val activeNote = state.notes.firstOrNull { it.id == activeId || it.path == activeId } ?: return
        val latest = activeNote.versions.lastOrNull()
        if (!activeNote.pendingSync && latest != null && !latest.loaded) {
            onActiveNoteInvalidated(activeNote.id)
        }
    }

    fun applyCachedSnapshot() {
        val snap = syncEngine.snapshot.value
        host.state.update { cur ->
            val cachedChats = syncEngine.visibleChats()
            cur.copy(
                todos = syncEngine.visibleTodos(),
                notes = syncEngine.visibleNotes(),
                documents = syncEngine.visibleDocuments(),
                pendingUploads = snap.pendingUploads,
                chats = cachedChats.ifEmpty { cur.chats },
                activeChatId = cur.activeChatId ?: cachedChats.firstOrNull()?.id,
            )
        }
    }

    fun setOfflineOverride(offline: Boolean?) {
        syncEngine.setOfflineOverride(offline)
        if (offline != true && syncEngine.isOnline()) syncNow()
    }

    fun flushPendingWrites() {
        host.scope.launch { syncEngine.flushPendingWrites() }
    }

    fun syncNow() {
        syncJob = host.launchSession {
            if (host.state.value.offlineDemo) syncEngine.flushDemoOutbox() else syncEngine.syncNow()
        }
    }

    fun refreshFromServer() {
        val activeClient = host.client ?: return
        if (!syncEngine.isOnline()) return
        val gen = host.sessionGeneration
        refreshJob?.cancel()
        refreshJob = host.launchSession {
            TonaRemoteActions.fetchRemoteSnapshot(
                activeClient = activeClient,
                syncEngine = syncEngine,
                state = host.state,
                isSessionCurrent = { host.isCurrentSession(gen, activeClient) },
            )
        }
    }

    fun dismissConflictNotice() {
        syncEngine.dismissConflictNotices()
        host.scope.launch { syncEngine.clearConflictNotices() }
    }

    fun dismissRejectedNotices() = syncEngine.dismissRejectedNotices()
}
