// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update

/**
 * Verifies per-chat scope via `GET /api/chats/{id}` before persisting or surfacing chats from
 * REST `GET /api/chats` fallback. Go `chats.Meta` omits scope, so unhydrated rows can represent
 * all-local chats or leak auto-derived local-scope titles.
 */
internal object ChatFallbackHydrator {
    suspend fun loadVerifiedSharedChats(
        activeClient: TonaClient,
        fetchedChats: List<ChatThread>,
        syncEngine: SyncEngine,
        state: MutableStateFlow<TonaUiState>,
        syncGen: Long,
        isCurrent: () -> Boolean,
    ): List<ChatThread>? {
        val verified = ArrayList<ChatThread>(fetchedChats.size)
        val evictedIds = ArrayList<String>()
        var hadTransientFailure = false
        for (meta in fetchedChats) {
            if (!isCurrent()) return null
            try {
                val hydrated = activeClient.getChat(meta.id)
                if (!isCurrent()) return null
                verified.add(hydrated)
            } catch (err: CancellationException) {
                throw err
            } catch (err: Exception) {
                if (!isCurrent()) return null
                if (isEntityEvictionError(err)) {
                    evictedIds.add(meta.id)
                } else {
                    // Fail closed: never persist unhydrated chats whose scope could not be verified.
                    hadTransientFailure = true
                }
            }
        }
        if (!isCurrent()) return null
        for (evictedId in evictedIds) {
            syncEngine.evictCachedChat(evictedId, expectedGeneration = syncGen)
            state.update { cur -> if (!isCurrent()) cur else TonaStateReducers.evictChat(cur, evictedId) }
        }
        return if (fetchedChats.isEmpty() || !hadTransientFailure || verified.isNotEmpty()) verified else null
    }
}
