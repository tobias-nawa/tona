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
    internal data class HydrationContext(
        val syncEngine: SyncEngine,
        val state: MutableStateFlow<TonaUiState>,
        val transportGen: Long,
        val expectedSyncGeneration: Long = syncEngine.currentSyncMutationGeneration(),
        val isCurrent: () -> Boolean,
        val onEvicted: () -> Unit = {},
    )

    suspend fun loadVerifiedSharedChats(
        activeClient: TonaClient,
        fetchedChats: List<ChatThread>,
        ctx: HydrationContext,
    ): List<ChatThread>? {
        val verified = ArrayList<ChatThread>(fetchedChats.size)
        val evictedIds = ArrayList<String>()
        var hadTransientFailure = false
        for (meta in fetchedChats) {
            if (!ctx.isCurrent()) return null
            try {
                val hydrated = activeClient.getChat(meta.id)
                if (!ctx.isCurrent()) return null
                verified.add(hydrated)
            } catch (err: CancellationException) {
                throw err
            } catch (err: Exception) {
                if (!ctx.isCurrent()) return null
                if (isEntityEvictionError(err)) evictedIds.add(meta.id) else hadTransientFailure = true
            }
        }
        if (!ctx.isCurrent()) return null
        if (hadTransientFailure) upsertVerifiedChats(verified, ctx)
        if (!evictChats(evictedIds, ctx)) return null
        return if (!hadTransientFailure) verified else null
    }

    private suspend fun upsertVerifiedChats(verified: List<ChatThread>, ctx: HydrationContext) {
        for (chat in verified) {
            if (!ctx.isCurrent()) return
            val committed = ctx.syncEngine.upsertCachedChat(
                chat,
                expectedGeneration = ctx.transportGen,
                expectedSyncGeneration = ctx.expectedSyncGeneration,
            )
            if (committed) {
                ctx.state.update { cur ->
                    if (!ctx.isCurrent() || ctx.syncEngine.currentSyncMutationGeneration() != ctx.expectedSyncGeneration) {
                        cur
                    } else {
                        TonaRemoteDetailActions.applySyncedChat(cur, chat)
                    }
                }
            }
        }
    }

    private suspend fun evictChats(evictedIds: List<String>, ctx: HydrationContext): Boolean {
        for (evictedId in evictedIds) {
            if (!ctx.isCurrent()) return false
            if (ctx.syncEngine.evictCachedChat(evictedId, expectedGeneration = ctx.transportGen)) {
                ctx.onEvicted()
            }
            ctx.state.update { cur -> if (!ctx.isCurrent()) cur else TonaStateReducers.evictChat(cur, evictedId) }
        }
        return true
    }
}
