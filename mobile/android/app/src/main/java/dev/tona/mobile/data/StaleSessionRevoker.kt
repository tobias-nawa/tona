// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

/**
 * Revokes the device token of a stored session that is about to be overwritten or cleared without a
 * sign-out (re-pairing, switching servers, entering demo mode). Without it the old token stays valid
 * on the server and counts against its paired-device limit.
 *
 * Every code path that replaces or clears the stored session must call [revoke] with the session it
 * loaded first; `StoredSessionRevokeCoverageTest` scans the sources for paths that skip it.
 */
internal object StaleSessionRevoker {
    /** Replaces the network call in tests. */
    @Volatile internal var revokeOverrideForTest: (suspend (StoredSession) -> Unit)? = null

    /** True when [previous] holds a credential the server could still honor and [next] does not reuse it. */
    fun needsRevoke(previous: StoredSession?, next: StoredSession?): Boolean {
        if (previous == null || previous.baseUrl.isBlank()) return false
        if (previous.deviceToken.isNullOrBlank() && previous.cookieHeader.isBlank()) return false
        if (next == null) return true
        return !previous.matchesIdentity(next.baseUrl, next.deviceId) || previous.deviceId == null
    }

    /** Best effort and bounded by `SIGN_OUT_TIMEOUT_MS`; failures never block the transition. */
    suspend fun revoke(previous: StoredSession?, next: StoredSession? = null) {
        if (!needsRevoke(previous, next)) return
        val stale = previous ?: return
        revokeOverrideForTest?.let { it(stale); return }
        val client = runCatching {
            TonaClient(stale.baseUrl, stale.cookieHeader, stale.deviceToken, stale.deviceId)
        }.getOrNull() ?: return
        try {
            TonaRemoteActions.revokeRemoteBestEffort(client, revokeAll = false)
        } finally {
            client.detach()
        }
    }
}
