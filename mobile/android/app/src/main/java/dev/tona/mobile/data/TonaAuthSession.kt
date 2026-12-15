// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.sync.Mutex
import okhttp3.Request
import okhttp3.Response

/**
 * Coordinates credentials and process-wide silent re-authentication locking for a [TonaClient]
 * instance so concurrent activities (such as MainActivity and ShareReceiverActivity) share
 * rotated device tokens and cookies through [SessionStore].
 */
internal class TonaAuthSession(
    private val cleanBase: String,
    @Volatile var cookieHeader: String,
    @Volatile var deviceToken: String?,
    @Volatile var deviceId: String?,
    @Volatile var tokenlessLan: Boolean = false,
) {
    private val localReauthMutex = Mutex()

    @Volatile private var lastKnownDeviceToken: String? = deviceToken
    @Volatile private var lastKnownDeviceId: String? = deviceId
    @Volatile var sessionStore: SessionStore? = null

    fun lastKnownDeviceToken(): String? = deviceToken ?: lastKnownDeviceToken
    fun lastKnownDeviceId(): String? = deviceId ?: lastKnownDeviceId

    fun reauthLock(): Mutex = sessionStore?.reauthMutexFor(cleanBase, lastKnownDeviceId()) ?: localReauthMutex

    fun clear() {
        cookieHeader = ""
        deviceToken = null
        deviceId = null
        tokenlessLan = false
    }

    fun attachAuthHeaders(builder: Request.Builder) {
        if (cookieHeader.isNotBlank()) builder.header("Cookie", cookieHeader)
        val bearer = deviceToken
        if (!bearer.isNullOrBlank()) builder.header("Authorization", "Bearer $bearer")
    }

    fun syncFromStore(storeOverride: SessionStore? = null) {
        val stored = (storeOverride ?: sessionStore)?.loadSession() ?: return
        if (!stored.matchesIdentity(cleanBase, lastKnownDeviceId())) return
        if (stored.cookieHeader != cookieHeader) cookieHeader = stored.cookieHeader
        if (stored.deviceToken != deviceToken) {
            deviceToken = stored.deviceToken
            if (stored.deviceToken != null) lastKnownDeviceToken = stored.deviceToken
        }
        if (stored.deviceId != null && stored.deviceId != deviceId) {
            deviceId = stored.deviceId
            lastKnownDeviceId = stored.deviceId
        }
        if (stored.tokenlessLan != tokenlessLan) {
            tokenlessLan = stored.tokenlessLan
        }
    }

    fun applyExchange(resp: Response, stringProvider: (Int) -> String): PairingAuthResult {
        val (cookiePair, devToken, devId) = parseValidatedAuthPayload(resp, stringProvider)
        applyCredentials(cookiePair, devToken, devId)
        return PairingAuthResult(cookieHeader = cookieHeader, deviceToken = deviceToken, deviceId = deviceId)
    }

    fun applyRefreshed(
        resp: Response,
        stringProvider: (Int) -> String,
        isDetached: () -> Boolean,
        onRefreshed: ((PairingAuthResult) -> Unit)?,
    ): ReauthOutcome {
        val parsed = runCatching { parseValidatedAuthPayload(resp, stringProvider) }.getOrNull()
            ?: return ReauthOutcome.TransientFailure(
                resp.code,
                resolveRefreshFailureMessage(resp.code, "", stringProvider),
            )
        val (cookiePair, rotatedToken, returnedId) = parsed
        applyCredentials(cookiePair, rotatedToken, returnedId)
        if (!isDetached()) {
            onRefreshed?.invoke(PairingAuthResult(cookieHeader, deviceToken, deviceId))
        }
        return ReauthOutcome.Refreshed
    }

    fun captureSessionCookie(resp: Response) {
        val cookiePair = extractSessionCookieHeader(resp)
        if (cookiePair.isNotEmpty()) {
            cookieHeader = cookiePair
            tokenlessLan = false
        }
    }

    private fun applyCredentials(cookiePair: String, devToken: String?, devId: String?) {
        if (cookiePair.isNotEmpty()) {
            cookieHeader = cookiePair
            tokenlessLan = false
        }
        if (devToken != null) {
            deviceToken = devToken
            lastKnownDeviceToken = devToken
            tokenlessLan = false
        }
        if (devId != null) {
            deviceId = devId
            lastKnownDeviceId = devId
        }
    }
}
