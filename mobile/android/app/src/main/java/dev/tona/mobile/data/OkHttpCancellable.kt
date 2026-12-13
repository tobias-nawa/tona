// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Executes an OkHttp call while binding coroutine cancellation to [okhttp3.Call.cancel],
 * aborting blocked socket reads and response streams immediately on cancellation.
 */
internal suspend fun <T> executeCancellableCall(
    httpClient: OkHttpClient,
    buildRequest: () -> Request,
    useResponse: suspend (Response) -> T,
): T = coroutineScope {
    val ctx = currentCoroutineContext()
    ctx.ensureActive()
    val call = httpClient.newCall(buildRequest())
    val finished = AtomicBoolean(false)
    val cancelWatcher = launch(Dispatchers.Unconfined, start = CoroutineStart.UNDISPATCHED) {
        try {
            awaitCancellation()
        } finally {
            if (!finished.get()) call.cancel()
        }
    }
    try {
        call.execute().use { resp -> useResponse(resp) }
    } catch (err: IOException) {
        ctx.ensureActive()
        throw err
    } finally {
        finished.set(true)
        cancelWatcher.cancel()
    }
}

internal fun extractSessionCookieHeader(resp: Response): String {
    val pairs = resp.headers("Set-Cookie")
        .map { it.substringBefore(';').trim() }
        .filter { it.isNotEmpty() }
    return pairs.firstOrNull { it.startsWith("tona_app_") } ?: pairs.firstOrNull().orEmpty()
}

internal fun ensureHttpSuccess(resp: Response) {
    if (resp.isRedirect) {
        throw TonaApiException(resp.code, "Blocked unexpected HTTP redirect (${resp.code}).")
    }
    if (!resp.isSuccessful) {
        val raw = resp.body?.string().orEmpty()
        val obj = TonaJsonMappers.parseObject(raw)
        val msg = obj["message"]?.jsonPrimitive?.contentOrNull ?: "Server returned HTTP ${resp.code}."
        throw TonaApiException(resp.code, msg)
    }
}
