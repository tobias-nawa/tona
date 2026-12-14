// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import dev.tona.mobile.sync.CachedNote
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean

internal class LocalScopeExcludedException(val entityId: String) : Exception("Excluded local-scope entity")

internal fun isEntityEvictionError(err: Throwable?): Boolean =
    err is LocalScopeExcludedException || (err is TonaApiException && (err.code == 403 || err.code == 404))

internal sealed interface ReauthOutcome {
    data object Refreshed : ReauthOutcome
    data object Revoked : ReauthOutcome
    data class TransientFailure(val code: Int, val message: String) : ReauthOutcome
}

internal fun isLocalScope(obj: JsonObject): Boolean =
    obj["scope"]?.jsonPrimitive?.contentOrNull.equals("local", ignoreCase = true)

internal fun encodeDeviceAuthPayload(token: String, deviceName: String): String = buildJsonObject {
    put("token", token)
    put("device_name", deviceName)
    put("platform", "android")
}.toString()

internal fun buildAudioMultipartBody(wavBytes: ByteArray, language: String): MultipartBody =
    MultipartBody.Builder()
        .setType(MultipartBody.FORM)
        .addFormDataPart("file", "dictation.wav", wavBytes.toRequestBody("audio/wav".toMediaType()))
        .addFormDataPart("language", language)
        .addFormDataPart("response_format", "verbose_json")
        .build()

internal fun buildNoteVersionList(versRoot: JsonObject?, currentBody: String): List<NoteVersion> {
    val versArr = versRoot?.get("versions") as? JsonArray
    // Go GET /api/notes/versions returns newest-first; reverse to oldest..newest before numbering v1..vN.
    val chronological = versArr?.mapNotNull { it as? JsonObject }?.asReversed().orEmpty()
    return buildList {
        chronological.forEachIndexed { idx, vObj ->
            val vId = vObj["id"]?.jsonPrimitive?.contentOrNull.orEmpty()
            val label = "v${idx + 1} · ${vObj["time"]?.jsonPrimitive?.contentOrNull.orEmpty().take(10)}"
            add(NoteVersion(id = vId.ifBlank { "v$idx" }, label = label, body = "", loaded = false))
        }
        add(NoteVersion(id = "current", label = CachedNote.LABEL_CURRENT, body = currentBody, loaded = true))
    }
}

internal fun resolveRefreshFailureMessage(resp: Response, stringProvider: (Int) -> String): String {
    val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
    return obj["message"]?.jsonPrimitive?.contentOrNull?.takeIf(String::isNotBlank)
        ?: formatLocalizedInt(
            R.string.error_api_session_refresh_http,
            resp.code,
            stringProvider,
            "Server returned HTTP ${resp.code} during session refresh.",
        )
}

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
