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
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.put
import okhttp3.HttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

internal class LocalScopeExcludedException(val entityId: String) : Exception("Excluded local-scope entity")

internal class LocalScopeReplyExcludedException(val chatId: String) : Exception("Excluded local-scope reply")

internal fun isEntityEvictionError(err: Throwable?): Boolean =
    err is LocalScopeExcludedException || (err is TonaApiException && (err.code == 403 || err.code == 404))

internal sealed interface ReauthOutcome {
    data object Refreshed : ReauthOutcome
    data object Revoked : ReauthOutcome
    data class TransientFailure(val code: Int, val message: String) : ReauthOutcome
}

private const val MAX_AUTH_PEEK_BYTES = 4_096L
internal const val MAX_ERROR_BODY_BYTES = 65_536

internal fun readBoundedErrorBody(resp: Response, maxBytes: Int = MAX_ERROR_BODY_BYTES): String {
    val body = resp.body ?: return ""
    val stream = body.byteStream()
    val buf = ByteArray(minOf(maxBytes, 8_192))
    val out = ByteArrayOutputStream(minOf(maxBytes, 4_096))
    var remaining = maxBytes
    while (remaining > 0) {
        val n = stream.read(buf, 0, minOf(buf.size, remaining))
        if (n <= 0) break
        out.write(buf, 0, n)
        remaining -= n
    }
    return out.toString(Charsets.UTF_8.name())
}

internal fun isLocalScope(obj: JsonObject): Boolean =
    (obj["scope"] as? JsonPrimitive)?.contentOrNull.equals("local", ignoreCase = true)

internal fun isAllLocalChat(root: JsonObject): Boolean {
    val messages = root["messages"] as? JsonArray ?: return false
    var hasMessageObject = false
    for (el in messages) {
        val msg = el as? JsonObject ?: continue
        hasMessageObject = true
        val role = (msg["role"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
        if (!isLocalScope(msg) && !role.equals("compact", ignoreCase = true)) {
            return false
        }
    }
    return hasMessageObject
}

internal fun isTonaAuthRevocationResponse(resp: Response, rawBody: String): Boolean {
    if (resp.code != 401 || resp.header("WWW-Authenticate") != null) return false
    val obj = TonaJsonMappers.parseObject(rawBody)
    val errorCode = (obj["error"] as? JsonPrimitive)?.contentOrNull
    return isTonaAuthErrorCode(errorCode)
}

internal fun peekTonaAuthRevocationResponse(resp: Response): Boolean {
    if (resp.code != 401 || resp.header("WWW-Authenticate") != null) return false
    val preview = runCatching { resp.peekBody(MAX_AUTH_PEEK_BYTES).string() }.getOrDefault("")
    return isTonaAuthRevocationResponse(resp, preview)
}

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
            val vId = (vObj["id"] as? JsonPrimitive)?.contentOrNull.orEmpty()
            val label = "v${idx + 1} · ${(vObj["time"] as? JsonPrimitive)?.contentOrNull.orEmpty().take(10)}"
            add(NoteVersion(id = vId.ifBlank { "v$idx" }, label = label, body = "", loaded = false))
        }
        add(NoteVersion(id = "current", label = CachedNote.LABEL_CURRENT, body = currentBody, loaded = true))
    }
}

internal fun resolveRefreshFailureMessage(code: Int, rawBody: String, stringProvider: (Int) -> String): String {
    val obj = TonaJsonMappers.parseObject(rawBody)
    val nestedMsg = ((obj["error"] as? JsonObject)?.get("message") as? JsonPrimitive)?.contentOrNull?.takeIf(String::isNotBlank)
    return (obj["message"] as? JsonPrimitive)?.contentOrNull?.takeIf(String::isNotBlank)
        ?: nestedMsg
        ?: formatLocalizedInt(
            R.string.error_api_session_refresh_http,
            code,
            stringProvider,
            "Server returned HTTP $code during session refresh.",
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
    return pairs.firstOrNull { it.startsWith("tona_app_") }
        ?: pairs.firstOrNull { it.startsWith("tona_session") }
        ?: ""
}

internal fun isJsonContentType(contentType: String?): Boolean {
    val mediaType = contentType?.substringBefore(';')?.trim()?.lowercase(Locale.US).orEmpty()
    return mediaType == "application/json" || mediaType.endsWith("+json")
}

internal fun isEventStreamContentType(contentType: String?): Boolean {
    val mediaType = contentType?.substringBefore(';')?.trim()?.lowercase(Locale.US).orEmpty()
    return mediaType == "text/event-stream"
}

internal fun ensureEventStreamResponse(resp: Response) {
    ensureHttpSuccess(resp)
    val contentType = resp.header("Content-Type")
    if (!isEventStreamContentType(contentType)) {
        val label = contentType?.substringBefore(';')?.trim()?.ifEmpty { "missing" } ?: "missing"
        throw TonaApiException(resp.code, "Unexpected non-event-stream response ($label).")
    }
}

internal fun isValidRevokeAllResponse(resp: Response): Boolean {
    ensureHttpSuccess(resp)
    if (!isJsonContentType(resp.header("Content-Type"))) return false
    val obj = parseStrictJsonResponse(resp)
    val revoked = obj["revoked"] as? JsonPrimitive ?: return false
    return !revoked.isString && (revoked.intOrNull ?: -1) >= 0
}

private val strictJson = Json { ignoreUnknownKeys = true }
private val signOutJsonMedia = "application/json; charset=utf-8".toMediaType()

internal fun parseStrictJsonObject(raw: String): JsonObject? {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) return null
    return runCatching { strictJson.parseToJsonElement(trimmed) as? JsonObject }.getOrNull()
}

internal fun parseStrictJsonResponse(
    resp: Response,
    allowEmptyBody: Boolean = false,
): JsonObject {
    ensureHttpSuccess(resp)
    val contentType = resp.header("Content-Type")
    if (!contentType.isNullOrBlank() && !isJsonContentType(contentType)) {
        val label = contentType.substringBefore(';').trim()
        throw TonaApiException(resp.code, "Unexpected non-JSON response ($label).")
    }
    val raw = resp.body?.string().orEmpty()
    if (raw.isBlank()) {
        if (resp.code == 204 || allowEmptyBody) return JsonObject(emptyMap())
        throw TonaApiException(resp.code, "Empty JSON response from server.")
    }
    return parseStrictJsonObject(raw)
        ?: throw TonaApiException(resp.code, "Invalid JSON response from server.")
}

internal suspend fun executeSignOutDeleteRequest(
    signOutClient: OkHttpClient,
    url: HttpUrl,
    authUrl: HttpUrl,
    auth: TonaAuthSession,
    cleanBase: String,
    stringProvider: (Int) -> String,
): Int? {
    fun buildDelete(): Request {
        val b = Request.Builder().url(url).header("X-Tona-App", "1").header("Origin", cleanBase)
        auth.attachAuthHeaders(b)
        return b.delete().build()
    }
    var shouldRefresh = false
    val firstCode = suspendRunCatching {
        executeCancellableCall(signOutClient, ::buildDelete) { resp ->
            shouldRefresh = resp.code == 401 && resp.header("WWW-Authenticate") == null
            resp.code
        }
    }.getOrNull()
    if (!shouldRefresh || !refreshCredentialsForSignOut(signOutClient, authUrl, auth, cleanBase, stringProvider)) {
        return firstCode
    }
    return suspendRunCatching {
        executeCancellableCall(signOutClient, ::buildDelete) { it.code }
    }.getOrNull()
}

internal suspend fun refreshCredentialsForSignOut(
    signOutClient: OkHttpClient,
    authUrl: HttpUrl,
    auth: TonaAuthSession,
    cleanBase: String,
    stringProvider: (Int) -> String,
): Boolean {
    val tok = auth.deviceToken?.takeIf { it.isNotBlank() } ?: return false
    val payload = encodeDeviceAuthPayload(tok, TonaClient.defaultDeviceName())
    val req = Request.Builder()
        .url(authUrl)
        .header("X-Tona-App", "1")
        .header("Origin", cleanBase)
        .post(payload.toRequestBody(signOutJsonMedia))
        .build()
    return suspendRunCatching {
        executeCancellableCall(signOutClient, { req }) { resp ->
            if (!resp.isSuccessful) return@executeCancellableCall false
            // Refresh credentials in memory only; never re-persist to SessionStore during sign-out.
            auth.applyRefreshed(resp, stringProvider, isDetached = { true }, onRefreshed = null) ==
                ReauthOutcome.Refreshed
        }
    }.getOrDefault(false)
}

internal fun isValidSessionProbeResponse(resp: Response, rawBody: String): Boolean {
    if (!resp.isSuccessful) return false
    val contentType = resp.header("Content-Type")
    if (!contentType.isNullOrBlank() && !isJsonContentType(contentType)) return false
    if (resp.code == 204) return rawBody.isBlank()
    return parseStrictJsonObject(rawBody) != null
}

internal fun parseValidatedAuthPayload(
    resp: Response,
    stringProvider: (Int) -> String,
): Triple<String, String?, String?> {
    ensureHttpSuccess(resp)
    val contentType = resp.header("Content-Type")
    if (!contentType.isNullOrBlank() && !isJsonContentType(contentType)) {
        throw localizedApiError(resp.code, R.string.error_api_missing_session_token, stringProvider)
    }
    val rawBody = resp.body?.string().orEmpty()
    val obj = if (rawBody.isBlank()) {
        JsonObject(emptyMap())
    } else {
        parseStrictJsonObject(rawBody)
            ?: throw localizedApiError(resp.code, R.string.error_api_missing_session_token, stringProvider)
    }
    val cookiePair = extractSessionCookieHeader(resp)
    val devToken = (obj["device_token"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
    val devId = (obj["device_id"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
    if (cookiePair.isEmpty() && devToken == null) {
        throw localizedApiError(resp.code, R.string.error_api_missing_session_token, stringProvider)
    }
    return Triple(cookiePair, devToken, devId)
}

internal fun ensureHttpSuccess(resp: Response) {
    if (resp.isRedirect) {
        throw TonaApiException(resp.code, "Blocked unexpected HTTP redirect (${resp.code}).")
    }
    if (!resp.isSuccessful) {
        val raw = readBoundedErrorBody(resp)
        val obj = TonaJsonMappers.parseObject(raw)
        val errorCode = (obj["error"] as? JsonPrimitive)?.contentOrNull?.takeIf(String::isNotBlank)
        val nestedMsg = ((obj["error"] as? JsonObject)?.get("message") as? JsonPrimitive)?.contentOrNull?.takeIf(String::isNotBlank)
        val msg = (obj["message"] as? JsonPrimitive)?.contentOrNull?.takeIf(String::isNotBlank)
            ?: nestedMsg
            ?: "Server returned HTTP ${resp.code}."
        throw TonaApiException(
            code = resp.code,
            message = msg,
            errorCode = errorCode,
            isAuthRevoked = isTonaAuthRevocationResponse(resp, raw),
        )
    }
}
