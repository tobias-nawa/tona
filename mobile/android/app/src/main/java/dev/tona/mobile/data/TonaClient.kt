// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.os.Build
import dev.tona.mobile.R
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.File
import java.util.concurrent.TimeUnit

class TonaClient(
    private val baseUrl: String,
    @Volatile private var cookieHeader: String = "",
    @Volatile private var deviceToken: String? = null,
    @Volatile private var deviceId: String? = null,
    private val onSessionRefreshed: ((PairingAuthResult) -> Unit)? = null,
    private val onAuthRevoked: (() -> Unit)? = null,
) : SyncTransport {
    private val cleanBase = baseUrl.trimEnd('/')
    private val baseHttpUrl: HttpUrl = cleanBase.toHttpUrl()
    private val jsonMedia = "application/json; charset=utf-8".toMediaType()
    private val octetMedia = "application/octet-stream".toMediaType()
    private val lanGuard = PrivateLanCleartextInterceptor(baseHttpUrl)
    private val reauthLock = Any()
    @Volatile internal var stringProvider: (Int) -> String = { "" }

    // Refuse HTTP redirects and register the cleartext guard on both app and network layers (TONA-2026-12-A2-005).
    private val client = buildHardenedHttpClient(lanGuard)
    private val streamClient = client.newBuilder().readTimeout(0, TimeUnit.SECONDS).build()
    private val signOutClient = buildSignOutHttpClient(client, SIGN_OUT_TIMEOUT_MS)

    fun currentCookie(): String = cookieHeader
    fun currentDeviceToken(): String? = deviceToken
    fun currentDeviceId(): String? = deviceId

    suspend fun exchangePairingToken(
        token: String,
        deviceName: String = defaultDeviceName(),
    ): PairingAuthResult = withContext(Dispatchers.IO) {
        val modernPayload = buildJsonObject {
            put("token", token)
            put("device_name", deviceName)
            put("platform", "android")
        }.toString()
        val modernReq = requestBuilder(apiUrl("api", "pair", "exchange"), mutating = true, includeAuth = false)
            .post(modernPayload.toRequestBody(jsonMedia))
            .build()
        client.newCall(modernReq).execute().use { resp ->
            if (resp.code != 404 && resp.code != 405) {
                return@withContext parseAuthExchangeResponse(resp)
            }
        }
        val legacyPayload = buildJsonObject { put("token", token) }.toString()
        val legacyReq = requestBuilder(apiUrl("api", "session"), mutating = true, includeAuth = false)
            .post(legacyPayload.toRequestBody(jsonMedia))
            .build()
        client.newCall(legacyReq).execute().use { resp -> parseAuthExchangeResponse(resp) }
    }

    suspend fun fetchServerInfo(): ServerInfo = withContext(Dispatchers.IO) {
        withAutoReauth(buildRequest = {
            requestBuilder(apiUrl("api", "devices", "info"), mutating = false).get().build()
        }) { resp ->
            if (resp.code == 404 || resp.code == 405) {
                ServerInfo()
            } else {
                ensureSuccess(resp)
                ServerInfo.fromJson(TonaJsonMappers.parseObject(resp.body?.string().orEmpty()))
            }
        }
    }

    suspend fun checkSession(): Boolean = withContext(Dispatchers.IO) {
        suspendRunCatching {
            withAutoReauth(buildRequest = {
                requestBuilder(apiUrl("api", "session"), mutating = false).get().build()
            }) { it.isSuccessful }
        }.getOrDefault(false)
    }

    suspend fun signOut() = withContext(Dispatchers.IO) {
        val currentId = deviceId?.trim()?.takeIf { it.isNotEmpty() }
        var fallbackToSession = currentId == null
        if (currentId != null) {
            val deviceReq = requestBuilder(apiUrl("api", "devices", currentId), mutating = true).delete().build()
            val code = suspendRunCatching { executeCancellableCall(signOutClient, { deviceReq }) { it.code } }.getOrNull()
            if (code == 404 || code == 405) fallbackToSession = true
        }
        if (fallbackToSession) {
            val req = requestBuilder(apiUrl("api", "session"), mutating = true).delete().build()
            suspendRunCatching { executeCancellableCall(signOutClient, { req }) { Unit } }
        }
        clearCredentials()
    }

    suspend fun revokeAllSessions(): Boolean = withContext(Dispatchers.IO) {
        val req = requestBuilder(apiUrl("api", "sessions", "revoke-all"), mutating = true)
            .post("{}".toRequestBody(jsonMedia))
            .build()
        val ok = suspendRunCatching { executeCancellableCall(signOutClient, { req }) { it.isSuccessful } }.getOrDefault(false)
        clearCredentials()
        ok
    }

    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
        withContext(Dispatchers.IO) {
            val payload = SyncWireMappers.encodePushBody(clientId, ops)
            SyncWireMappers.parsePushResponse(postJson(apiUrl("api", "sync", "push"), payload))
        }

    override suspend fun pullSync(since: Long, epoch: String): SyncDeltaResponse = withContext(Dispatchers.IO) {
        val query = buildMap {
            put("since", since.toString())
            if (epoch.isNotBlank()) put("epoch", epoch)
        }
        val url = apiUrl("api", "sync", query = query)
        SyncWireMappers.parseDeltaResponse(getJson(url))
    }

    suspend fun listModels(): List<ModelOption> = withContext(Dispatchers.IO) { TonaJsonMappers.parseModels(getJson(apiUrl("api", "models"))) }

    suspend fun selectModel(modelId: String) = withContext(Dispatchers.IO) {
        postJson(apiUrl("api", "models", "use"), buildJsonObject { put("id", modelId) }.toString())
    }

    suspend fun listChats(): List<ChatThread> = withContext(Dispatchers.IO) { TonaJsonMappers.parseChatList(getJson(apiUrl("api", "chats")), stringProvider) }

    suspend fun createChat(title: String): ChatThread = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseChatDetail(postJson(apiUrl("api", "chats"), buildJsonObject { put("title", title) }.toString()), stringProvider)
    }

    suspend fun getChat(chatId: String): ChatThread = withContext(Dispatchers.IO) {
        val chat = TonaJsonMappers.parseChatDetail(getJson(apiUrl("api", "chats", chatId)), stringProvider)
        chat.copy(widgets = suspendRunCatching { getCanvas(chatId) }.getOrDefault(emptyList()))
    }

    suspend fun getCanvas(chatId: String): List<CanvasWidget> = withContext(Dispatchers.IO) { TonaJsonMappers.parseCanvasWidgets(getJson(apiUrl("api", "chats", chatId, "canvas")), stringProvider) }

    suspend fun updateCalculatorWidget(request: CalculatorUpdateRequest): CanvasWidget.Calculator? = withContext(Dispatchers.IO) {
        val url = apiUrl("api", "chats", request.chatId, "canvas", request.widgetId)
        val obj = putJson(url, TonaJsonMappers.encodeCalculatorUpdateBody(request))
        TonaJsonMappers.parseWidget(obj, stringProvider) as? CanvasWidget.Calculator
    }

    suspend fun streamMessage(
        chatId: String,
        content: String,
        onDelta: (String) -> Unit,
    ): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("content", content) }.toString()
        val accumulator = SseDeltaAccumulator(onDelta = onDelta, stringProvider = stringProvider)
        withAutoReauth(
            httpClient = streamClient,
            buildRequest = {
                requestBuilder(apiUrl("api", "chats", chatId, "messages"), mutating = true)
                    .header("Accept", "text/event-stream")
                    .post(payload.toRequestBody(jsonMedia))
                    .build()
            },
        ) { resp ->
            ensureSuccess(resp)
            val reader = resp.body?.charStream()?.buffered() ?: return@withAutoReauth ""
            val parser = SseParser()
            reader.useLines { lines ->
                for (line in lines) {
                    currentCoroutineContext().ensureActive()
                    val ev = parser.feedLine(line) ?: continue
                    accumulator.accept(ev)
                }
            }
            parser.flush()?.let { accumulator.accept(it) }
            accumulator.finish()
        }
    }

    suspend fun listTodos(): List<TodoItem> = withContext(Dispatchers.IO) { TonaJsonMappers.parseTodos(getJson(apiUrl("api", "todos", query = mapOf("view" to "all")))) }

    suspend fun createTodo(rawTitle: String, bucket: String): TodoItem = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("raw", rawTitle); put("due_bucket", bucket) }.toString()
        val obj = postJson(apiUrl("api", "todos"), payload)
        TonaJsonMappers.parseTodos(JsonObject(mapOf("todos" to JsonArray(listOf(obj))))).first()
    }

    suspend fun toggleTodo(id: String) = withContext(Dispatchers.IO) { postJson(apiUrl("api", "todos", id, "toggle"), "{}") }

    suspend fun listDocuments(): List<DocumentItem> = withContext(Dispatchers.IO) { TonaJsonMappers.parseDocuments(getJson(apiUrl("api", "documents"))) }

    suspend fun getDocument(id: String): DocumentItem? = withContext(Dispatchers.IO) {
        val root = getJson(apiUrl("api", "documents", id))
        val docObj = root["document"] as? JsonObject ?: root
        TonaJsonMappers.parseDocumentObject(docObj)
    }

    override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
        uploadDocumentBody(filename, bytes.toRequestBody(octetMedia))

    suspend fun uploadDocumentFile(filename: String, file: File): DocumentItem =
        uploadDocumentBody(filename, file.asRequestBody(octetMedia))

    private suspend fun uploadDocumentBody(filename: String, body: RequestBody): DocumentItem =
        withContext(Dispatchers.IO) {
            withAutoReauth(buildRequest = {
                requestBuilder(apiUrl("api", "documents", query = mapOf("name" to filename)), mutating = true)
                    .post(body)
                    .build()
            }) { resp ->
                ensureSuccess(resp)
                val root = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
                val docObj = root["document"] as? JsonObject ?: root
                TonaJsonMappers.parseDocuments(JsonObject(mapOf("documents" to JsonArray(listOf(docObj))))).first()
            }
        }

    suspend fun fetchDocumentPreview(docId: String): ByteArray? = withContext(Dispatchers.IO) {
        fetchBytes(apiUrl("api", "documents", docId, "preview"))
    }

    suspend fun fetchDocumentPage(docId: String, page: Int): ByteArray? = withContext(Dispatchers.IO) {
        fetchBytes(apiUrl("api", "documents", docId, "page", page.toString()))
    }

    suspend fun listNotes(): List<NoteItem> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseNotesTree(getJson(apiUrl("api", "notes")))
    }

    suspend fun loadNoteDetail(note: NoteItem): NoteItem = withContext(Dispatchers.IO) {
        val page = getJson(apiUrl("api", "notes", "page", query = mapOf("path" to note.path)))
        val text = page["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val contentRev = page["rev"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val syncRev = page["sync_rev"]?.jsonPrimitive?.longOrNull ?: note.syncRev
        val versRoot = suspendRunCatching { getJson(apiUrl("api", "notes", "versions", query = mapOf("path" to note.path))) }.getOrNull()
        val versArr = versRoot?.get("versions") as? JsonArray
        // Go GET /api/notes/versions returns newest-first; reverse to oldest..newest before numbering v1..vN.
        val chronological = versArr?.mapNotNull { it as? JsonObject }?.asReversed().orEmpty()
        val versions = buildList {
            chronological.forEachIndexed { idx, vObj ->
                val vId = vObj["id"]?.jsonPrimitive?.contentOrNull.orEmpty()
                val label = "v${idx + 1} · ${vObj["time"]?.jsonPrimitive?.contentOrNull.orEmpty().take(10)}"
                add(NoteVersion(id = vId.ifBlank { "v$idx" }, label = label, body = "", loaded = false))
            }
            add(NoteVersion(id = "current", label = CachedNote.LABEL_CURRENT, body = text, loaded = true))
        }
        note.copy(rev = contentRev, syncRev = syncRev, versions = versions)
    }

    suspend fun loadNoteVersion(path: String, versionId: String): String = withContext(Dispatchers.IO) {
        val vUrl = apiUrl("api", "notes", "version", query = mapOf("path" to path, "id" to versionId))
        getJson(vUrl)["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
    }

    suspend fun saveNote(path: String, text: String, rev: String): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject {
            put("Path", path)
            put("Text", text)
            put("Rev", rev)
        }.toString()
        putJson(apiUrl("api", "notes", "page"), payload)["rev"]?.jsonPrimitive?.contentOrNull.orEmpty()
    }

    suspend fun search(query: String): List<SearchHitItem> = withContext(Dispatchers.IO) {
        val url = apiUrl(
            "api",
            "search",
            query = mapOf("q" to query, "limit" to "20", "kinds" to "note,document,chat"),
        )
        TonaJsonMappers.parseSearchHits(getJson(url))
    }

    suspend fun transcribeAudio(wavBytes: ByteArray, language: String): String = withContext(Dispatchers.IO) {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "dictation.wav", wavBytes.toRequestBody("audio/wav".toMediaType()))
            .addFormDataPart("language", language)
            .addFormDataPart("response_format", "verbose_json")
            .build()
        val endpoints = listOf(apiUrl("api", "audio", "transcriptions"), apiUrl("api", "audio", "transcribe"))
        var lastError: Exception? = null
        for (url in endpoints) {
            currentCoroutineContext().ensureActive()
            try {
                val text = withAutoReauth(buildRequest = { requestBuilder(url, mutating = true).post(body).build() }) { resp ->
                    if (resp.code == 404) {
                        null
                    } else {
                        ensureSuccess(resp)
                        val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
                        obj["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
                    }
                }
                if (text != null) return@withContext text
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                lastError = e
            }
        }
        throw lastError ?: localizedApiError(404, R.string.error_api_transcription_unavailable, stringProvider)
    }

    /**
     * Strictly encodes every path segment and query parameter using OkHttp [HttpUrl.Builder]
     * (TONA-2026-12-A2-009).
     */
    internal fun apiUrl(vararg segments: String, query: Map<String, String> = emptyMap()): HttpUrl {
        val builder = baseHttpUrl.newBuilder()
        for (segment in segments) builder.addPathSegment(segment)
        for ((k, v) in query) builder.addQueryParameter(k, v)
        return builder.build()
    }

    private fun parseAuthExchangeResponse(resp: Response): PairingAuthResult {
        ensureHttpSuccess(resp)
        val cookiePair = extractSessionCookieHeader(resp)
        val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        val devToken = obj["device_token"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        val devId = obj["device_id"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        if (cookiePair.isEmpty() && devToken == null) {
            throw localizedApiError(resp.code, R.string.error_api_missing_session_token, stringProvider)
        }
        if (cookiePair.isNotEmpty()) cookieHeader = cookiePair
        if (devToken != null) deviceToken = devToken
        if (devId != null) deviceId = devId
        return PairingAuthResult(cookieHeader = cookieHeader, deviceToken = deviceToken, deviceId = deviceId)
    }

    private sealed interface ReauthOutcome {
        data object Refreshed : ReauthOutcome
        data object Revoked : ReauthOutcome
        data class TransientFailure(val code: Int, val message: String) : ReauthOutcome
    }

    private fun clearCredentials() {
        cookieHeader = ""
        deviceToken = null
        deviceId = null
    }

    private fun revokeLegacyCookieSession(attemptedCookie: String) {
        synchronized(reauthLock) {
            if (!deviceToken.isNullOrBlank()) return
            if (cookieHeader.isBlank() && attemptedCookie.isBlank()) return
            if (attemptedCookie.isNotBlank() && cookieHeader != attemptedCookie) return
            clearCredentials()
            onAuthRevoked?.invoke()
        }
    }

    private suspend fun <T> withAutoReauth(
        httpClient: OkHttpClient = client,
        buildRequest: () -> Request,
        useResponse: suspend (Response) -> T,
    ): T {
        val attemptedCookie = cookieHeader
        val attemptedToken = deviceToken
        var retry = false
        val firstResult = executeCancellableCall(httpClient, buildRequest) { resp ->
            if (resp.code == 401 && (!attemptedToken.isNullOrBlank() || !deviceToken.isNullOrBlank())) {
                retry = true
                null
            } else {
                if (resp.code == 401) revokeLegacyCookieSession(attemptedCookie)
                useResponse(resp)
            }
        }
        if (!retry) {
            @Suppress("UNCHECKED_CAST")
            return firstResult as T
        }
        return when (val outcome = attemptSilentDeviceReauth(attemptedCookie, attemptedToken)) {
            ReauthOutcome.Refreshed -> executeCancellableCall(httpClient, buildRequest, useResponse)
            ReauthOutcome.Revoked -> throw localizedApiError(401, R.string.error_api_device_revoked, stringProvider)
            is ReauthOutcome.TransientFailure -> throw TonaApiException(outcome.code, outcome.message)
        }
    }

    private fun attemptSilentDeviceReauth(
        attemptedCookie: String,
        attemptedToken: String?,
    ): ReauthOutcome = synchronized(reauthLock) {
        val tok = deviceToken?.takeIf { it.isNotBlank() } ?: return ReauthOutcome.Revoked
        if (cookieHeader != attemptedCookie || tok != attemptedToken) {
            return ReauthOutcome.Refreshed
        }
        val payload = buildJsonObject {
            put("token", tok)
            put("device_name", defaultDeviceName())
            put("platform", "android")
        }.toString()
        val req = requestBuilder(apiUrl("api", "auth"), mutating = true, includeAuth = false)
            .post(payload.toRequestBody(jsonMedia))
            .build()
        return client.newCall(req).execute().use { resp ->
            if (resp.isSuccessful) {
                val cookiePair = extractSessionCookieHeader(resp)
                val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
                val rotatedToken = obj["device_token"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
                val returnedId = obj["device_id"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
                if (cookiePair.isNotEmpty()) cookieHeader = cookiePair
                if (rotatedToken != null) deviceToken = rotatedToken
                if (returnedId != null) deviceId = returnedId
                onSessionRefreshed?.invoke(PairingAuthResult(cookieHeader, deviceToken, deviceId))
                ReauthOutcome.Refreshed
            } else if (resp.code == 401 || resp.code == 403) {
                clearCredentials()
                onAuthRevoked?.invoke()
                ReauthOutcome.Revoked
            } else {
                val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
                val msg = obj["message"]?.jsonPrimitive?.contentOrNull?.takeIf(String::isNotBlank)
                    ?: formatLocalizedInt(
                        R.string.error_api_session_refresh_http,
                        resp.code,
                        stringProvider,
                        "Server returned HTTP ${resp.code} during session refresh.",
                    )
                ReauthOutcome.TransientFailure(resp.code, msg)
            }
        }
    }

    private suspend fun getJson(url: HttpUrl): JsonObject =
        withAutoReauth(buildRequest = { requestBuilder(url, mutating = false).get().build() }) { resp ->
            ensureSuccess(resp)
            TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }

    private suspend fun postJson(url: HttpUrl, payload: String): JsonObject =
        withAutoReauth(buildRequest = {
            requestBuilder(url, mutating = true).post(payload.toRequestBody(jsonMedia)).build()
        }) { resp ->
            ensureSuccess(resp)
            TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }

    private suspend fun putJson(url: HttpUrl, payload: String): JsonObject =
        withAutoReauth(buildRequest = {
            requestBuilder(url, mutating = true).put(payload.toRequestBody(jsonMedia)).build()
        }) { resp ->
            ensureSuccess(resp)
            TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }

    private suspend fun fetchBytes(url: HttpUrl): ByteArray? =
        withAutoReauth(buildRequest = { requestBuilder(url, mutating = false).get().build() }) { resp ->
            if (!resp.isSuccessful || resp.code == 204) null else resp.body?.bytes()
        }

    private fun requestBuilder(url: HttpUrl, mutating: Boolean, includeAuth: Boolean = true): Request.Builder {
        val builder = Request.Builder()
            .url(url)
            .header("X-Tona-App", "1")
        if (mutating) builder.header("Origin", cleanBase)
        if (includeAuth) {
            if (cookieHeader.isNotBlank()) builder.header("Cookie", cookieHeader)
            val bearer = deviceToken
            if (!bearer.isNullOrBlank()) builder.header("Authorization", "Bearer $bearer")
        }
        return builder
    }

    private fun ensureSuccess(resp: Response) = ensureHttpSuccess(resp)

    companion object {
        internal const val SIGN_OUT_TIMEOUT_MS = 4_000L
        internal fun defaultDeviceName(): String = runCatching { Build.MODEL?.takeIf { it.isNotBlank() } }.getOrNull() ?: "Android"
    }
}
