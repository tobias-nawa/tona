// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.os.Build
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.TimeUnit

class TonaApiException(val code: Int, message: String) : IOException(message)

data class PairingAuthResult(
    val cookieHeader: String,
    val deviceToken: String? = null,
    val deviceId: String? = null,
)

class PrivateLanCleartextInterceptor(
    private val expectedOrigin: HttpUrl? = null,
) : Interceptor {
    override fun intercept(chain: Interceptor.Chain): Response {
        val req = chain.request()
        if (!req.url.isHttps && !PairingUrl.isPrivateLanHost(req.url.host)) {
            throw IOException("Blocked cleartext HTTP request to non-private host: ${req.url.host}")
        }
        val carriesAuth = req.header("Cookie") != null || req.header("Authorization") != null
        if (expectedOrigin != null && carriesAuth && !sameOrigin(req.url, expectedOrigin)) {
            throw IOException("Blocked cross-origin auth forwarding to ${req.url.host}")
        }
        return chain.proceed(req)
    }

    private fun sameOrigin(a: HttpUrl, b: HttpUrl): Boolean =
        a.scheme == b.scheme && a.host.equals(b.host, ignoreCase = true) && a.port == b.port
}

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

    // Refuse HTTP redirects and register the cleartext guard on both app and network layers (TONA-2026-12-A2-005).
    private val client = OkHttpClient.Builder()
        .followRedirects(false)
        .followSslRedirects(false)
        .addInterceptor(lanGuard)
        .addNetworkInterceptor(lanGuard)
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    private val streamClient = client.newBuilder()
        .readTimeout(0, TimeUnit.SECONDS)
        .build()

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
        executeWithAutoReauth {
            requestBuilder(apiUrl("api", "devices", "info"), mutating = false).get().build()
        }.use { resp ->
            if (resp.code == 404 || resp.code == 405) {
                return@withContext ServerInfo()
            }
            ensureSuccess(resp)
            ServerInfo.fromJson(TonaJsonMappers.parseObject(resp.body?.string().orEmpty()))
        }
    }

    suspend fun checkSession(): Boolean = withContext(Dispatchers.IO) {
        runCatching {
            executeWithAutoReauth {
                requestBuilder(apiUrl("api", "session"), mutating = false).get().build()
            }.use { it.isSuccessful }
        }.getOrDefault(false)
    }

    suspend fun signOut() = withContext(Dispatchers.IO) {
        val req = requestBuilder(apiUrl("api", "session"), mutating = true).delete().build()
        runCatching { client.newCall(req).execute().close() }
        cookieHeader = ""
        deviceToken = null
        deviceId = null
    }

    suspend fun revokeAllSessions(): Boolean = withContext(Dispatchers.IO) {
        val req = requestBuilder(apiUrl("api", "sessions", "revoke-all"), mutating = true)
            .post("{}".toRequestBody(jsonMedia))
            .build()
        val ok = runCatching { client.newCall(req).execute().use { it.isSuccessful } }.getOrDefault(false)
        cookieHeader = ""
        deviceToken = null
        deviceId = null
        ok
    }

    override suspend fun pushSync(clientId: String, ops: List<SyncOperation>): SyncPushResponse =
        withContext(Dispatchers.IO) {
            val payload = SyncWireMappers.encodePushBody(clientId, ops)
            SyncWireMappers.parsePushResponse(postJson(apiUrl("api", "sync", "push"), payload))
        }

    override suspend fun pullSync(since: Long): SyncDeltaResponse = withContext(Dispatchers.IO) {
        val url = apiUrl("api", "sync", query = mapOf("since" to since.toString()))
        SyncWireMappers.parseDeltaResponse(getJson(url))
    }

    suspend fun listModels(): List<ModelOption> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseModels(getJson(apiUrl("api", "models")))
    }

    suspend fun selectModel(modelId: String) = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("id", modelId) }.toString()
        postJson(apiUrl("api", "models", "use"), payload)
    }

    suspend fun listChats(): List<ChatThread> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseChatList(getJson(apiUrl("api", "chats")))
    }

    suspend fun createChat(title: String): ChatThread = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("title", title) }.toString()
        TonaJsonMappers.parseChatDetail(postJson(apiUrl("api", "chats"), payload))
    }

    suspend fun getChat(chatId: String): ChatThread = withContext(Dispatchers.IO) {
        val chat = TonaJsonMappers.parseChatDetail(getJson(apiUrl("api", "chats", chatId)))
        val widgets = runCatching { getCanvas(chatId) }.getOrDefault(emptyList())
        chat.copy(widgets = widgets)
    }

    suspend fun getCanvas(chatId: String): List<CanvasWidget> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseCanvasWidgets(getJson(apiUrl("api", "chats", chatId, "canvas")))
    }

    suspend fun streamMessage(
        chatId: String,
        content: String,
        onDelta: (String) -> Unit,
    ): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("content", content) }.toString()
        val fullText = StringBuilder()
        executeWithAutoReauth(streamClient) {
            requestBuilder(apiUrl("api", "chats", chatId, "messages"), mutating = true)
                .header("Accept", "text/event-stream")
                .post(payload.toRequestBody(jsonMedia))
                .build()
        }.use { resp ->
            ensureSuccess(resp)
            val reader = resp.body?.charStream()?.buffered() ?: return@withContext ""
            val parser = SseParser()
            reader.useLines { lines ->
                for (line in lines) {
                    val ev = parser.feedLine(line) ?: continue
                    handleSseEvent(ev, fullText, onDelta)
                }
            }
            parser.flush()?.let { handleSseEvent(it, fullText, onDelta) }
        }
        fullText.toString()
    }

    private fun handleSseEvent(ev: SseEvent, fullText: StringBuilder, onDelta: (String) -> Unit) {
        val obj = TonaJsonMappers.parseObject(ev.data)
        when (ev.event) {
            "delta" -> {
                val chunk = obj["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
                if (chunk.isNotEmpty()) {
                    fullText.append(chunk)
                    onDelta(fullText.toString())
                }
            }
            "done" -> {
                val finalContent = obj["content"]?.jsonPrimitive?.contentOrNull.orEmpty()
                if (finalContent.isNotEmpty()) {
                    fullText.clear()
                    fullText.append(finalContent)
                    onDelta(finalContent)
                }
            }
            "error", "context_too_long" -> {
                val msg = obj["message"]?.jsonPrimitive?.contentOrNull ?: "Stream interrupted."
                throw TonaApiException(500, msg)
            }
        }
    }

    suspend fun listTodos(): List<TodoItem> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseTodos(getJson(apiUrl("api", "todos")))
    }

    suspend fun createTodo(rawTitle: String, bucket: String): TodoItem = withContext(Dispatchers.IO) {
        val payload = buildJsonObject {
            put("raw", rawTitle)
            put("due_bucket", bucket)
        }.toString()
        val obj = postJson(apiUrl("api", "todos"), payload)
        TonaJsonMappers.parseTodos(JsonObject(mapOf("todos" to JsonArray(listOf(obj))))).first()
    }

    suspend fun toggleTodo(id: String) = withContext(Dispatchers.IO) {
        postJson(apiUrl("api", "todos", id, "toggle"), "{}")
    }

    suspend fun listDocuments(): List<DocumentItem> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseDocuments(getJson(apiUrl("api", "documents")))
    }

    override suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem =
        withContext(Dispatchers.IO) {
            executeWithAutoReauth {
                requestBuilder(apiUrl("api", "documents", query = mapOf("name" to filename)), mutating = true)
                    .post(bytes.toRequestBody(octetMedia))
                    .build()
            }.use { resp ->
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
        val rev = page["rev"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val versRoot = runCatching { getJson(apiUrl("api", "notes", "versions", query = mapOf("path" to note.path))) }.getOrNull()
        val versArr = versRoot?.get("versions") as? JsonArray
        val versions = buildList {
            versArr?.forEachIndexed { idx, el ->
                val vObj = el as? JsonObject ?: return@forEachIndexed
                val vId = vObj["id"]?.jsonPrimitive?.contentOrNull.orEmpty()
                val label = "v${idx + 1} · ${vObj["time"]?.jsonPrimitive?.contentOrNull.orEmpty().take(10)}"
                val vBody = if (vId.isNotBlank()) {
                    runCatching {
                        val vUrl = apiUrl("api", "notes", "version", query = mapOf("path" to note.path, "id" to vId))
                        getJson(vUrl)["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
                    }.getOrDefault(text)
                } else {
                    text
                }
                add(NoteVersion(id = vId.ifBlank { "v$idx" }, label = label, body = vBody))
            }
            add(NoteVersion(id = "current", label = "Current", body = text))
        }
        note.copy(rev = rev, versions = versions)
    }

    suspend fun saveNote(path: String, text: String, rev: String): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject {
            put("Path", path)
            put("Text", text)
            put("Rev", rev)
        }.toString()
        executeWithAutoReauth {
            requestBuilder(apiUrl("api", "notes", "page"), mutating = true)
                .put(payload.toRequestBody(jsonMedia))
                .build()
        }.use { resp ->
            ensureSuccess(resp)
            val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
            obj["rev"]?.jsonPrimitive?.contentOrNull.orEmpty()
        }
    }

    suspend fun search(query: String): List<SearchHitItem> = withContext(Dispatchers.IO) {
        val url = apiUrl("api", "search", query = mapOf("q" to query, "limit" to "20"))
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
            try {
                executeWithAutoReauth { requestBuilder(url, mutating = true).post(body).build() }.use { resp ->
                    if (resp.code == 404) return@use
                    ensureSuccess(resp)
                    val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
                    return@withContext obj["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
                }
            } catch (e: Exception) {
                lastError = e
            }
        }
        throw lastError ?: TonaApiException(404, "Transcription endpoint unavailable.")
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
        ensureSuccess(resp)
        val cookiePair = resp.headers("Set-Cookie").firstOrNull()?.substringBefore(';')?.trim().orEmpty()
        val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        val devToken = obj["device_token"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        val devId = obj["device_id"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        if (cookiePair.isEmpty() && devToken == null) {
            throw TonaApiException(resp.code, "Server did not return a session cookie or device token.")
        }
        if (cookiePair.isNotEmpty()) cookieHeader = cookiePair
        if (devToken != null) deviceToken = devToken
        if (devId != null) deviceId = devId
        return PairingAuthResult(cookieHeader = cookieHeader, deviceToken = deviceToken, deviceId = deviceId)
    }

    private fun executeWithAutoReauth(
        httpClient: OkHttpClient = client,
        buildRequest: () -> Request,
    ): Response {
        val first = httpClient.newCall(buildRequest()).execute()
        if (first.code != 401 || deviceToken.isNullOrBlank()) {
            return first
        }
        first.close()
        val refreshed = attemptSilentDeviceReauth()
        if (!refreshed) {
            throw TonaApiException(401, "Device access was revoked. Pair this device again.")
        }
        return httpClient.newCall(buildRequest()).execute()
    }

    private fun attemptSilentDeviceReauth(): Boolean = synchronized(reauthLock) {
        val tok = deviceToken?.takeIf { it.isNotBlank() } ?: return false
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
                val cookiePair = resp.headers("Set-Cookie").firstOrNull()?.substringBefore(';')?.trim().orEmpty()
                val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
                val rotatedToken = obj["device_token"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
                val returnedId = obj["device_id"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
                if (cookiePair.isNotEmpty()) cookieHeader = cookiePair
                if (rotatedToken != null) deviceToken = rotatedToken
                if (returnedId != null) deviceId = returnedId
                onSessionRefreshed?.invoke(PairingAuthResult(cookieHeader, deviceToken, deviceId))
                true
            } else {
                if (resp.code == 401 || resp.code == 403) {
                    cookieHeader = ""
                    deviceToken = null
                    deviceId = null
                    onAuthRevoked?.invoke()
                }
                false
            }
        }
    }

    private fun getJson(url: HttpUrl): JsonObject =
        executeWithAutoReauth { requestBuilder(url, mutating = false).get().build() }.use { resp ->
            ensureSuccess(resp)
            TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }

    private fun postJson(url: HttpUrl, payload: String): JsonObject =
        executeWithAutoReauth {
            requestBuilder(url, mutating = true).post(payload.toRequestBody(jsonMedia)).build()
        }.use { resp ->
            ensureSuccess(resp)
            TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }

    private fun fetchBytes(url: HttpUrl): ByteArray? =
        executeWithAutoReauth { requestBuilder(url, mutating = false).get().build() }.use { resp ->
            if (!resp.isSuccessful || resp.code == 204) return null
            resp.body?.bytes()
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

    private fun ensureSuccess(resp: Response) {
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

    companion object {
        internal fun defaultDeviceName(): String =
            runCatching { Build.MODEL?.takeIf { it.isNotBlank() } }.getOrNull() ?: "Android"
    }
}
