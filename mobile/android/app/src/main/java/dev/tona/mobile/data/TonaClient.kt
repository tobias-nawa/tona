// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.os.Build
import dev.tona.mobile.R
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.UuidV7
import dev.tona.mobile.sync.SyncWireMappers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class TonaClient(
    private val baseUrl: String,
    cookieHeader: String = "",
    deviceToken: String? = null,
    deviceId: String? = null,
    private val onSessionRefreshed: ((PairingAuthResult) -> Unit)? = null,
    private val onAuthRevoked: (() -> Unit)? = null,
    uploadReadTimeoutMs: Long = UPLOAD_READ_TIMEOUT_MS,
) : SyncTransport {
    private val cleanBase = baseUrl.trimEnd('/')
    private val baseHttpUrl: HttpUrl = cleanBase.toHttpUrl()
    private val jsonMedia = "application/json; charset=utf-8".toMediaType()
    private val octetMedia = "application/octet-stream".toMediaType()
    private val lanGuard = PrivateLanCleartextInterceptor(baseHttpUrl)
    private val auth = TonaAuthSession(cleanBase, cookieHeader, deviceToken, deviceId)
    private val detached = AtomicBoolean(false)
    private val revokedFired = AtomicBoolean(false)
    @Volatile internal var stringProvider: (Int) -> String = { "" }

    internal var sessionStore: SessionStore?
        get() = auth.sessionStore
        set(value) { auth.sessionStore = value }

    internal var tokenlessLan: Boolean
        get() = auth.tokenlessLan
        set(value) { auth.tokenlessLan = value }

    internal fun syncCredentialsFromStore(storeOverride: SessionStore? = null) = auth.syncFromStore(storeOverride)

    // Refuse HTTP redirects and register the cleartext guard on both app and network layers (TONA-2026-12-A2-005).
    private val client = buildHardenedHttpClient(lanGuard)
    private val streamClient = client.newBuilder().readTimeout(0, TimeUnit.SECONDS).build()
    private val uploadClient = buildUploadHttpClient(client, uploadReadTimeoutMs) // shares client's dispatcher
    private val signOutClient = buildSignOutHttpClient(client, SIGN_OUT_TIMEOUT_MS)

    fun currentCookie(): String = auth.cookieHeader
    fun currentDeviceToken(): String? = auth.deviceToken
    fun currentDeviceId(): String? = auth.deviceId
    internal fun lastKnownDeviceToken(): String? = auth.lastKnownDeviceToken()
    internal fun lastKnownDeviceId(): String? = auth.lastKnownDeviceId()
    fun isDetached(): Boolean = detached.get()

    fun detach() {
        if (detached.compareAndSet(false, true)) {
            client.dispatcher.cancelAll()
            streamClient.dispatcher.cancelAll()
        }
    }

    suspend fun exchangePairingToken(
        token: String,
        deviceName: String = defaultDeviceName(),
    ): PairingAuthResult = withContext(Dispatchers.IO) {
        val modernPayload = encodeDeviceAuthPayload(token, deviceName)
        val modernReq = requestBuilder(apiUrl("api", "pair", "exchange"), mutating = true, includeAuth = false)
            .post(modernPayload.toRequestBody(jsonMedia))
            .build()
        executeCancellableCall(client, { modernReq }) { resp ->
            if (resp.code != 404 && resp.code != 405) parseAuthExchangeResponse(resp) else null
        }?.let { return@withContext it }
        val legacyPayload = buildJsonObject { put("token", token) }.toString()
        val legacyReq = requestBuilder(apiUrl("api", "session"), mutating = true, includeAuth = false)
            .post(legacyPayload.toRequestBody(jsonMedia))
            .build()
        executeCancellableCall(client, { legacyReq }) { resp -> parseAuthExchangeResponse(resp) }
    }

    suspend fun fetchServerInfo(): ServerInfo = withContext(Dispatchers.IO) {
        withAutoReauth(buildRequest = {
            requestBuilder(apiUrl("api", "devices", "info"), mutating = false).get().build()
        }) { resp ->
            if (resp.code == 404 || resp.code == 405) {
                ServerInfo()
            } else {
                ServerInfo.fromJson(parseStrictJsonResponse(resp))
            }
        }
    }

    suspend fun checkSession(): Boolean = withContext(Dispatchers.IO) {
        suspendRunCatching {
            withAutoReauth(buildRequest = {
                requestBuilder(apiUrl("api", "session"), mutating = false).get().build()
            }) { resp ->
                if (!resp.isSuccessful) return@withAutoReauth false
                val rawBody = resp.body?.string().orEmpty()
                if (!isValidSessionProbeResponse(resp, rawBody)) return@withAutoReauth false
                auth.captureSessionCookie(resp)
                true
            }
        }.getOrDefault(false)
    }

    suspend fun signOut() = withContext(Dispatchers.IO) {
        auth.syncFromStore()
        val currentId = auth.deviceId?.trim()?.takeIf { it.isNotEmpty() }
        var fallbackToSession = currentId == null
        val authUrl = apiUrl("api", "auth")
        if (currentId != null) {
            val code = executeSignOutDeleteRequest(
                signOutClient, apiUrl("api", "devices", currentId), authUrl, auth, cleanBase, stringProvider,
            )
            if (code == 404 || code == 405) fallbackToSession = true
        }
        if (fallbackToSession) {
            executeSignOutDeleteRequest(signOutClient, apiUrl("api", "session"), authUrl, auth, cleanBase, stringProvider)
        }
        auth.clear()
    }

    suspend fun revokeAllSessions(): Boolean = withContext(Dispatchers.IO) {
        val ok = suspendRunCatching {
            withAutoReauth(
                httpClient = signOutClient,
                buildRequest = {
                    requestBuilder(apiUrl("api", "sessions", "revoke-all"), mutating = true)
                        .post("{}".toRequestBody(jsonMedia))
                        .build()
                },
            ) { isValidRevokeAllResponse(it) }
        }.getOrDefault(false)
        if (ok) auth.clear()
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
        postJson(apiUrl("api", "models", "use"), buildJsonObject { put("id", modelId) }.toString(), allowEmptyBody = true)
    }

    suspend fun listChats(): List<ChatThread> = withContext(Dispatchers.IO) { TonaJsonMappers.parseChatList(getJson(apiUrl("api", "chats")), stringProvider) }

    suspend fun createChat(title: String): ChatThread = withContext(Dispatchers.IO) {
        val sanitizedTitle = LocalScopeFilters.cleanChatTitle(title) ?: LocalScopeFilters.titleFromMessage(title)
        val root = postJson(apiUrl("api", "chats"), buildJsonObject { put("title", sanitizedTitle) }.toString())
        if (isLocalScope(root) || isAllLocalChat(root)) throw LocalScopeExcludedException(sanitizedTitle)
        val chat = TonaJsonMappers.parseChatDetail(root, stringProvider)
        if (chat.id.isBlank()) throw TonaApiException(200, "Server returned a chat without an id.")
        chat
    }

    suspend fun getChat(chatId: String): ChatThread = withContext(Dispatchers.IO) {
        val root = getJson(apiUrl("api", "chats", chatId))
        if (isLocalScope(root) || isAllLocalChat(root)) throw LocalScopeExcludedException(chatId)
        val chat = TonaJsonMappers.parseChatDetail(root, stringProvider)
        val canvasResult = suspendRunCatching { getCanvas(chatId) }
        chat.copy(
            widgets = canvasResult.getOrDefault(emptyList()),
            widgetsLoadFailed = canvasResult.isFailure,
        )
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
        onLocalScopeDropped: () -> Unit = {},
        onDelta: (String) -> Unit,
    ): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("content", content) }.toString()
        val accumulator = SseDeltaAccumulator(onDelta = onDelta, onDropped = onLocalScopeDropped, stringProvider = stringProvider)
        withAutoReauth(
            httpClient = streamClient,
            buildRequest = {
                requestBuilder(apiUrl("api", "chats", chatId, "messages"), mutating = true)
                    .header("Accept", "text/event-stream")
                    .post(payload.toRequestBody(jsonMedia))
                    .build()
            },
        ) { resp ->
            ensureEventStreamResponse(resp)
            val reader = resp.body?.charStream() ?: return@withAutoReauth ""
            val callerContext = currentCoroutineContext()
            try {
                reader.use { SseParser.pump(it) { ev -> callerContext.ensureActive(); accumulator.accept(ev) } }
            } catch (_: SseOverflowException) {
                throw localizedApiError(500, R.string.error_stream_interrupted, stringProvider)
            }
            val text = accumulator.finish()
            if (accumulator.localScopeDropped) throw LocalScopeReplyExcludedException(chatId)
            text
        }
    }

    suspend fun listTodos(view: String = "all"): List<TodoItem> = withContext(Dispatchers.IO) { TonaJsonMappers.parseTodos(getJson(apiUrl("api", "todos", query = mapOf("view" to view)))) }

    suspend fun createTodo(rawTitle: String, bucket: String): TodoItem = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("raw", rawTitle); put("due_bucket", bucket) }.toString()
        val obj = postJson(apiUrl("api", "todos"), payload)
        if (isLocalScope(obj)) throw LocalScopeExcludedException(rawTitle)
        TonaJsonMappers.parseTodos(JsonObject(mapOf("todos" to JsonArray(listOf(obj))))).firstOrNull()
            ?: throw TonaApiException(200, "Server returned an invalid todo response.")
    }

    suspend fun toggleTodo(id: String) = withContext(Dispatchers.IO) {
        postJson(apiUrl("api", "todos", id, "toggle"), "{}", allowEmptyBody = true)
    }

    suspend fun listDocuments(): List<DocumentItem> = withContext(Dispatchers.IO) { TonaJsonMappers.parseDocuments(getJson(apiUrl("api", "documents"))) }

    suspend fun getDocument(id: String): DocumentItem? = withContext(Dispatchers.IO) {
        val root = getJson(apiUrl("api", "documents", id))
        val docObj = root["document"] as? JsonObject ?: root
        if (isLocalScope(docObj)) return@withContext null
        TonaJsonMappers.parseDocumentObject(docObj)
    }

    override suspend fun uploadDocument(filename: String, bytes: ByteArray) = uploadDocumentKeyed(filename, bytes, UuidV7.generate())
    override suspend fun uploadDocumentFile(filename: String, file: File) = uploadDocumentFileKeyed(filename, file, UuidV7.generate())
    override suspend fun uploadDocumentKeyed(filename: String, bytes: ByteArray, idempotencyKey: String) =
        uploadDocumentBody(filename, bytes.toRequestBody(octetMedia), idempotencyKey)
    override suspend fun uploadDocumentFileKeyed(filename: String, file: File, idempotencyKey: String) =
        uploadDocumentBody(filename, file.asRequestBody(octetMedia), idempotencyKey)

    private suspend fun uploadDocumentBody(filename: String, body: RequestBody, idempotencyKey: String): DocumentItem? =
        withContext(Dispatchers.IO) {
            withAutoReauth(httpClient = uploadClient, buildRequest = {
                requestBuilder(apiUrl("api", "documents", query = mapOf("name" to filename)), mutating = true)
                    .header(IDEMPOTENCY_KEY_HEADER, idempotencyKey)
                    .post(body)
                    .build()
            }) { resp ->
                val root = parseStrictJsonResponse(resp)
                val docObj = root["document"] as? JsonObject ?: root
                if (isLocalScope(root) || isLocalScope(docObj)) return@withAutoReauth null
                TonaJsonMappers.parseDocuments(JsonObject(mapOf("documents" to JsonArray(listOf(docObj)))))
                    .firstOrNull()
                    ?: throw TonaApiException(resp.code, "Server returned an invalid document upload response.")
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
        if (isLocalScope(page)) throw LocalScopeExcludedException(note.path)
        if (!page.containsKey("text")) throw TonaApiException(200, "Note payload is missing text.")
        val text = (page["text"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        if (LocalScopeFilters.hasLocalNoteFrontmatter(text)) throw LocalScopeExcludedException(note.path)
        val contentRev = (page["rev"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        val syncRev = (page["sync_rev"] as? JsonPrimitive)?.longOrNull ?: note.syncRev
        val versRes = suspendRunCatching { getJson(apiUrl("api", "notes", "versions", query = mapOf("path" to note.path))) }
        val versErr = versRes.exceptionOrNull()
        // 403 and 404 both mean the note left this device's scope; treat like the page request.
        if (versErr != null && isEntityEvictionError(versErr)) throw versErr
        note.copy(rev = contentRev, syncRev = syncRev, versions = buildNoteVersionList(versRes.getOrNull(), text))
    }

    suspend fun loadNoteVersion(path: String, versionId: String): String = withContext(Dispatchers.IO) {
        val vUrl = apiUrl("api", "notes", "version", query = mapOf("path" to path, "id" to versionId))
        val obj = getJson(vUrl)
        if (isLocalScope(obj)) throw LocalScopeExcludedException(path)
        if (!obj.containsKey("text")) throw TonaApiException(200, "Note version payload is missing text.")
        val text = (obj["text"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        if (LocalScopeFilters.hasLocalNoteFrontmatter(text)) throw LocalScopeExcludedException(path)
        text
    }

    suspend fun saveNote(path: String, text: String, rev: String): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("Path", path); put("Text", text); put("Rev", rev) }.toString()
        (putJson(apiUrl("api", "notes", "page"), payload)["rev"] as? JsonPrimitive)?.contentOrNull.orEmpty()
    }

    suspend fun search(query: String): List<SearchHitItem> = withContext(Dispatchers.IO) {
        val url = apiUrl("api", "search", query = mapOf("q" to query, "limit" to "20", "kinds" to "note,document,chat"))
        TonaJsonMappers.parseSearchHits(getJson(url))
    }

    suspend fun transcribeAudio(wavBytes: ByteArray, language: String): String = withContext(Dispatchers.IO) {
        val body = buildAudioMultipartBody(wavBytes, language)
        val endpoints = listOf(apiUrl("api", "audio", "transcriptions"), apiUrl("api", "audio", "transcribe"))
        var lastError: Exception? = null
        for (url in endpoints) {
            currentCoroutineContext().ensureActive()
            try {
                val text = withAutoReauth(httpClient = uploadClient, buildRequest = { requestBuilder(url, mutating = true).post(body).build() }) { resp ->
                    if (resp.code == 404) {
                        null
                    } else {
                        (parseStrictJsonResponse(resp)["text"] as? JsonPrimitive)?.contentOrNull.orEmpty()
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

    private fun parseAuthExchangeResponse(resp: Response): PairingAuthResult =
        auth.applyExchange(resp, stringProvider)

    private suspend fun revokeLegacyCookieSession(attemptedCookie: String) = auth.reauthLock().withLock {
        auth.syncFromStore()
        if (detached.get() || !auth.deviceToken.isNullOrBlank()) return@withLock
        val hadLegacyCookie = auth.cookieHeader.isNotBlank() || attemptedCookie.isNotBlank()
        if (!hadLegacyCookie && !auth.tokenlessLan) return@withLock
        if (attemptedCookie.isNotBlank() && auth.cookieHeader != attemptedCookie) return@withLock
        if (!revokedFired.compareAndSet(false, true)) return@withLock
        auth.clear()
        onAuthRevoked?.invoke()
    }

    private suspend fun <T> withAutoReauth(
        httpClient: OkHttpClient = client,
        buildRequest: () -> Request,
        useResponse: suspend (Response) -> T,
    ): T {
        if (detached.get()) throw CancellationException("Client detached")
        auth.syncFromStore()
        val attemptedCookie = auth.cookieHeader
        val attemptedToken = auth.deviceToken
        var retry = false
        val firstResult = executeCancellableDetached(httpClient, buildRequest) { resp ->
            val canSilentReauth = resp.code == 401 &&
                resp.header("WWW-Authenticate") == null &&
                (!attemptedToken.isNullOrBlank() || !auth.deviceToken.isNullOrBlank())
            if (canSilentReauth) {
                retry = true
                null
            } else {
                if (resp.code == 401 && peekTonaAuthRevocationResponse(resp)) {
                    revokeLegacyCookieSession(attemptedCookie)
                }
                useResponse(resp)
            }
        }
        if (!retry) {
            @Suppress("UNCHECKED_CAST")
            return firstResult as T
        }
        return when (val outcome = attemptSilentDeviceReauth(attemptedCookie, attemptedToken)) {
            ReauthOutcome.Refreshed -> executeCancellableDetached(httpClient, buildRequest, useResponse)
            ReauthOutcome.Revoked -> throw localizedApiError(401, R.string.error_api_device_revoked, stringProvider)
            is ReauthOutcome.TransientFailure -> throw TonaApiException(outcome.code, outcome.message, isAuthRevoked = false)
        }
    }

    private suspend fun <T> executeCancellableDetached(
        httpClient: OkHttpClient,
        buildRequest: () -> Request,
        useResponse: suspend (Response) -> T,
    ): T {
        if (detached.get()) throw CancellationException("Client detached")
        return try {
            executeCancellableCall(httpClient, buildRequest) { resp ->
                if (detached.get()) throw CancellationException("Client detached")
                useResponse(resp)
            }
        } catch (err: IOException) {
            if (detached.get()) throw CancellationException("Client detached", err)
            throw err
        }
    }

    private suspend fun attemptSilentDeviceReauth(
        attemptedCookie: String,
        attemptedToken: String?,
    ): ReauthOutcome = auth.reauthLock().withLock {
        if (detached.get()) throw CancellationException("Client detached")
        auth.syncFromStore()
        val tok = auth.deviceToken?.takeIf { it.isNotBlank() } ?: return@withLock ReauthOutcome.Revoked
        if (auth.cookieHeader != attemptedCookie || tok != attemptedToken) return@withLock ReauthOutcome.Refreshed
        val payload = encodeDeviceAuthPayload(tok, defaultDeviceName())
        val req = requestBuilder(apiUrl("api", "auth"), mutating = true, includeAuth = false)
            .post(payload.toRequestBody(jsonMedia))
            .build()
        executeCancellableDetached(client, { req }) { resp ->
            if (resp.isSuccessful) {
                return@executeCancellableDetached auth.applyRefreshed(resp, stringProvider, detached::get, onSessionRefreshed)
            }
            val rawBody = readBoundedErrorBody(resp)
            if (isTonaAuthRevocationResponse(resp, rawBody)) {
                auth.clear()
                if (!detached.get() && revokedFired.compareAndSet(false, true)) onAuthRevoked?.invoke()
                ReauthOutcome.Revoked
            } else {
                ReauthOutcome.TransientFailure(resp.code, resolveRefreshFailureMessage(resp.code, rawBody, stringProvider))
            }
        }
    }

    private suspend fun jsonRequest(
        url: HttpUrl, mutating: Boolean, allowEmptyBody: Boolean = false, configure: Request.Builder.() -> Unit,
    ): JsonObject = withAutoReauth(buildRequest = { requestBuilder(url, mutating = mutating).apply(configure).build() }) {
        parseStrictJsonResponse(it, allowEmptyBody = allowEmptyBody)
    }

    private suspend fun getJson(url: HttpUrl): JsonObject = jsonRequest(url, mutating = false) { get() }

    private suspend fun postJson(url: HttpUrl, payload: String, allowEmptyBody: Boolean = false): JsonObject =
        jsonRequest(url, mutating = true, allowEmptyBody = allowEmptyBody) { post(payload.toRequestBody(jsonMedia)) }

    private suspend fun putJson(url: HttpUrl, payload: String): JsonObject =
        jsonRequest(url, mutating = true) { put(payload.toRequestBody(jsonMedia)) }

    private suspend fun fetchBytes(url: HttpUrl): ByteArray? =
        withAutoReauth(buildRequest = { requestBuilder(url, mutating = false).get().build() }) { resp ->
            if (!resp.isSuccessful || resp.code == 204) null else resp.body?.bytes()
        }

    private fun requestBuilder(url: HttpUrl, mutating: Boolean, includeAuth: Boolean = true): Request.Builder {
        val builder = Request.Builder().url(url).header("X-Tona-App", "1")
        if (mutating) builder.header("Origin", cleanBase)
        if (includeAuth) auth.attachAuthHeaders(builder)
        return builder
    }

    companion object {
        internal const val SIGN_OUT_TIMEOUT_MS = 4_000L
        internal fun defaultDeviceName(): String = runCatching { Build.MODEL?.takeIf { it.isNotBlank() } }.getOrNull() ?: "Android"
    }
}
