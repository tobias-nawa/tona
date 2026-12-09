// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

class TonaApiException(val code: Int, message: String) : IOException(message)

class PrivateLanCleartextInterceptor : Interceptor {
    override fun intercept(chain: Interceptor.Chain): Response {
        val req = chain.request()
        if (!req.url.isHttps && !PairingUrl.isPrivateLanHost(req.url.host)) {
            throw IOException("Blocked cleartext HTTP request to non-private host: ${req.url.host}")
        }
        return chain.proceed(req)
    }
}

class TonaClient(
    private val baseUrl: String,
    @Volatile private var cookieHeader: String = "",
) {
    private val cleanBase = baseUrl.trimEnd('/')
    private val jsonMedia = "application/json; charset=utf-8".toMediaType()
    private val octetMedia = "application/octet-stream".toMediaType()

    private val client = OkHttpClient.Builder()
        .addInterceptor(PrivateLanCleartextInterceptor())
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    private val streamClient = client.newBuilder()
        .readTimeout(0, TimeUnit.SECONDS)
        .build()

    fun currentCookie(): String = cookieHeader

    suspend fun exchangePairingToken(token: String): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("token", token) }.toString()
        val req = requestBuilder("/api/session", mutating = true)
            .post(payload.toRequestBody(jsonMedia))
            .build()
        client.newCall(req).execute().use { resp ->
            ensureSuccess(resp)
            val setCookies = resp.headers("Set-Cookie")
            val cookiePair = setCookies.firstOrNull()?.substringBefore(';')?.trim().orEmpty()
            if (cookiePair.isEmpty()) {
                throw TonaApiException(resp.code, "Server did not return a session cookie.")
            }
            cookieHeader = cookiePair
            cookiePair
        }
    }

    suspend fun checkSession(): Boolean = withContext(Dispatchers.IO) {
        val req = requestBuilder("/api/session", mutating = false).get().build()
        runCatching { client.newCall(req).execute().use { it.isSuccessful } }.getOrDefault(false)
    }

    suspend fun signOut() = withContext(Dispatchers.IO) {
        val req = requestBuilder("/api/session", mutating = true).delete().build()
        runCatching { client.newCall(req).execute().close() }
        cookieHeader = ""
    }

    suspend fun revokeAllSessions(): Boolean = withContext(Dispatchers.IO) {
        val req = requestBuilder("/api/sessions/revoke-all", mutating = true)
            .post("{}".toRequestBody(jsonMedia))
            .build()
        val ok = runCatching { client.newCall(req).execute().use { it.isSuccessful } }.getOrDefault(false)
        cookieHeader = ""
        ok
    }

    suspend fun listModels(): List<ModelOption> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseModels(getJson("/api/models"))
    }

    suspend fun selectModel(modelId: String) = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("id", modelId) }.toString()
        postJson("/api/models/use", payload)
    }

    suspend fun listChats(): List<ChatThread> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseChatList(getJson("/api/chats"))
    }

    suspend fun createChat(title: String): ChatThread = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("title", title) }.toString()
        TonaJsonMappers.parseChatDetail(postJson("/api/chats", payload))
    }

    suspend fun getChat(chatId: String): ChatThread = withContext(Dispatchers.IO) {
        val chat = TonaJsonMappers.parseChatDetail(getJson("/api/chats/$chatId"))
        val widgets = runCatching { getCanvas(chatId) }.getOrDefault(emptyList())
        chat.copy(widgets = widgets)
    }

    suspend fun getCanvas(chatId: String): List<CanvasWidget> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseCanvasWidgets(getJson("/api/chats/$chatId/canvas"))
    }

    suspend fun streamMessage(
        chatId: String,
        content: String,
        onDelta: (String) -> Unit,
    ): String = withContext(Dispatchers.IO) {
        val payload = buildJsonObject { put("content", content) }.toString()
        val req = requestBuilder("/api/chats/$chatId/messages", mutating = true)
            .header("Accept", "text/event-stream")
            .post(payload.toRequestBody(jsonMedia))
            .build()
        val fullText = StringBuilder()
        streamClient.newCall(req).execute().use { resp ->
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
        TonaJsonMappers.parseTodos(getJson("/api/todos"))
    }

    suspend fun createTodo(rawTitle: String, bucket: String): TodoItem = withContext(Dispatchers.IO) {
        val payload = buildJsonObject {
            put("raw", rawTitle)
            put("due_bucket", bucket)
        }.toString()
        val obj = postJson("/api/todos", payload)
        TonaJsonMappers.parseTodos(JsonObject(mapOf("todos" to JsonArray(listOf(obj))))).first()
    }

    suspend fun toggleTodo(id: String) = withContext(Dispatchers.IO) {
        postJson("/api/todos/$id/toggle", "{}")
    }

    suspend fun listDocuments(): List<DocumentItem> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseDocuments(getJson("/api/documents"))
    }

    suspend fun uploadDocument(filename: String, bytes: ByteArray): DocumentItem = withContext(Dispatchers.IO) {
        val encoded = URLEncoder.encode(filename, "UTF-8")
        val req = requestBuilder("/api/documents?name=$encoded", mutating = true)
            .post(bytes.toRequestBody(octetMedia))
            .build()
        client.newCall(req).execute().use { resp ->
            ensureSuccess(resp)
            val root = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
            val docObj = root["document"] as? JsonObject ?: root
            TonaJsonMappers.parseDocuments(JsonObject(mapOf("documents" to JsonArray(listOf(docObj))))).first()
        }
    }

    suspend fun fetchDocumentPreview(docId: String): ByteArray? = withContext(Dispatchers.IO) {
        fetchBytes("/api/documents/$docId/preview")
    }

    suspend fun fetchDocumentPage(docId: String, page: Int): ByteArray? = withContext(Dispatchers.IO) {
        fetchBytes("/api/documents/$docId/page/$page")
    }

    suspend fun listNotes(): List<NoteItem> = withContext(Dispatchers.IO) {
        TonaJsonMappers.parseNotesTree(getJson("/api/notes"))
    }

    suspend fun loadNoteDetail(note: NoteItem): NoteItem = withContext(Dispatchers.IO) {
        val encoded = URLEncoder.encode(note.path, "UTF-8")
        val page = getJson("/api/notes/page?path=$encoded")
        val text = page["text"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val rev = page["rev"]?.jsonPrimitive?.contentOrNull.orEmpty()
        val versRoot = runCatching { getJson("/api/notes/versions?path=$encoded") }.getOrNull()
        val versArr = versRoot?.get("versions") as? JsonArray
        val versions = buildList {
            versArr?.forEachIndexed { idx, el ->
                val vObj = el as? JsonObject ?: return@forEachIndexed
                val vId = vObj["id"]?.jsonPrimitive?.contentOrNull.orEmpty()
                val label = "v${idx + 1} · ${vObj["time"]?.jsonPrimitive?.contentOrNull.orEmpty().take(10)}"
                val vBody = if (vId.isNotBlank()) {
                    runCatching {
                        val encId = URLEncoder.encode(vId, "UTF-8")
                        getJson("/api/notes/version?path=$encoded&id=$encId")["text"]
                            ?.jsonPrimitive?.contentOrNull.orEmpty()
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
        val req = requestBuilder("/api/notes/page", mutating = true)
            .put(payload.toRequestBody(jsonMedia))
            .build()
        client.newCall(req).execute().use { resp ->
            ensureSuccess(resp)
            val obj = TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
            obj["rev"]?.jsonPrimitive?.contentOrNull.orEmpty()
        }
    }

    suspend fun search(query: String): List<SearchHitItem> = withContext(Dispatchers.IO) {
        val encoded = URLEncoder.encode(query, "UTF-8")
        TonaJsonMappers.parseSearchHits(getJson("/api/search?q=$encoded&limit=20"))
    }

    suspend fun transcribeAudio(wavBytes: ByteArray, language: String): String = withContext(Dispatchers.IO) {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "file",
                "dictation.wav",
                wavBytes.toRequestBody("audio/wav".toMediaType()),
            )
            .addFormDataPart("language", language)
            .addFormDataPart("response_format", "verbose_json")
            .build()
        val paths = listOf("/api/audio/transcriptions", "/api/audio/transcribe")
        var lastError: Exception? = null
        for (path in paths) {
            val req = requestBuilder(path, mutating = true).post(body).build()
            try {
                client.newCall(req).execute().use { resp ->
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

    private fun getJson(path: String): JsonObject {
        val req = requestBuilder(path, mutating = false).get().build()
        client.newCall(req).execute().use { resp ->
            ensureSuccess(resp)
            return TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }
    }

    private fun postJson(path: String, payload: String): JsonObject {
        val req = requestBuilder(path, mutating = true)
            .post(payload.toRequestBody(jsonMedia))
            .build()
        client.newCall(req).execute().use { resp ->
            ensureSuccess(resp)
            return TonaJsonMappers.parseObject(resp.body?.string().orEmpty())
        }
    }

    private fun fetchBytes(path: String): ByteArray? {
        val req = requestBuilder(path, mutating = false).get().build()
        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful || resp.code == 204) return null
            return resp.body?.bytes()
        }
    }

    private fun requestBuilder(path: String, mutating: Boolean): Request.Builder {
        val builder = Request.Builder()
            .url("$cleanBase$path")
            .header("X-Tona-App", "1")
        if (mutating) {
            builder.header("Origin", cleanBase)
        }
        if (cookieHeader.isNotBlank()) {
            builder.header("Cookie", cookieHeader)
        }
        return builder
    }

    private fun ensureSuccess(resp: Response) {
        if (!resp.isSuccessful) {
            val raw = resp.body?.string().orEmpty()
            val obj = TonaJsonMappers.parseObject(raw)
            val msg = obj["message"]?.jsonPrimitive?.contentOrNull
                ?: "Server returned HTTP ${resp.code}."
            throw TonaApiException(resp.code, msg)
        }
    }
}
