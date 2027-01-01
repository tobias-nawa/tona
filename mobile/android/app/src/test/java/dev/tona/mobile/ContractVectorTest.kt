// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.ApiCompatibility
import dev.tona.mobile.data.CompatibilityState
import dev.tona.mobile.data.FormulaEvaluator
import dev.tona.mobile.data.ServerInfo
import dev.tona.mobile.data.TonaClient
import dev.tona.mobile.data.TonaJsonMappers
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.CachedTodoStep
import dev.tona.mobile.sync.FractionalIndex
import dev.tona.mobile.sync.SyncMerge
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOpKind
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushOpResult
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.WorkspaceSnapshot
import dev.tona.mobile.sync.SyncWireMappers
import java.io.File
import java.net.URLDecoder
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.int
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ContractVectorTest {
    private fun loadVectorObject(filename: String): JsonObject {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null) {
            val candidate = File(dir, "data/contracts/vectors/$filename")
            if (candidate.isFile) {
                return TonaJsonMappers.parseObject(candidate.readText(Charsets.UTF_8))
            }
            dir = dir.parentFile
        }
        error("Contract vector file not found: $filename")
    }

    @Test
    fun todoLimitsVectorsMatchMirroredConstants() {
        val doc = loadVectorObject("todo_limits_vectors.json")
        assertEquals(doc["max_title"]!!.jsonPrimitive.int, SyncMutations.MAX_TODO_TITLE)
        assertEquals(doc["max_subtasks"]!!.jsonPrimitive.int, SyncMutations.MAX_TODO_SUBTASKS)
        assertEquals(doc["max_list_name"]!!.jsonPrimitive.int, SyncMutations.MAX_TODO_LIST_NAME)
        assertEquals(doc["max_subtask_text"]!!.jsonPrimitive.int, SyncMutations.MAX_TODO_SUBTASK_TEXT)
    }

    @Test
    fun syncPushStatusVectorsMatchContract() {
        val doc = loadVectorObject("sync_push_status_vectors.json")
        assertEquals(doc["max_note_bytes"]!!.jsonPrimitive.int, SyncMutations.MAX_NOTE_BYTES)
        val statuses = doc["statuses"]!!.jsonArray
        assertTrue(statuses.isNotEmpty())

        fun kept(status: String): Boolean {
            val op = SyncOperation(opId = "vector-op", kind = SyncOpKind.NOTE_SAVE, entityId = "vector.md", timestampMs = 1L)
            val snap = WorkspaceSnapshot(outbox = listOf(op))
            val resp = SyncPushResponse(results = listOf(SyncPushOpResult(opId = "vector-op", status = status)))
            val outcome = SyncMutations.applyPushBatch(snap, listOf(op), resp, now = 2L)
            return outcome.snapshot.outbox.any { it.opId == "vector-op" }
        }

        for (el in statuses) {
            val entry = el.jsonObject
            val status = entry["status"]!!.jsonPrimitive.content
            assertEquals(status, entry["keep_in_outbox"]!!.jsonPrimitive.boolean, kept(status))
        }
        assertTrue("unknown status must stay queued", kept("status-from-a-newer-server"))
    }

    @Test
    fun apiCompatibilityVectorsMatchContract() {
        val doc = loadVectorObject("api_compat_vectors.json")
        val cases = doc["cases"]!!.jsonArray
        assertTrue(cases.isNotEmpty())

        for (el in cases) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val clientApi = tc["client_api"]!!.jsonPrimitive.int
            val minServerApi = tc["min_server_api"]!!.jsonPrimitive.int
            val expectedCaps = tc["expected_capabilities"]!!.jsonArray.map { it.jsonPrimitive.content }.toSet()
            val server = ServerInfo.fromJson(tc["server"]!!.jsonObject)
            val expectedStatus = tc["expected_status"]!!.jsonPrimitive.content
            val expectedMissing = tc["expected_missing_capabilities"]!!.jsonArray
                .map { it.jsonPrimitive.content }
                .toSet()

            val state = ApiCompatibility.evaluateServerCompatibility(
                info = server,
                clientApiVersion = clientApi,
                minServerApiVersion = minServerApi,
                expectedCapabilities = expectedCaps,
            )
            when (expectedStatus) {
                "compatible" -> assertEquals(name, CompatibilityState.Compatible, state)
                "degraded" -> assertEquals(
                    name,
                    CompatibilityState.Degraded(missingCapabilities = expectedMissing, serverVersion = server.version),
                    state,
                )
                "server_update_required" -> {
                    val wantApi = tc["expected_server_api"]?.jsonPrimitive?.intOrNull ?: server.apiVersion
                    assertEquals(
                        name,
                        CompatibilityState.ServerUpdateRequired(serverVersion = server.version, serverApi = wantApi),
                        state,
                    )
                }
                "app_update_required" -> {
                    val wantMin = tc["expected_min_client_api"]?.jsonPrimitive?.intOrNull ?: server.minClientApi
                    assertEquals(
                        name,
                        CompatibilityState.AppUpdateRequired(minClientApi = wantMin, serverVersion = server.version),
                        state,
                    )
                }
                else -> error("Unknown expected_status $expectedStatus in $name")
            }
        }
    }

    @Test
    fun fractionalIndexVectorsMatchContract() {
        val doc = loadVectorObject("fracindex_vectors.json")
        assertEquals(doc["alphabet"]!!.jsonPrimitive.content, FractionalIndex.ALPHABET)

        for (el in doc["validity"]!!.jsonArray) {
            val tc = el.jsonObject
            val key = tc["key"]!!.jsonPrimitive.content
            val valid = tc["valid"]!!.jsonPrimitive.boolean
            assertEquals("validity($key)", valid, FractionalIndex.isValidKey(key))
        }

        for (el in doc["between"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val prev = tc["prev"]!!.jsonPrimitive.content
            val next = tc["next"]!!.jsonPrimitive.content
            val expected = tc["expected"]!!.jsonPrimitive.content
            val mid = FractionalIndex.between(prev.ifEmpty { null }, next.ifEmpty { null })
            assertEquals(name, expected, mid)
            assertTrue(name, FractionalIndex.isValidKey(mid))
            if (prev.isNotEmpty()) assertTrue("$name: $prev < $mid", prev < mid)
            if (next.isNotEmpty()) assertTrue("$name: $mid < $next", mid < next)
        }

        for (el in doc["initial_counts"]!!.jsonArray) {
            val count = el.jsonPrimitive.int
            val keys = FractionalIndex.initial(count)
            assertEquals(count, keys.size)
            for (i in keys.indices) {
                assertTrue(FractionalIndex.isValidKey(keys[i]))
                if (i > 0) assertTrue(keys[i - 1] < keys[i])
            }
        }

        for (el in doc["bisections"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            var lo = tc["prev"]!!.jsonPrimitive.content
            var hi = tc["next"]!!.jsonPrimitive.content
            val steps = tc["steps"]!!.jsonPrimitive.int
            val move = tc["move"]!!.jsonPrimitive.content
            repeat(steps) {
                val mid = FractionalIndex.between(lo, hi)
                assertTrue(name, FractionalIndex.isValidKey(mid))
                assertTrue("$name: $lo < $mid < $hi", lo < mid && mid < hi)
                if (move == "prev") lo = mid else hi = mid
            }
        }
    }

    @Test
    fun syncMergeAndSortVectorsMatchContract() {
        val doc = loadVectorObject("sync_merge_vectors.json")

        for (el in doc["timestamp_comparisons"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val a = tc["a"]!!.jsonPrimitive.content
            val b = tc["b"]!!.jsonPrimitive.content
            val expected = tc["expected"]!!.jsonPrimitive.int
            assertEquals(name, expected, SyncMerge.compareTS(a, b))
        }

        for (el in doc["todo_merges"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val pending = tc["has_pending_local"]!!.jsonPrimitive.boolean
            val local = parseVectorTodo(tc["local"]!!.jsonObject)
            val remote = parseVectorTodo(tc["remote"]!!.jsonObject)
            val expected = tc["expected"]!!.jsonObject

            val merged = SyncMerge.mergeTodoFields(local, remote, hasPendingLocal = pending)
            assertEquals(name, expected["title"]!!.jsonPrimitive.content, merged.title)
            assertEquals(name, expected["done"]!!.jsonPrimitive.boolean, merged.done)
            assertEquals(name, expected["due_date"]!!.jsonPrimitive.content, merged.due)
            assertEquals(name, expected["due_bucket"]!!.jsonPrimitive.content, merged.bucket)
            assertEquals(name, expected["list_name"]!!.jsonPrimitive.content, merged.listName)
            assertEquals(name, expected["sort_key"]!!.jsonPrimitive.content, merged.sortKey)
            assertEquals(name, expected["deleted"]!!.jsonPrimitive.boolean, merged.deletedAt != null)
            assertEquals(name, expected["sync_rev"]!!.jsonPrimitive.long, merged.syncRev)
            assertEquals(name, parseSteps(expected["subtasks"]!!.jsonArray), merged.steps)

            val wantClocks = expected["field_clocks"]!!.jsonObject.entries.associate { (k, v) ->
                k to requireNotNull(SyncWireMappers.parseTimestampMs(v.jsonPrimitive.content, null))
            }
            assertEquals(name, wantClocks, merged.fieldClocks)
        }

        for (el in doc["todo_sorts"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val items = tc["items"]!!.jsonArray.map { row ->
                val obj = row.jsonObject
                CachedTodo(
                    id = obj["id"]!!.jsonPrimitive.content,
                    title = obj["id"]!!.jsonPrimitive.content,
                    done = false,
                    sortKey = obj["sort_key"]!!.jsonPrimitive.content,
                )
            }
            val wantIds = tc["expected_ids"]!!.jsonArray.map { it.jsonPrimitive.content }
            assertEquals(name, wantIds, SyncMerge.sortTodos(items).map { it.id })
        }
    }

    @Test
    fun syncWireVectorsMatchContract() {
        val doc = loadVectorObject("sync_wire_vectors.json")

        for (el in doc["pull_payloads"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val parsed = SyncWireMappers.parseDeltaResponse(tc["payload"]!!.jsonObject)
            val exp = tc["expected"]!!.jsonObject

            assertEquals(name, exp["protocol_version"]!!.jsonPrimitive.int, parsed.protocolVersion)
            assertEquals(name, exp["cursor"]!!.jsonPrimitive.long, parsed.cursor)
            assertEquals(name, exp["epoch"]!!.jsonPrimitive.content, parsed.epoch)
            assertEquals(name, exp["reset"]!!.jsonPrimitive.boolean, parsed.reset)
            assertEquals(name, exp["todo_count"]!!.jsonPrimitive.int, parsed.todos.size)
            assertEquals(
                name,
                exp["deleted_todo_ids"]!!.jsonArray.map { it.jsonPrimitive.content },
                parsed.todos.filter { it.deletedAt != null }.map { it.id },
            )
            assertEquals(name, exp["note_count"]!!.jsonPrimitive.int, parsed.notes.size)
            assertEquals(
                name,
                exp["deleted_note_paths"]!!.jsonArray.map { it.jsonPrimitive.content },
                parsed.notes.filter { it.deleted }.map { it.path },
            )
            assertEquals(name, exp["document_count"]!!.jsonPrimitive.int, parsed.documents.size)
            assertEquals(
                name,
                exp["deleted_document_ids"]!!.jsonArray.map { it.jsonPrimitive.content },
                parsed.documents.filter { it.deleted }.map { it.id },
            )
            assertEquals(name, exp["chat_count"]!!.jsonPrimitive.int, parsed.chats.size)
            assertEquals(
                name,
                exp["deleted_chat_ids"]!!.jsonArray.map { it.jsonPrimitive.content },
                parsed.chats.filter { it.deleted }.map { it.id },
            )
        }

        for (el in doc["push_responses"]!!.jsonArray) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val parsed = SyncWireMappers.parsePushResponse(tc["payload"]!!.jsonObject)
            val exp = tc["expected"]!!.jsonObject

            assertEquals(name, exp["protocol_version"]!!.jsonPrimitive.int, parsed.protocolVersion)
            assertEquals(name, exp["cursor"]!!.jsonPrimitive.long, parsed.serverCursor)
            assertEquals(name, exp["result_count"]!!.jsonPrimitive.int, parsed.results.size)
            val byId = parsed.results.associateBy { it.opId }
            val conf = requireNotNull(byId[exp["conflict_op_id"]!!.jsonPrimitive.content])
            assertEquals(name, "conflict_copy", conf.status)
            assertEquals(name, exp["conflict_path"]!!.jsonPrimitive.content, conf.conflictCopyPath)
            assertEquals(name, exp["conflict_note_rev"]!!.jsonPrimitive.long, conf.rev)
            val rej = requireNotNull(byId[exp["rejected_op_id"]!!.jsonPrimitive.content])
            assertEquals(name, "rejected", rej.status)
            assertEquals(name, exp["rejected_error"]!!.jsonPrimitive.content, rej.error)
        }

        val encodedPush = SyncWireMappers.encodePushBody("android-contract-test", emptyList())
        val pushObj = TonaJsonMappers.parseObject(encodedPush)
        assertEquals(SyncWireMappers.SYNC_PROTOCOL_VERSION, pushObj["protocol_version"]!!.jsonPrimitive.int)
        assertEquals("android-contract-test", pushObj["client_id"]!!.jsonPrimitive.content)
    }

    @Test
    fun formulaEvaluatorCoreVectorsMatchContract() {
        val doc = loadVectorObject("formula_eval_vectors.json")
        val cases = doc["core"]!!.jsonArray
        assertTrue(cases.isNotEmpty())

        for (el in cases) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val expr = tc["expression"]!!.jsonPrimitive.content
            val ok = tc["ok"]!!.jsonPrimitive.boolean
            val got = FormulaEvaluator.evaluate(expr)
            if (ok) {
                assertEquals(name, tc["expected"]!!.jsonPrimitive.content, got)
            } else {
                assertNull("$name should fail but returned $got", got)
            }
        }
    }

    @Test
    fun liveGoWireResponsesDecodeWithProductionMappers() {
        val endpoints = loadVectorObject("live_wire_responses.json")["endpoints"]!!.jsonObject

        val hits = TonaJsonMappers.parseSearchHits(endpoints["search"]!!.jsonObject)
        assertTrue("expected >= 3 search hits", hits.size >= 3)
        assertTrue("every hit must have non-empty id from src", hits.all { it.id.isNotBlank() })
        assertEquals("search hit ids must be unique", hits.size, hits.map { it.id }.toSet().size)
        assertTrue(setOf("note", "document", "chat").all { k -> hits.any { it.kind == k } })
        assertEquals("doc_contract_pdf_001", hits.first { it.kind == "document" }.id)

        val rawDocs = endpoints["documents_list"]!!.jsonObject["documents"]!!.jsonArray
        assertTrue(
            "live wire documents_list must include a scope=local fixture to verify client filtering",
            rawDocs.any { it.jsonObject["scope"]?.jsonPrimitive?.contentOrNull == "local" },
        )
        val docs = TonaJsonMappers.parseDocuments(endpoints["documents_list"]!!.jsonObject)
        assertEquals(1, docs.size)
        assertEquals("acme-q4-invoice.pdf", docs[0].filename)
        assertEquals(3, docs[0].pages)

        val detailObj = endpoints["document_detail"]!!.jsonObject["document"]!!.jsonObject
        assertTrue(detailObj["fields"]!!.jsonArray.isNotEmpty())
        assertEquals(2, detailObj["line_items"]!!.jsonArray.size)
        val detailDoc = requireNotNull(TonaJsonMappers.parseDocumentObject(detailObj))
        assertEquals("acme-q4-invoice.pdf", detailDoc.filename)
        assertEquals(3, detailDoc.pages)
        assertEquals(2, detailDoc.lineItems.size)
        assertEquals("Compute Cluster", detailDoc.lineItems[0].label)
        assertEquals("EUR 160.00", detailDoc.lineItems[0].amount)
        val fieldsOnlyObj = JsonObject(detailObj.filterKeys { it != "line_items" })
        val fieldsDoc = requireNotNull(TonaJsonMappers.parseDocumentObject(fieldsOnlyObj))
        assertTrue("fields array fallback must decode", fieldsDoc.lineItems.isNotEmpty())

        val todos = TonaJsonMappers.parseTodos(endpoints["todos_list"]!!.jsonObject)
        val noDue = requireNotNull(todos.find { it.id == "0194f100-0001-7000-8000-000000000001" })
        assertEquals("none", noDue.bucket)
        assertEquals("", noDue.due)
        assertNotEquals("Today", noDue.due)
        assertEquals("V", noDue.sortKey)
        assertTrue(noDue.fieldClocks.isNotEmpty())
        val dated = requireNotNull(todos.find { it.id == "0194f100-0002-7000-8000-000000000002" })
        assertEquals("2099-12-31", dated.due)
        assertEquals(1, dated.steps.size)

        val chat = TonaJsonMappers.parseChatDetail(endpoints["chat_detail"]!!.jsonObject)
        assertEquals("0123456789abcdef0123456789abcdef", chat.id)
        assertNotEquals(CachedNote.LABEL_RECENT, chat.updated)
        assertEquals("10:00", chat.updated)
        assertEquals(2, chat.messages.size)
        assertEquals("doc_contract_pdf_001", chat.messages[1].sources.first().docId)

        val rawTree = endpoints["notes_tree"]!!.jsonObject["tree"]!!.jsonArray
        assertTrue(
            "live wire notes_tree must include a scope=local fixture with children",
            rawTree.any {
                val obj = it.jsonObject
                obj["scope"]?.jsonPrimitive?.contentOrNull == "local" &&
                    obj["children"]?.jsonArray?.isNotEmpty() == true
            },
        )
        val notes = TonaJsonMappers.parseNotesTree(endpoints["notes_tree"]!!.jsonObject)
        assertEquals(listOf("Projects/Roadmap", "Welcome"), notes.map { it.path })

        val pull = SyncWireMappers.parseDeltaResponse(endpoints["sync_pull"]!!.jsonObject)
        assertEquals(1, pull.protocolVersion)
        assertTrue(pull.cursor > 0L)
        assertEquals("epoch-contract-v1", pull.epoch)
        assertEquals(2, pull.notes.size)
        assertEquals(1, pull.documents.size)
        assertEquals(1, pull.chats.size)
        assertTrue(pull.todos.any { it.id == "0194f100-0001-7000-8000-000000000001" && it.bucket == "none" })
    }

    private fun parseVectorTodo(obj: JsonObject): CachedTodo {
        val rawClocks = (obj["field_clocks"] as? JsonObject).orEmpty().mapNotNull { (k, v) ->
            val ts = SyncWireMappers.parseTimestampMs(v.jsonPrimitive.contentOrNull, null) ?: return@mapNotNull null
            k to ts
        }.toMap()
        return CachedTodo(
            id = obj["id"]!!.jsonPrimitive.content,
            title = obj["title"]!!.jsonPrimitive.content,
            done = obj["done"]!!.jsonPrimitive.boolean,
            bucket = obj["due_bucket"]!!.jsonPrimitive.content,
            due = obj["due_date"]!!.jsonPrimitive.content,
            listName = obj["list_name"]!!.jsonPrimitive.content,
            sortKey = obj["sort_key"]!!.jsonPrimitive.content,
            fieldClocks = rawClocks,
            deletedAt = SyncWireMappers.parseTimestampMs(obj["deleted_at"]?.jsonPrimitive?.contentOrNull, null),
            syncRev = obj["sync_rev"]!!.jsonPrimitive.long,
            steps = parseSteps(obj["subtasks"]!!.jsonArray),
        )
    }

    private fun parseSteps(arr: JsonArray): List<CachedTodoStep> = arr.map { st ->
        val obj = st.jsonObject
        CachedTodoStep(
            text = obj["text"]!!.jsonPrimitive.content,
            done = obj["done"]!!.jsonPrimitive.boolean,
        )
    }

    @Test
    fun pairedRedactionVectorsMatchContract() {
        val doc = loadVectorObject("paired_redaction_vectors.json")
        val cases = doc["cases"]!!.jsonArray
        assertTrue(cases.isNotEmpty())

        for (el in cases) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val root = JsonObject(
                mapOf(
                    "id" to JsonPrimitive("vector"),
                    "title" to JsonPrimitive("Vector"),
                    "messages" to tc["input"]!!.jsonArray,
                ),
            )
            val actual = TonaJsonMappers.parseChatDetail(root).messages.map { it.role to it.text }
            val expected = tc["expected"]!!.jsonArray.map {
                val m = it.jsonObject
                m["role"]!!.jsonPrimitive.content to m["content"]!!.jsonPrimitive.content
            }
            assertEquals(name, expected, actual)
        }
    }

    @Test
    fun queryEncodingVectorsMatchContract() {
        val doc = loadVectorObject("query_encoding_vectors.json")
        val cases = doc["cases"]!!.jsonArray
        assertTrue(cases.isNotEmpty())
        val client = TonaClient("https://tona.ts.net")

        for (el in cases) {
            val tc = el.jsonObject
            val name = tc["name"]!!.jsonPrimitive.content
            val raw = tc["raw"]!!.jsonPrimitive.content
            val encoded = tc["encoded"]!!.jsonPrimitive.content
            val decoded = tc["decoded"]!!.jsonPrimitive.content
            assertEquals(name, decoded, URLDecoder.decode(encoded, Charsets.UTF_8.name()))

            val url = client.apiUrl("api", "documents", query = mapOf("name" to raw))
            val wireQuery = requireNotNull(url.encodedQuery) { name }
            assertTrue(name, wireQuery.startsWith("name="))
            val wireVal = wireQuery.removePrefix("name=")
            assertTrue("$name: literal '+' left in query: $wireVal", '+' !in wireVal)
            assertEquals(name, decoded, URLDecoder.decode(wireVal, Charsets.UTF_8.name()))
        }
    }
}
