// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.NoteVersion
import dev.tona.mobile.data.SessionHost
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.CachedTodo
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncDeltaResponse
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.SyncOperation
import dev.tona.mobile.sync.SyncPushResponse
import dev.tona.mobile.sync.SyncTransport
import dev.tona.mobile.sync.WorkspaceSnapshot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class Audit1054HardeningTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun patchTodoOnEmptyOrTombstonedSnapshotIsStrictNoOp() = runTest {
        val emptySnapshot = WorkspaceSnapshot()
        val staleItem = TodoItem(
            id = "revoked-todo-1",
            title = "Sensitive revoked task",
            done = false,
            due = "2026-04-01",
            bucket = "today",
            listName = "Private",
        )

        val (afterEmpty, returnedEmpty) = SyncMutations.patchTodo(emptySnapshot, staleItem, now = 1_700_000_000_000L)
        assertSame("patchTodo on empty snapshot must return identical snapshot", emptySnapshot, afterEmpty)
        assertTrue(afterEmpty.todos.isEmpty())
        assertTrue(afterEmpty.outbox.isEmpty())
        assertEquals(staleItem, returnedEmpty)

        val tombstoned = CachedTodo.fromTodoItem(staleItem).copy(deletedAt = 1_699_999_000_000L)
        val deletedSnapshot = WorkspaceSnapshot(todos = listOf(tombstoned))
        val (afterDeleted, _) = SyncMutations.patchTodo(
            deletedSnapshot,
            staleItem.copy(title = "Resurrected"),
            now = 1_700_000_000_100L,
        )
        assertSame("patchTodo on tombstoned todo must return identical snapshot", deletedSnapshot, afterDeleted)
        assertTrue(afterDeleted.outbox.isEmpty())

        // Verify through SyncEngine + disk store after revocation wipe.
        val dir = tempFolder.newFolder("patch-wiped-store")
        val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
        val engine = SyncEngine(wsStore, StaticConnectivityObserver(false))
        engine.seedWorkspace(todos = listOf(staleItem), notes = emptyList(), documents = emptyList(), chats = emptyList())
        engine.clearLocalWorkspace()

        engine.patchTodo(staleItem.copy(title = "Edited during teardown"))
        engine.flushPendingWrites()

        assertTrue(engine.snapshot.value.todos.isEmpty())
        assertTrue(engine.snapshot.value.outbox.isEmpty())
        val reloaded = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L).load()
        assertTrue("Disk snapshot must remain empty after revoked patchTodo", reloaded.todos.isEmpty())
        assertTrue("Disk outbox must remain empty after revoked patchTodo", reloaded.outbox.isEmpty())
    }

    @Test
    fun workspaceCoordinatorMutationsFailClosedWhenOnboardingOrRevoked() = runTest {
        val scenarios = listOf(
            "showOnboarding" to TonaUiState(showOnboarding = true, authRevoked = false, offlineDemo = false),
            "authRevoked" to TonaUiState(showOnboarding = false, authRevoked = true, offlineDemo = false),
            "onboardingAndRevoked" to TonaUiState(showOnboarding = true, authRevoked = true, offlineDemo = false),
        )
        for ((name, baseState) in scenarios) {
            val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
            try {
                val dir = tempFolder.newFolder("fail-closed-$name")
                val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
                val engine = SyncEngine(wsStore, StaticConnectivityObserver(true))
                val todo = TodoItem("t-1", "Original", false, "", "today", "General")
                val note = NoteItem(
                    id = "n-1",
                    path = "notes/secret.md",
                    title = "Secret",
                    updated = CachedNote.LABEL_RECENT,
                    versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "v1", loaded = true)),
                )
                engine.seedWorkspace(listOf(todo), listOf(note), emptyList(), emptyList())

                val state = MutableStateFlow(baseState.copy(todos = listOf(todo), notes = listOf(note)))
                val host = SessionHost(
                    scope = scope,
                    state = state,
                    streamingText = MutableStateFlow(""),
                    docPreview = MutableStateFlow(null),
                    stringProvider = { "blocked" },
                    pairedBannerOf = { a, b -> "$a $b" },
                )
                val coordinator = WorkspaceCoordinator(host, engine, onSyncNow = {})

                coordinator.addTodo("Should not create")
                coordinator.toggleTodo(todo.id)
                coordinator.updateTodo(todo.copy(title = "Should not update"))
                coordinator.deleteTodo(todo.id)
                coordinator.moveTodo(todo.id, moveUp = true)
                coordinator.saveNoteBody(note.id, 0, "Should not save")
                coordinator.uploadCapturedDocument("scan.jpg", byteArrayOf(1, 2, 3))
                engine.setOfflineOverride(true)
                coordinator.uploadCapturedDocument("offline-scan.jpg", byteArrayOf(4, 5, 6))
                coordinator.sendChatMessage("Should not chat")
                val voiceResult = coordinator.transcribeVoice(byteArrayOf(7, 8, 9))
                assertTrue("transcribeVoice must fail closed in $name", voiceResult.isFailure)

                engine.flushPendingWrites()
                assertTrue("outbox must stay empty in $name", engine.snapshot.value.outbox.isEmpty())
                assertTrue("pendingUploads must stay empty in $name", engine.snapshot.value.pendingUploads.isEmpty())
                assertTrue("documents must stay empty in $name", state.value.documents.isEmpty())
                assertTrue("chats must stay empty in $name", state.value.chats.isEmpty())
                assertEquals("Original", engine.visibleTodos().single().title)
                assertEquals("v1", engine.visibleNotes().single().versions.single().body)
            } finally {
                scope.coroutineContext[Job]?.cancelAndJoin()
            }
        }
    }

    @Test
    fun nonDemoWithNullClientDoesNotFallThroughToDemoOrWriteToDisk() = runTest {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        try {
            val dir = tempFolder.newFolder("null-client-non-demo")
            val wsStore = OfflineWorkspaceStore(dir, coalesceDelayMs = 0L)
            val engine = SyncEngine(wsStore, StaticConnectivityObserver(true), ioDispatcher = Dispatchers.Unconfined)
            engine.ensureLoaded()

            val state = MutableStateFlow(
                TonaUiState(
                    showOnboarding = false,
                    authRevoked = false,
                    offlineDemo = false,
                    chats = listOf(ChatThread("c1", "Existing", "today", "Now", emptyList(), emptyList())),
                    activeChatId = "c1",
                    notes = listOf(
                        NoteItem(
                            id = "n1",
                            path = "notes/a.md",
                            title = "Alpha",
                            updated = CachedNote.LABEL_RECENT,
                            versions = listOf(NoteVersion("current", CachedNote.LABEL_CURRENT, "Alpha text", loaded = true)),
                        ),
                    ),
                ),
            )
            val host = SessionHost(
                scope = scope,
                state = state,
                streamingText = MutableStateFlow(""),
                docPreview = MutableStateFlow(null),
                stringProvider = { "host required" },
                pairedBannerOf = { a, b -> "$a $b" },
            )
            // host.client is intentionally null and no sync transport is attached.
            val coordinator = WorkspaceCoordinator(host, engine, onSyncNow = {})

            // Online non-demo with null client must not synthesize demo document, demo chat, demo voice, or demo search.
            coordinator.uploadCapturedDocument("rogue.jpg", byteArrayOf(1, 2, 3))
            assertTrue("Must not create demo scanned document", state.value.documents.isEmpty())
            assertTrue("Must not queue upload without client/transport", engine.snapshot.value.pendingUploads.isEmpty())

            coordinator.sendChatMessage("Hello")
            assertTrue("Must not append demo chat reply", state.value.activeChat?.messages.orEmpty().isEmpty())

            val voice = coordinator.transcribeVoice(byteArrayOf(1, 2))
            assertTrue("Must not return demo voice transcript", voice.isFailure)

            coordinator.updateSearchQuery("Alpha")
            assertTrue("Online non-demo null client must not run demo search", state.value.searchHits.isEmpty())

            // Offline non-demo without client OR transport must also refuse to persist uploads to disk.
            engine.setOfflineOverride(true)
            coordinator.uploadCapturedDocument("rogue-offline.jpg", byteArrayOf(4, 5, 6))
            assertTrue("Offline unauthenticated upload must not write to disk", engine.snapshot.value.pendingUploads.isEmpty())

            // Once paired with a transport, offline-first upload queueing works cleanly.
            engine.attachTransport(NoOpSyncTransport())
            coordinator.uploadCapturedDocument("paired-offline.jpg", byteArrayOf(7, 8, 9))
            assertEquals(1, engine.snapshot.value.pendingUploads.size)
            assertEquals("paired-offline.jpg", engine.snapshot.value.pendingUploads.single().filename)
        } finally {
            scope.coroutineContext[Job]?.cancelAndJoin()
        }
    }

    private class NoOpSyncTransport : SyncTransport {
        override suspend fun pushSync(clientId: String, ops: List<SyncOperation>) = SyncPushResponse(emptyList(), 0L)
        override suspend fun pullSync(since: Long, epoch: String) = SyncDeltaResponse(0L, "", false, emptyList(), emptyList(), emptyList(), emptyList())
        override suspend fun uploadDocument(filename: String, bytes: ByteArray) =
            DocumentItem("d1", filename, filename, "Inbox", "", "", 1, "", emptyList())
    }
}
