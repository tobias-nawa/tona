// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.CanvasWidget
import dev.tona.mobile.data.DemoRepository
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DemoRepositoryTest {
    @Test
    fun providesRichDemoDatasetAcrossAllTabs() {
        val chats = DemoRepository.initialChats()
        val todos = DemoRepository.initialTodos()
        val docs = DemoRepository.initialDocuments()
        val notes = DemoRepository.initialNotes()

        assertEquals(4, chats.size)
        assertTrue(chats.first().widgets.any { it is CanvasWidget.Chart })
        assertTrue(chats.first().widgets.any { it is CanvasWidget.Calculator })
        assertEquals(5, todos.size)
        assertEquals(4, docs.size)
        assertEquals(3, notes.size)
        assertTrue(notes.all { it.versions.size == 3 })
    }

    @Test
    fun unifiedSearchFindsMatchesAcrossNotesDocsChatsAndTodos() {
        val chats = DemoRepository.initialChats()
        val docs = DemoRepository.initialDocuments()
        val notes = DemoRepository.initialNotes()
        val todos = DemoRepository.initialTodos()

        val hits = DemoRepository.demoSearch("Helios-9", chats, docs, notes, todos)
        val kinds = hits.map { it.kind }.toSet()
        assertTrue("note" in kinds)
        assertTrue("document" in kinds)
        assertTrue("chat" in kinds)
        assertTrue("todo" in kinds)
    }

    @Test
    fun buildsDemoReplyAndScannedDocument() {
        val reply = DemoRepository.demoReplyFor("Check Sonnenberg invoice", "1")
        assertEquals("assistant", reply.role)
        assertTrue(reply.sources.isNotEmpty())

        val scanned = DemoRepository.demoScannedDocument("42")
        assertEquals("Cloud / AWS", scanned.folder)
        assertTrue(scanned.lineItems.isNotEmpty())
    }
}
