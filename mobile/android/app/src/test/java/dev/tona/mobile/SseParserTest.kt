// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.SseParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SseParserTest {
    @Test
    fun parsesStartDeltaAndDoneEvents() {
        val stream = buildString {
            append(": keep-alive\n\n")
            append("event: start\n")
            append("data: {\"id\":\"c1\",\"title\":\"Chat\"}\n\n")
            append("event: delta\n")
            append("data: {\"text\":\"Hello \"}\n\n")
            append("event: delta\n")
            append("data: {\"text\":\"world\"}\n\n")
            append("event: done\n")
            append("data: {\"content\":\"Hello world\"}\n\n")
        }
        val events = SseParser.parseAll(stream)
        assertEquals(4, events.size)
        assertEquals("start", events[0].event)
        assertEquals("delta", events[1].event)
        assertEquals("{\"text\":\"Hello \"}", events[1].data)
        assertEquals("delta", events[2].event)
        assertEquals("done", events[3].event)
        assertEquals("{\"content\":\"Hello world\"}", events[3].data)
    }

    @Test
    fun joinsMultilineDataAndResetsEventType() {
        val parser = SseParser()
        assertNull(parser.feedLine("event: error"))
        assertNull(parser.feedLine("data: line1"))
        assertNull(parser.feedLine("data: line2"))
        val first = parser.feedLine("")
        assertEquals("error", first?.event)
        assertEquals("line1\nline2", first?.data)

        assertNull(parser.feedLine("data: plain"))
        val second = parser.flush()
        assertEquals("message", second?.event)
        assertEquals("plain", second?.data)
    }
}
