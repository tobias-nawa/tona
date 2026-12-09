// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

data class SseEvent(
    val event: String,
    val data: String,
)

class SseParser {
    private var currentEvent: String = "message"
    private val dataLines = mutableListOf<String>()

    fun feedLine(rawLine: String): SseEvent? {
        val line = rawLine.trimEnd('\r')
        if (line.isEmpty()) {
            return flush()
        }
        if (line.startsWith(':')) {
            return null
        }
        val colon = line.indexOf(':')
        val field = if (colon >= 0) line.substring(0, colon) else line
        val rawValue = if (colon >= 0) line.substring(colon + 1) else ""
        val value = if (rawValue.startsWith(' ')) rawValue.substring(1) else rawValue
        when (field) {
            "event" -> currentEvent = value.ifEmpty { "message" }
            "data" -> dataLines.add(value)
        }
        return null
    }

    fun flush(): SseEvent? {
        if (dataLines.isEmpty()) {
            currentEvent = "message"
            return null
        }
        val emitted = SseEvent(
            event = currentEvent,
            data = dataLines.joinToString("\n"),
        )
        currentEvent = "message"
        dataLines.clear()
        return emitted
    }

    companion object {
        fun parseAll(payload: String): List<SseEvent> {
            val parser = SseParser()
            val out = mutableListOf<SseEvent>()
            for (line in payload.split('\n')) {
                parser.feedLine(line)?.let { out.add(it) }
            }
            parser.flush()?.let { out.add(it) }
            return out
        }
    }
}
