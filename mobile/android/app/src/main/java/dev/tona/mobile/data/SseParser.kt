// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import dev.tona.mobile.R
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

data class SseEvent(
    val event: String,
    val data: String,
)

/** A line or an event frame grew past its cap; the stream is cut so a bad peer cannot exhaust memory. */
class SseOverflowException(message: String) : Exception(message)

class SseParser {
    private var currentEvent: String = "message"
    private val dataLines = mutableListOf<String>()
    private var dataChars = 0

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
            "data" -> {
                dataChars += value.length + 1
                if (dataChars > MAX_FRAME_CHARS) throw SseOverflowException("SSE frame exceeds $MAX_FRAME_CHARS characters")
                dataLines.add(value)
            }
        }
        return null
    }

    fun flush(): SseEvent? {
        dataChars = 0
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
        /** Cap for one line and for the data of one frame (characters; 1 Mi chars is far above any chat delta). */
        const val MAX_LINE_CHARS = 1024 * 1024
        const val MAX_FRAME_CHARS = 1024 * 1024

        /** Reads lines like [java.io.BufferedReader.readLine] but throws [SseOverflowException] past [maxChars]. */
        fun readBoundedLines(reader: java.io.Reader, maxChars: Int = MAX_LINE_CHARS, onLine: (String) -> Unit) {
            val buf = CharArray(8192)
            val line = StringBuilder()
            var sawCr = false
            while (true) {
                val n = reader.read(buf)
                if (n < 0) break
                for (i in 0 until n) {
                    val ch = buf[i]
                    if (sawCr) {
                        sawCr = false
                        if (ch == '\n') continue
                    }
                    if (ch == '\n' || ch == '\r') {
                        onLine(line.toString())
                        line.setLength(0)
                        sawCr = ch == '\r'
                    } else {
                        if (line.length >= maxChars) throw SseOverflowException("SSE line exceeds $maxChars characters")
                        line.append(ch)
                    }
                }
            }
            if (line.isNotEmpty()) onLine(line.toString())
        }

        /** Feeds [reader] through a parser with bounded lines and frames and passes each event to [onEvent]. */
        fun pump(reader: java.io.Reader, onEvent: (SseEvent) -> Unit) {
            val parser = SseParser()
            readBoundedLines(reader) { line -> parser.feedLine(line)?.let(onEvent) }
            parser.flush()?.let(onEvent)
        }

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

/**
 * Accumulates SSE chat deltas and throttles UI snapshot callbacks to ~30 fps (~33 ms)
 * so high-throughput streams (100-500 tok/s) avoid O(N^2) string copies and UI churn.
 */
internal class SseDeltaAccumulator(
    private val onDelta: (String) -> Unit,
    private val onDropped: () -> Unit = {},
    private val throttleNs: Long = DEFAULT_THROTTLE_NS,
    private val nanoClock: () -> Long = { System.nanoTime() },
    private val stringProvider: (Int) -> String = { "" },
) {
    private val fullText = StringBuilder()
    private var lastEmitNs = 0L
    private var dirty = false
    var localScopeDropped: Boolean = false
        private set

    fun accept(ev: SseEvent) {
        val obj = TonaJsonMappers.parseObject(ev.data)
        when (ev.event) {
            "start" -> if (isLocalScope(obj)) dropLocalScope()
            "delta" -> handleDelta(obj)
            "done" -> handleDone(obj)
            "error", "context_too_long" -> {
                val explicit = (obj["message"] as? JsonPrimitive)?.contentOrNull?.takeIf(String::isNotBlank)
                if (explicit != null) {
                    throw TonaApiException(500, explicit)
                }
                throw localizedApiError(500, R.string.error_stream_interrupted, stringProvider)
            }
        }
    }

    private fun handleDelta(obj: JsonObject) {
        if (isLocalScope(obj)) {
            dropLocalScope()
            return
        }
        if (localScopeDropped) return
        val chunk = (obj["text"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        if (chunk.isEmpty()) return
        fullText.append(chunk)
        val now = nanoClock()
        if (lastEmitNs == 0L || now - lastEmitNs >= throttleNs) {
            lastEmitNs = now
            dirty = false
            onDelta(fullText.toString())
        } else {
            dirty = true
        }
    }

    private fun handleDone(obj: JsonObject) {
        if (isLocalScope(obj)) {
            dropLocalScope()
            return
        }
        if (localScopeDropped) return
        val finalContent = (obj["content"] as? JsonPrimitive)?.contentOrNull.orEmpty()
        if (finalContent.isNotEmpty()) {
            fullText.clear()
            fullText.append(finalContent)
            lastEmitNs = nanoClock()
            dirty = false
            onDelta(finalContent)
        }
    }

    private fun dropLocalScope() {
        onDropped()
        // Text already shown must be cleared in the UI too, otherwise it stays in the streaming bubble.
        val hadEmitted = lastEmitNs != 0L || fullText.isNotEmpty()
        localScopeDropped = true
        fullText.clear()
        dirty = false
        if (hadEmitted) onDelta("")
    }

    fun finish(): String {
        if (localScopeDropped) {
            fullText.clear()
            dirty = false
            return ""
        }
        val result = fullText.toString()
        if (dirty) {
            dirty = false
            onDelta(result)
        }
        return result
    }

    companion object {
        const val DEFAULT_THROTTLE_NS = 33_000_000L
    }
}
