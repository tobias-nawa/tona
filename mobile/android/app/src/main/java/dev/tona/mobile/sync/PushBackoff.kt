// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

/**
 * Exponential pause between push attempts after the server answers `retry` (a transient host failure)
 * or a status this client does not know. Ops keep their `op_id`, so a later attempt stays idempotent.
 */
internal class PushBackoff {
    @Volatile private var failures = 0
    @Volatile private var untilMs = 0L

    fun blocked(nowMs: Long): Boolean = nowMs < untilMs

    fun onRetry(nowMs: Long) {
        failures = (failures + 1).coerceAtMost(MAX_DOUBLINGS + 1)
        untilMs = nowMs + (BASE_DELAY_MS shl (failures - 1).coerceAtMost(MAX_DOUBLINGS))
    }

    fun reset() {
        failures = 0
        untilMs = 0L
    }

    internal companion object {
        // 5 s doubling to a 160 s cap keeps a struggling host from being hammered by every sync trigger.
        const val BASE_DELAY_MS = 5_000L
        const val MAX_DOUBLINGS = 5
    }
}
