// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import java.security.SecureRandom
import java.util.Locale

/**
 * RFC 9562 UUIDv7 generator for offline entity IDs and idempotent sync operation keys (`op_id`).
 *
 * Uses a 48-bit Unix epoch millisecond timestamp with a monotonic 12-bit sub-millisecond counter
 * so IDs generated within the same millisecond remain strictly time-ordered.
 */
object UuidV7 {
    private val random = SecureRandom()
    private val lock = Any()
    private var lastTimestampMs: Long = -1L
    private var sequence: Int = 0

    fun generate(nowMs: Long = System.currentTimeMillis()): String {
        val ts: Long
        val randA: Int
        synchronized(lock) {
            if (nowMs > lastTimestampMs) {
                lastTimestampMs = nowMs
                sequence = random.nextInt(0x1000)
            } else {
                sequence = (sequence + 1) and 0x0FFF
                if (sequence == 0) {
                    lastTimestampMs += 1L
                }
            }
            ts = lastTimestampMs
            randA = sequence
        }

        val randB = ByteArray(8)
        random.nextBytes(randB)
        val msb = ((ts and 0x0000_FFFF_FFFF_FFFFL) shl 16) or
            (0x7000L) or
            (randA.toLong() and 0x0FFFL)

        var lsb = 0L
        for (i in 0 until 8) {
            lsb = (lsb shl 8) or (randB[i].toLong() and 0xFFL)
        }
        // RFC 9562 variant: top two bits set to 10.
        lsb = (lsb and 0x3FFF_FFFF_FFFF_FFFFL) or Long.MIN_VALUE

        return formatUuid(msb, lsb)
    }

    private fun formatUuid(msb: Long, lsb: Long): String {
        val p1 = (msb ushr 32) and 0xFFFF_FFFFL
        val p2 = (msb ushr 16) and 0xFFFFL
        val p3 = msb and 0xFFFFL
        val p4 = (lsb ushr 48) and 0xFFFFL
        val p5 = lsb and 0x0000_FFFF_FFFF_FFFFL
        return String.format(Locale.US, "%08x-%04x-%04x-%04x-%012x", p1, p2, p3, p4, p5)
    }
}
