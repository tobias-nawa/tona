// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

/**
 * Base-62 (`0-9A-Za-z`) lexicographical fractional indexing matching the Go backend and iOS client.
 *
 * Keys are ordered by standard ASCII/UTF-8 codepoint comparison and never end with `'0'`,
 * ensuring there is always space before, between, and after any pair of keys.
 */
object FractionalIndex {
    const val ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    private const val BASE = 62
    private const val MID_CHAR = 'V' // ALPHABET[31]

    private val CHAR_TO_INDEX: IntArray = IntArray(128) { -1 }.apply {
        ALPHABET.forEachIndexed { idx, ch -> this[ch.code] = idx }
    }

    /**
     * Returns a base-62 key strictly between [prev] and [next] in lexicographical order.
     * Pass `null` or `""` for an open lower or upper bound.
     */
    fun between(prev: String?, next: String?): String {
        val lo = prev.orEmpty()
        val hi = next.orEmpty()
        validateKey(lo, "prev")
        validateKey(hi, "next")
        if (lo.isNotEmpty() && hi.isNotEmpty() && lo >= hi) {
            throw IllegalArgumentException("prev ('$lo') must be strictly less than next ('$hi')")
        }
        if (hi.isNotEmpty() && hi.all { it == '0' }) {
            throw IllegalArgumentException("next ('$hi') cannot be the zero floor")
        }
        if (lo.isEmpty() && hi.isEmpty()) {
            return MID_CHAR.toString()
        }

        val out = StringBuilder()
        var i = 0
        while (true) {
            val a = if (i < lo.length) digitAt(lo, i) else 0
            val b = if (i < hi.length) digitAt(hi, i) else BASE
            if (a == b) {
                out.append(ALPHABET[a])
                i++
                continue
            }
            if (b - a > 1) {
                out.append(ALPHABET[(a + b) / 2])
                return out.toString()
            }
            // b - a == 1: keep digit `a` and bisect the remaining suffix of `lo` against BASE.
            out.append(ALPHABET[a])
            var j = i + 1
            while (true) {
                val c = if (j < lo.length) digitAt(lo, j) else 0
                if (c < BASE - 1) {
                    out.append(ALPHABET[(c + BASE) / 2])
                    return out.toString()
                }
                out.append(ALPHABET[BASE - 1])
                j++
            }
        }
    }

    /**
     * Generates [count] evenly spaced base-62 keys in strictly increasing lexicographical order.
     */
    fun initial(count: Int): List<String> {
        require(count >= 0) { "count must be non-negative" }
        if (count == 0) return emptyList()
        if (count < BASE - 1) {
            // Evenly space single-character keys in 1..61 (never '0').
            val step = BASE.toDouble() / (count + 1)
            return List(count) { idx ->
                val slot = ((idx + 1) * step).toInt().coerceIn(1, BASE - 1)
                ALPHABET[slot].toString()
            }
        }
        val keys = ArrayList<String>(count)
        var last: String? = null
        repeat(count) {
            val nextKey = between(last, null)
            keys.add(nextKey)
            last = nextKey
        }
        return keys
    }

    fun isValidKey(key: String): Boolean {
        if (key.isEmpty() || key.last() == '0') return false
        return key.all { ch -> ch.code < 128 && CHAR_TO_INDEX[ch.code] >= 0 }
    }

    private fun validateKey(key: String, label: String) {
        if (key.isEmpty()) return
        for (ch in key) {
            if (ch.code >= 128 || CHAR_TO_INDEX[ch.code] < 0) {
                throw IllegalArgumentException("Invalid base-62 character '$ch' in $label key '$key'")
            }
        }
    }

    private fun digitAt(key: String, index: Int): Int = CHAR_TO_INDEX[key[index].code]
}
