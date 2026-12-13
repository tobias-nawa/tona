// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import java.math.BigDecimal
import java.math.RoundingMode

object FormulaEvaluator {
    const val MAX_EXPRESSION_LENGTH = 512
    const val MAX_DEPTH = 32

    private val ALLOWED = Regex("^[0-9+\\-*/().\\s]+$")
    private val TOKEN = Regex("\\d+(?:\\.\\d+)?|[+\\-*/()]")

    fun evaluate(raw: String): String? {
        val cleaned = raw
            .replace(',', '.')
            .replace('\u00D7', '*')
            .replace('\u00F7', '/')
            .trim()
        if (cleaned.isEmpty() || cleaned.length > MAX_EXPRESSION_LENGTH || !ALLOWED.matches(cleaned)) return null
        val tokens = TOKEN.findAll(cleaned).map { it.value }.toList()
        if (tokens.isEmpty()) return null
        val parser = ExprParser(tokens)
        val result = parser.parseExpr()
        if (!parser.isAtEnd() || !result.isFinite()) return null
        return formatResult(result)
    }

    private fun formatResult(value: Double): String {
        val normalized = if (value == -0.0) 0.0 else value
        val bd = BigDecimal.valueOf(normalized)
            .setScale(4, RoundingMode.HALF_UP)
            .stripTrailingZeros()
        return bd.toPlainString()
    }

    private class ExprParser(private val tokens: List<String>) {
        private var idx = 0
        private var depth = 0

        fun isAtEnd(): Boolean = idx == tokens.size

        private inline fun withDepth(block: () -> Double): Double {
            if (depth >= MAX_DEPTH) return Double.NaN
            depth++
            return try {
                block()
            } finally {
                depth--
            }
        }

        fun parseExpr(): Double {
            var left = parseTerm()
            while (idx < tokens.size && (tokens[idx] == "+" || tokens[idx] == "-")) {
                val op = tokens[idx++]
                val right = parseTerm()
                left = if (op == "+") left + right else left - right
            }
            return left
        }

        private fun parseTerm(): Double {
            var left = parseFactor()
            while (idx < tokens.size && (tokens[idx] == "*" || tokens[idx] == "/")) {
                val op = tokens[idx++]
                val right = parseFactor()
                left = if (op == "*") left * right else left / right
            }
            return left
        }

        private fun parseFactor(): Double {
            if (idx >= tokens.size) return Double.NaN
            return when (tokens[idx]) {
                "-" -> withDepth {
                    idx++
                    -parseFactor()
                }
                "+" -> withDepth {
                    idx++
                    parseFactor()
                }
                "(" -> parseParen()
                else -> tokens[idx++].toDoubleOrNull() ?: Double.NaN
            }
        }

        private fun parseParen(): Double = withDepth {
            idx++
            val value = parseExpr()
            if (idx >= tokens.size || tokens[idx] != ")") return@withDepth Double.NaN
            idx++
            value
        }
    }
}
