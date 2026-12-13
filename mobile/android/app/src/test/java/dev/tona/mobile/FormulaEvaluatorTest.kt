// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import dev.tona.mobile.data.FormulaEvaluator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class FormulaEvaluatorTest {
    @Test
    fun evaluatesPrecedenceAndParentheses() {
        assertEquals("14", FormulaEvaluator.evaluate("2 + 3 * 4"))
        assertEquals("20", FormulaEvaluator.evaluate("(2 + 3) * 4"))
        assertEquals("2915.5", FormulaEvaluator.evaluate("2450 * 1.19"))
        assertEquals("385.68", FormulaEvaluator.evaluate("612.40 - 226.72"))
    }

    @Test
    fun supportsCommaDecimalsUnarySignsAndUnicodeOperators() {
        assertEquals("1080", FormulaEvaluator.evaluate("4 × 270"))
        assertEquals("1420.0032", FormulaEvaluator.evaluate("1193,28 × 1,19"))
        assertEquals("-5", FormulaEvaluator.evaluate("-10 ÷ 2"))
        assertEquals("7.5", FormulaEvaluator.evaluate("15 / 2"))
    }

    @Test
    fun rejectsMalformedOrUnsafeExpressions() {
        assertNull(FormulaEvaluator.evaluate(""))
        assertNull(FormulaEvaluator.evaluate("1 / 0"))
        assertNull(FormulaEvaluator.evaluate("(2 + 3"))
        assertNull(FormulaEvaluator.evaluate("2 + foo"))
        assertNull(FormulaEvaluator.evaluate("Runtime.getRuntime()"))
    }

    @Test
    fun supportsLeadingAndTrailingDecimalPointsAndRejectsMalformedNumbers() {
        assertEquals("0.5", FormulaEvaluator.evaluate(".5"))
        assertEquals("0.5", FormulaEvaluator.evaluate(",5"))
        assertEquals("25", FormulaEvaluator.evaluate("100 * .25"))
        assertEquals("25", FormulaEvaluator.evaluate("100 * ,25"))
        assertEquals("1.5", FormulaEvaluator.evaluate("1 + .5"))
        assertEquals("1.5", FormulaEvaluator.evaluate("1. + .5"))
        assertNull(FormulaEvaluator.evaluate("."))
        assertNull(FormulaEvaluator.evaluate("1.2.3"))
        assertNull(FormulaEvaluator.evaluate("..5"))
    }

    @Test
    fun enforcesExpressionLengthAndRecursionDepthBounds() {
        val deepParens = "(".repeat(4_000) + "1" + ")".repeat(4_000)
        val deepUnary = "-".repeat(4_000) + "1"
        val tooLong = "1+".repeat(300) + "1"
        val overDepthParens = "(".repeat(33) + "1" + ")".repeat(33)
        val overDepthUnary = "-".repeat(33) + "1"
        val atDepthLimit = "(".repeat(32) + "1" + ")".repeat(32)

        assertNull(FormulaEvaluator.evaluate(deepParens))
        assertNull(FormulaEvaluator.evaluate(deepUnary))
        assertNull(FormulaEvaluator.evaluate(tooLong))
        assertNull(FormulaEvaluator.evaluate(overDepthParens))
        assertNull(FormulaEvaluator.evaluate(overDepthUnary))
        assertEquals("1", FormulaEvaluator.evaluate(atDepthLimit))
    }
}
