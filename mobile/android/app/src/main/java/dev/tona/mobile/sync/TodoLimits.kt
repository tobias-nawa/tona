// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import dev.tona.mobile.data.TodoItem

/**
 * Client-side mirror of the server's todo input caps (`app/internal/todos`). The server rejects a
 * longer value and the client then resets its cache, so input is checked before it is queued.
 * Lengths count Unicode code points after whitespace is collapsed, like the server's `cleanSpaces`.
 */
internal object TodoLimits {
    enum class Violation { TITLE, LIST_NAME, SUBTASKS, SUBTASK_TEXT }

    private val spaces = Regex("\\s+")

    fun collapse(text: String): String = text.trim().replace(spaces, " ")

    fun length(text: String): Int = collapse(text).let { it.codePointCount(0, it.length) }

    /** Truncates raw typed input to [max] code points so a text field never holds an unsendable value. */
    fun capInput(text: String, max: Int): String {
        if (text.codePointCount(0, text.length) <= max) return text
        return text.substring(0, text.offsetByCodePoints(0, max))
    }

    fun violation(title: String?, listName: String?, stepTexts: List<String>?): Violation? = when {
        title != null && length(title) > SyncMutations.MAX_TODO_TITLE -> Violation.TITLE
        listName != null && length(listName) > SyncMutations.MAX_TODO_LIST_NAME -> Violation.LIST_NAME
        stepTexts != null && stepTexts.count { collapse(it).isNotEmpty() } > SyncMutations.MAX_TODO_SUBTASKS -> Violation.SUBTASKS
        stepTexts != null && stepTexts.any { length(it) > SyncMutations.MAX_TODO_SUBTASK_TEXT } -> Violation.SUBTASK_TEXT
        else -> null
    }

    /** Violation of the todo that results from applying [patch] to [existing] (or null when it fits). */
    fun violation(existing: TodoItem?, patch: TodoFieldPatch): Violation? {
        val steps = (patch.steps ?: existing?.steps.orEmpty()).map { it.text }.toMutableList()
        patch.appendStepText?.let { steps.add(it) }
        return violation(patch.title, patch.listName, steps)
    }
}
