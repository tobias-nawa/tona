// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Every place that rewrites or filters the outbox can silently drop queued user text. New sites must
 * be added here on purpose so a reviewer sees them.
 */
class OutboxWriteSitesTest {
    private val assign = Regex("""\boutbox = ([\w.]+(?: \+ \w+)?)""")
    private val filter = Regex("""\b\w*[oO]utbox\.(filterNot|removeAll|removeIf|minus)\b""")

    private fun mainSources(): List<File> {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null) {
            val root = File(dir, "src/main/java/dev/tona/mobile")
            if (root.isDirectory) return root.walkTopDown().filter { it.extension == "kt" }.toList()
            dir = dir.parentFile
        }
        error("main sources not found")
    }

    private fun scan(rx: Regex): List<String> = mainSources().flatMap { f ->
        f.readLines().filterNot { it.trimStart().startsWith("//") || it.trimStart().startsWith("*") }
            .flatMap { line -> rx.findAll(line).map { "${f.name}: ${it.value}" }.toList() }
    }.sorted()

    @Test
    fun outboxAssignmentsAreTheReviewedOnes() {
        val expected = listOf(
            "SyncEngine.kt: outbox = emptyList",
            "SyncMerge.kt: outbox = cur.outbox.filterNot",
            "SyncMutations.kt: outbox = SyncMerge.dropLocalScopeOutboxOps",
            "SyncMutations.kt: outbox = cur.outbox + op",
            "SyncMutations.kt: outbox = cur.outbox + op",
            "SyncMutations.kt: outbox = cur.outbox + op",
            "SyncMutations.kt: outbox = cur.outbox + op",
            "SyncMutations.kt: outbox = cur.outbox + ops",
            "SyncMutations.kt: outbox = cur.outbox.map",
            "SyncMutations.kt: outbox = coalesceNoteSaveOp",
            "SyncMutations.kt: outbox = outbox",
            "SyncMutations.kt: outbox = outbox",
            "SyncPushReconcile.kt: outbox = nextOutbox",
            "SyncPushReconcile.kt: outbox = rebasedOutbox",
        ).sorted()
        assertEquals(expected, scan(assign))
    }

    @Test
    fun outboxFiltersAreTheReviewedOnes() {
        val expected = listOf(
            "SyncMerge.kt: outbox.filterNot",
            "SyncMerge.kt: outbox.filterNot",
            "SyncPushReconcile.kt: outbox.filterNot",
            "SyncPushReconcile.kt: outbox.filterNot",
        ).sorted()
        assertEquals(expected, scan(filter))
    }
}
