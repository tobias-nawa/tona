// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.testutil

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.robolectric.shadows.ShadowLooper

/**
 * Runs suspend engine work on Dispatchers.IO while keeping the Robolectric main looper moving, with a deadline.
 *
 * A plain runBlocking on the test thread (which is the main thread) can deadlock: the view model's coroutines resume on
 * the paused main looper while they hold the engine's state mutex, and that looper only runs when the test idles it.
 * Under CPU pressure the interleaving that hangs becomes likely. Throws when the work does not finish in time.
 */
fun <T> runOffMain(timeoutMs: Long = 30_000L, block: suspend () -> T): T {
    val work = CoroutineScope(Dispatchers.IO).async { block() }
    val deadline = System.nanoTime() + timeoutMs * 1_000_000L
    while (!work.isCompleted) {
        ShadowLooper.idleMainLooper()
        if (System.nanoTime() > deadline) {
            work.cancel()
            error("Engine work did not finish within $timeoutMs ms")
        }
        Thread.sleep(5L)
    }
    // Already completed, so this returns at once and rethrows the work's exception.
    return runBlocking { work.await() }
}
