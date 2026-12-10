// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import kotlinx.coroutines.CancellationException

/**
 * Runs [block] and wraps non-cancellation exceptions in [Result.failure], while always
 * propagating [CancellationException] so structured concurrency is never swallowed.
 */
internal inline fun <T> suspendRunCatching(block: () -> T): Result<T> =
    try {
        Result.success(block())
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        Result.failure(e)
    }
