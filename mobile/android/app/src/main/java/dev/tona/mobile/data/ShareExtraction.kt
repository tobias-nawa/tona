// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

/** Why a shared item was left out of the upload batch. */
internal enum class ShareSkipReason { COUNT_CAP, SIZE_CAP, UNREADABLE }

/** Counts of shared items that were not spooled, per reason, so the UI can say so instead of dropping them silently. */
internal data class ShareSkipSummary(
    val countCap: Int = 0,
    val sizeCap: Int = 0,
    val unreadable: Int = 0,
) {
    val total: Int get() = countCap + sizeCap + unreadable

    fun plus(reason: ShareSkipReason, count: Int = 1): ShareSkipSummary = when (reason) {
        ShareSkipReason.COUNT_CAP -> copy(countCap = countCap + count)
        ShareSkipReason.SIZE_CAP -> copy(sizeCap = sizeCap + count)
        ShareSkipReason.UNREADABLE -> copy(unreadable = unreadable + count)
    }

    companion object {
        val NONE = ShareSkipSummary()
    }
}

internal data class ShareExtraction(
    val items: List<PendingShareItem>,
    val skipped: ShareSkipSummary = ShareSkipSummary.NONE,
)
