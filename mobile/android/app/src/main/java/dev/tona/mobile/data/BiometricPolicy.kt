// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.biometric.BiometricManager

/**
 * Fail-closed biometric availability policy (TONA-2026-12-A2-007).
 *
 * Only auto-unlocks when no device credential or biometric is enrolled; transient hardware errors
 * (e.g. `BIOMETRIC_ERROR_HW_UNAVAILABLE`) remain locked.
 */
object BiometricPolicy {
    const val AUTHENTICATORS: Int =
        BiometricManager.Authenticators.BIOMETRIC_STRONG or
            BiometricManager.Authenticators.BIOMETRIC_WEAK or
            BiometricManager.Authenticators.DEVICE_CREDENTIAL

    fun canPrompt(canAuthenticateStatus: Int): Boolean =
        canAuthenticateStatus == BiometricManager.BIOMETRIC_SUCCESS

    fun shouldAutoUnlock(canAuthenticateStatus: Int): Boolean =
        canAuthenticateStatus == BiometricManager.BIOMETRIC_ERROR_NONE_ENROLLED
}
