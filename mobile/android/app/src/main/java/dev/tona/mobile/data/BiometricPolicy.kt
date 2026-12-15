// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.app.Activity
import android.app.KeyguardManager
import android.content.Context
import android.os.Build
import android.view.WindowManager
import androidx.biometric.BiometricManager

/**
 * Fail-closed biometric availability and window-privacy policy (TONA-2026-12-A2-007).
 *
 * Auto-unlocks when no credential or biometric is enrolled (or when no biometric hardware exists
 * on an unsecured device), while transient hardware errors on secured devices remain locked.
 */
object BiometricPolicy {
    const val AUTHENTICATORS: Int =
        BiometricManager.Authenticators.BIOMETRIC_STRONG or
            BiometricManager.Authenticators.BIOMETRIC_WEAK or
            BiometricManager.Authenticators.DEVICE_CREDENTIAL

    private const val LEGACY_AUTHENTICATORS: Int =
        BiometricManager.Authenticators.BIOMETRIC_WEAK or
            BiometricManager.Authenticators.DEVICE_CREDENTIAL

    @Volatile
    internal var availabilityCheckOverrideForTest: ((Context) -> Int)? = null

    fun allowedAuthenticators(sdkInt: Int = Build.VERSION.SDK_INT): Int =
        if (sdkInt >= Build.VERSION_CODES.R) AUTHENTICATORS else LEGACY_AUTHENTICATORS

    fun checkAvailability(context: Context): Int {
        availabilityCheckOverrideForTest?.let { return it(context) }
        return BiometricManager.from(context).canAuthenticate(allowedAuthenticators())
    }

    fun isDeviceSecured(context: Context): Boolean =
        runCatching { context.getSystemService(KeyguardManager::class.java)?.isDeviceSecure == true }.getOrDefault(false)

    fun canPrompt(canAuthenticateStatus: Int): Boolean =
        canAuthenticateStatus == BiometricManager.BIOMETRIC_SUCCESS

    fun shouldAutoUnlock(canAuthenticateStatus: Int): Boolean =
        canAuthenticateStatus == BiometricManager.BIOMETRIC_ERROR_NONE_ENROLLED

    fun shouldAutoUnlock(canAuthenticateStatus: Int, deviceSecure: Boolean): Boolean = when (canAuthenticateStatus) {
        BiometricManager.BIOMETRIC_ERROR_NONE_ENROLLED -> true
        BiometricManager.BIOMETRIC_ERROR_NO_HARDWARE,
        BiometricManager.BIOMETRIC_ERROR_UNSUPPORTED -> !deviceSecure
        else -> false
    }

    fun applyWindowSecurity(activity: Activity, secure: Boolean) {
        val window = activity.window ?: return
        if (secure) {
            window.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_SECURE)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            runCatching { activity.setRecentsScreenshotEnabled(!secure) }
        }
    }
}
