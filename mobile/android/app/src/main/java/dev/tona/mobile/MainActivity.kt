// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.os.Bundle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.biometric.BiometricPrompt
import androidx.compose.material3.windowsizeclass.ExperimentalMaterial3WindowSizeClassApi
import androidx.compose.material3.windowsizeclass.calculateWindowSizeClass
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import dev.tona.mobile.data.BiometricPolicy
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.ui.TonaAppRoot
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.filterNot
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {
    private val viewModel: TonaAppViewModel by viewModels()

    @OptIn(ExperimentalMaterial3WindowSizeClassApi::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        BiometricPolicy.applyWindowSecurity(this, TonaAppGraph.get(applicationContext).sessionStore.isBiometricEnabled())
        lifecycleScope.launch {
            viewModel.state
                .filterNot { it.isInitializing }
                .map { it.biometricEnabled }
                .distinctUntilChanged()
                .collect { enabled -> BiometricPolicy.applyWindowSecurity(this@MainActivity, enabled) }
        }
        setContent {
            val sizeClass = calculateWindowSizeClass(this)
            TonaAppRoot(
                viewModel = viewModel,
                widthSizeClass = sizeClass.widthSizeClass,
                onRequestBiometricUnlock = ::promptBiometricUnlock,
            )
        }
    }

    override fun onStop() {
        super.onStop()
        viewModel.flushPendingWrites()
        // Re-lock when leaving the foreground, but never across configuration changes
        // such as rotation, foldable resize, or live language switching (TONA-2026-12-A2-007).
        if (!isChangingConfigurations) {
            viewModel.lockIfBiometricEnabled()
        }
    }

    private fun promptBiometricUnlock() {
        val status = BiometricPolicy.checkAvailability(this)
        val deviceSecure = BiometricPolicy.isDeviceSecured(this)
        if (BiometricPolicy.shouldAutoUnlock(status, deviceSecure)) {
            viewModel.unlockBiometric()
            return
        }
        if (!BiometricPolicy.canPrompt(status)) {
            viewModel.setBiometricError(getString(R.string.biometric_unavailable_error))
            return
        }
        val prompt = BiometricPrompt(
            this,
            ContextCompat.getMainExecutor(this),
            object : BiometricPrompt.AuthenticationCallback() {
                override fun onAuthenticationSucceeded(result: BiometricPrompt.AuthenticationResult) {
                    viewModel.unlockBiometric()
                }

                override fun onAuthenticationError(errorCode: Int, errString: CharSequence) {
                    viewModel.setBiometricError(errString.toString())
                }
            },
        )
        val info = BiometricPrompt.PromptInfo.Builder()
            .setTitle(getString(R.string.biometric_unlock))
            .setSubtitle(getString(R.string.biometric_prompt_subtitle))
            .setAllowedAuthenticators(BiometricPolicy.allowedAuthenticators())
            .build()
        prompt.authenticate(info)
    }
}
