// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import dev.tona.mobile.R
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicReference

/**
 * Coordinates session bootstrap, LAN server discovery, pairing, biometric lock, user preferences,
 * offline demo seeding, and sign-out for [TonaAppViewModel].
 */
internal class AuthCoordinator(
    private val host: SessionHost,
    private val store: SessionStore,
    private val syncEngine: SyncEngine,
    private val enableNsdDiscovery: Boolean,
    private val discoverServers: () -> Flow<List<DiscoveredServer>>,
    private val applyLocale: (AppLanguage) -> Unit = { language ->
        runCatching { AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(language.tag)) }
    },
) {
    private var bootstrapJob: Job? = null
    private var discoveryJob: Job? = null
    private var pairJob: Job? = null
    private val pendingOnConnected = AtomicReference<(() -> Unit)?>(null)

    init {
        host.registerSessionReset {
            bootstrapJob = null
            pairJob = null
            pendingOnConnected.set(null)
        }
    }

    fun startBootstrap(onConnected: () -> Unit) {
        bootstrapJob = host.launchSession { initializeFromDisk(onConnected) }
    }

    private suspend fun initializeFromDisk(onConnected: () -> Unit) {
        val bootstrap = store.loadBootstrapAsync()
        syncEngine.ensureLoaded()
        host.state.value = TonaStateReducers.buildInitialUiState(
            bootstrap,
            syncEngine,
            host.str(R.string.keystore_error_notice),
        )
        val saved = bootstrap.session
        if (saved != null) {
            val live = TonaRemoteActions.buildClient(
                saved,
                store,
                host.state,
                syncEngine,
                onRevoked = ::handleAuthRevoked,
                stringProvider = host::str,
            )
            host.client = live
            syncEngine.attachTransport(live)
            if (host.state.value.isLocked) {
                pendingOnConnected.set(onConnected)
            } else {
                pendingOnConnected.set(null)
                onConnected()
            }
        } else if (enableNsdDiscovery) {
            startDiscovery()
        }
    }

    fun observeRevocations() {
        host.scope.launch {
            store.authRevokedEvents.collect {
                handleAuthRevoked()
            }
        }
    }

    private fun handleAuthRevoked() {
        host.client = null
        host.cancelSessionJobs()
        syncEngine.attachTransport(null)
        syncEngine.setOfflineOverride(null)
        host.state.update {
            TonaStateReducers.clearWorkspaceFields(it).copy(
                isInitializing = false,
                showOnboarding = true,
                offlineDemo = false,
                authRevoked = true,
            )
        }
        if (enableNsdDiscovery) startDiscovery()
    }

    fun startDiscovery() {
        discoveryJob?.cancel()
        discoveryJob = host.scope.launch {
            discoverServers().collect { found ->
                host.state.update { it.copy(discoveredServers = found) }
            }
        }
    }

    fun stopDiscovery() {
        discoveryJob?.cancel()
        discoveryJob = null
    }

    fun isDiscoveryActive(): Boolean = discoveryJob?.isActive == true

    fun unlockBiometric() {
        host.state.update { it.copy(isLocked = false, biometricError = null) }
        pendingOnConnected.getAndSet(null)?.invoke()
    }

    fun setBiometricError(message: String) = host.state.update { it.copy(biometricError = message) }

    fun lockIfBiometricEnabled() {
        val cur = host.state.value
        if (cur.biometricEnabled && !cur.showOnboarding) {
            host.state.update { it.copy(isLocked = true) }
        }
    }

    fun setLanguage(language: AppLanguage) {
        host.state.update { it.copy(language = language) }
        host.scope.launch { store.saveLanguageAsync(language) }
        applyLocale(language)
    }

    fun setThemeMode(mode: AppThemeMode) {
        host.state.update { it.copy(themeMode = mode) }
        host.scope.launch { store.saveThemeAsync(mode) }
    }

    fun setBiometricEnabled(enabled: Boolean) {
        host.state.update { it.copy(biometricEnabled = enabled) }
        host.scope.launch { store.setBiometricEnabledAsync(enabled) }
    }

    fun attachClientForTest(testClient: TonaClient?) {
        host.client = testClient
        syncEngine.attachTransport(testClient)
    }

    fun enterOfflineDemo() {
        host.cancelSessionJobs()
        stopDiscovery()
        host.client = null
        syncEngine.attachTransport(null)
        syncEngine.setOfflineOverride(null)
        loadSeededWorkspace(
            offlineDemo = true,
            server = ServerProfile(host.str(R.string.connected_demo), "", "", "Demo"),
            transport = null,
            resetBeforeSeed = true,
        )
    }

    fun enterPairedWorkspaceForTest(serverName: String, transport: SyncTransport) {
        bootstrapJob?.cancel()
        stopDiscovery()
        host.client = null
        loadSeededWorkspace(
            offlineDemo = false,
            server = ServerProfile(serverName, "http://192.168.1.50:8667", "192.168.1.50:8667", "LAN"),
            transport = transport,
            resetBeforeSeed = false,
        )
    }

    private fun loadSeededWorkspace(
        offlineDemo: Boolean,
        server: ServerProfile,
        transport: SyncTransport?,
        resetBeforeSeed: Boolean,
    ) {
        syncEngine.attachTransport(transport)
        val seeded = TonaStateReducers.applySeededWorkspace(
            host.state,
            syncEngine,
            offlineDemo,
            server,
        )
        host.launchSession {
            if (resetBeforeSeed) {
                store.clearSessionAsync()
                syncEngine.clearLocalWorkspace()
            }
            syncEngine.seedWorkspace(seeded.todos, seeded.notes, seeded.documents, seeded.chats)
        }
    }

    fun openOnboarding() {
        bootstrapJob?.cancel()
        host.state.update { it.copy(isInitializing = false, showOnboarding = true, errorMessage = null) }
        if (enableNsdDiscovery) startDiscovery()
    }

    fun pairWithUrl(rawUrl: String, displayName: String? = null, onPaired: () -> Unit) {
        val parsed = PairingUrl.parse(rawUrl, requireToken = false)
        if (parsed is PairingParseResult.Invalid) {
            val message = host.str(parsed.error.messageResId).ifBlank { parsed.reason }
            host.state.update { it.copy(errorMessage = message) }
            return
        }
        val info = (parsed as PairingParseResult.Valid).value
        bootstrapJob?.cancel()
        pairJob?.cancel()
        pairJob = host.launchSession {
            val config = TonaRemoteActions.PairingConfig(
                info = info,
                displayName = displayName,
                qrHint = host.str(R.string.qr_hint),
                keystoreNotice = host.str(R.string.keystore_error_notice),
                connectionFailed = host.str(R.string.connection_failed),
                pairedBannerOf = host.pairedBannerOf,
            )
            val paired = TonaRemoteActions.completePairing(
                config,
                store,
                syncEngine,
                host.state,
                stringProvider = host::str,
                onRevoked = ::handleAuthRevoked,
            )
            if (paired != null) {
                stopDiscovery()
                host.client = paired
                onPaired()
            }
        }
    }

    fun signOut(revokeAll: Boolean = false) {
        val activeClient = host.client
        host.cancelSessionJobs()
        host.client = null
        syncEngine.attachTransport(null)
        syncEngine.setOfflineOverride(null)
        val banner = host.str(if (revokeAll) R.string.signed_out_all_banner else R.string.signed_out_banner)
        host.scope.launch {
            TonaRemoteActions.clearLocalSignOutState(syncEngine, store, host.state, banner)
            if (enableNsdDiscovery) startDiscovery()
            if (activeClient != null) {
                host.scope.launch {
                    TonaRemoteActions.revokeRemoteBestEffort(activeClient, revokeAll)
                }
            }
        }
    }
}
