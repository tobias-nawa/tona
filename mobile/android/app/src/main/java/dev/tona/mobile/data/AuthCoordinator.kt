// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import dev.tona.mobile.R
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.sync.SyncTransport
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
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
    private var revokeAllJob: Job? = null
    private var pendingWipeJob: Job? = null
    private val storageMutex = Mutex()
    private val sessionTransitionGen = AtomicLong(0L)
    private val pairGeneration = AtomicLong(0L)
    private val switchingFromPairedSession = AtomicBoolean(false)
    private val pendingOnConnected = AtomicReference<(() -> Unit)?>(null)

    init {
        host.registerSessionReset {
            bootstrapJob = null
            pendingOnConnected.set(null)
        }
    }

    fun startBootstrap(onConnected: () -> Unit) {
        bootstrapJob = host.launchSession { initializeFromDisk(onConnected) }
    }

    private suspend fun initializeFromDisk(onConnected: () -> Unit) {
        val bootstrap = store.loadBootstrapAsync()
        store.updateCachedLanguage(bootstrap.language)
        if (host.state.value.language != bootstrap.language) {
            host.state.update { it.copy(language = bootstrap.language) }
        }
        if (currentActiveLocaleLanguage() != bootstrap.language) {
            applyLocale(bootstrap.language)
        }
        if (bootstrap.session == null && !bootstrap.hasUnreadablePersistedSession) {
            syncEngine.clearLocalWorkspace()
        } else {
            syncEngine.ensureLoaded()
        }
        host.state.value = TonaStateReducers.buildInitialUiState(
            bootstrap,
            syncEngine,
            host.str(R.string.keystore_error_notice),
        )
        val saved = bootstrap.session
        if (saved != null) {
            val live = TonaRemoteActions.buildClientForHost(
                session = saved,
                host = host,
                store = store,
                syncEngine = syncEngine,
                onRevoked = ::handleAuthRevoked,
            )
            host.replaceClient(live)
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
                val before = host.state.value
                val switchingLive = before.showOnboarding && switchingFromPairedSession.get()
                if ((before.showOnboarding && !switchingLive) || before.offlineDemo) return@collect
                val beforeGen = sessionTransitionGen.get()
                if (store.loadSessionAsync() != null) return@collect
                val after = host.state.value
                val stillSwitchingLive = after.showOnboarding && switchingFromPairedSession.get()
                if (
                    sessionTransitionGen.get() == beforeGen &&
                    (!after.showOnboarding || stillSwitchingLive) &&
                    !after.offlineDemo
                ) {
                    handleAuthRevoked()
                }
            }
        }
    }

    private fun handleAuthRevoked() {
        switchingFromPairedSession.set(false)
        sessionTransitionGen.incrementAndGet()
        pairGeneration.incrementAndGet()
        pairJob?.cancel()
        pairJob = null
        revokeAllJob?.cancel()
        revokeAllJob = null
        host.replaceClient(null)
        host.cancelSessionJobs()
        syncEngine.attachTransport(null)
        syncEngine.setOfflineOverride(null)
        val notice = host.str(R.string.auth_revoked_notice).ifBlank { null }
        host.state.update {
            TonaStateReducers.clearWorkspaceFields(it).copy(
                isInitializing = false,
                isBusy = false,
                isLocked = false,
                biometricError = null,
                showOnboarding = true,
                offlineDemo = false,
                authRevoked = true,
                errorMessage = notice,
                statusBanner = null,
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
        store.updateCachedLanguage(language)
        host.state.update { it.copy(language = language) }
        host.scope.launch { store.saveLanguageAsync(language) }
        applyLocale(language)
    }

    private fun currentActiveLocaleLanguage(): AppLanguage {
        val appLocales = runCatching { AppCompatDelegate.getApplicationLocales() }.getOrNull()
        val tag = if (appLocales != null && !appLocales.isEmpty) {
            appLocales.toLanguageTags()
        } else {
            Locale.getDefault().language
        }
        return AppLanguage.fromTag(tag)
    }

    fun setThemeMode(mode: AppThemeMode) {
        host.state.update { it.copy(themeMode = mode) }
        host.scope.launch { store.saveThemeAsync(mode) }
    }

    fun setBiometricEnabled(enabled: Boolean, canAuthenticateStatus: Int? = null): Boolean {
        if (enabled && canAuthenticateStatus != null && !BiometricPolicy.canPrompt(canAuthenticateStatus)) {
            val msg = host.str(R.string.biometric_unavailable_error).ifBlank { "Biometric authentication is unavailable." }
            host.state.update { it.copy(statusBanner = msg) }
            return false
        }
        host.state.update { it.copy(biometricEnabled = enabled) }
        host.scope.launch { store.setBiometricEnabledAsync(enabled) }
        return true
    }

    fun attachClientForTest(testClient: TonaClient?) {
        host.replaceClient(testClient)
        syncEngine.attachTransport(testClient)
    }

    fun enterOfflineDemo() {
        switchingFromPairedSession.set(false)
        val transitionGen = sessionTransitionGen.incrementAndGet()
        val wipeToAwait = pendingWipeJob
        pairGeneration.incrementAndGet()
        pairJob?.cancel()
        pairJob = null
        revokeAllJob?.cancel()
        revokeAllJob = null
        host.cancelSessionJobs()
        stopDiscovery()
        host.replaceClient(null)
        syncEngine.attachTransport(null)
        syncEngine.setOfflineOverride(null)
        loadSeededWorkspace(
            offlineDemo = true,
            server = ServerProfile(host.str(R.string.connected_demo), "", "", "Demo"),
            transport = null,
            resetBeforeSeed = true,
            transitionGen = transitionGen,
            wipeToAwait = wipeToAwait,
        )
    }

    fun enterPairedWorkspaceForTest(serverName: String, transport: SyncTransport) {
        val transitionGen = sessionTransitionGen.incrementAndGet()
        val wipeToAwait = pendingWipeJob
        bootstrapJob?.cancel()
        pairGeneration.incrementAndGet()
        pairJob?.cancel()
        pairJob = null
        stopDiscovery()
        host.replaceClient(null)
        loadSeededWorkspace(
            offlineDemo = false,
            server = ServerProfile(serverName, "http://192.168.1.50:8667", "192.168.1.50:8667", "LAN"),
            transport = transport,
            resetBeforeSeed = false,
            transitionGen = transitionGen,
            wipeToAwait = wipeToAwait,
        )
    }

    private fun loadSeededWorkspace(
        offlineDemo: Boolean,
        server: ServerProfile,
        transport: SyncTransport?,
        resetBeforeSeed: Boolean,
        transitionGen: Long,
        wipeToAwait: Job?,
    ) {
        syncEngine.attachTransport(transport)
        val seeded = TonaStateReducers.applySeededWorkspace(
            host.state,
            syncEngine,
            offlineDemo,
            server,
        )
        host.launchSession {
            wipeToAwait?.join()
            storageMutex.withLock {
                if (sessionTransitionGen.get() != transitionGen) return@withLock
                if (resetBeforeSeed) {
                    val stale = store.loadSessionAsync()
                    store.clearSessionAsync()
                    syncEngine.clearLocalWorkspace()
                    host.scope.launch { StaleSessionRevoker.revoke(stale) }
                }
                syncEngine.seedWorkspace(seeded.todos, seeded.notes, seeded.documents, seeded.chats)
            }
        }
    }

    fun openOnboarding() {
        bootstrapJob?.cancel()
        val prev = host.state.value
        switchingFromPairedSession.set(!prev.showOnboarding && !prev.offlineDemo && prev.server.baseUrl.isNotBlank())
        sessionTransitionGen.incrementAndGet()
        pairGeneration.incrementAndGet()
        pairJob?.cancel()
        pairJob = null
        revokeAllJob?.cancel()
        revokeAllJob = null
        host.cancelSessionJobs()
        host.replaceClient(null)
        syncEngine.attachTransport(null)
        host.state.update { it.copy(isInitializing = false, isBusy = false, showOnboarding = true, errorMessage = null) }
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
        val wipeToAwait = pendingWipeJob
        val transitionGen = sessionTransitionGen.incrementAndGet()
        val gen = pairGeneration.incrementAndGet()
        revokeAllJob?.cancel()
        revokeAllJob = null
        pairJob?.cancel()
        pairJob = host.scope.launch {
            val isActive = { pairGeneration.get() == gen && sessionTransitionGen.get() == transitionGen }
            val config = TonaRemoteActions.PairingConfig(
                info = info,
                displayName = displayName,
                qrHint = host.str(R.string.qr_hint),
                keystoreNotice = host.str(R.string.keystore_error_notice),
                connectionFailed = host.str(R.string.connection_failed),
                pairedBannerOf = host.pairedBannerOf,
            )
            val lifecycle = TonaRemoteActions.PairingLifecycle(
                isClientActive = { c -> host.client === c && !c.isDetached() },
                isPairingActive = isActive,
                onBeforeCommit = {
                    wipeToAwait?.join()
                    if (isActive()) {
                        host.cancelSessionJobs()
                        host.replaceClient(null)
                        syncEngine.attachTransport(null)
                    }
                },
                withStorageLock = { block -> storageMutex.withLock { block() } },
                onClientReady = { next -> host.replaceClient(next) },
                // The old server may be unreachable; never hold the pairing UI for the revoke call.
                revokeStale = { old, new -> host.scope.launch { StaleSessionRevoker.revoke(old, new) } },
            )
            val paired = TonaRemoteActions.completePairing(
                config,
                store,
                syncEngine,
                host.state,
                stringProvider = host::str,
                onRevoked = ::handleAuthRevoked,
                lifecycle = lifecycle,
            )
            if (paired != null && isActive()) {
                switchingFromPairedSession.set(false)
                stopDiscovery()
                onPaired()
            }
        }
    }

    fun signOut(revokeAll: Boolean = false) {
        if (revokeAll) {
            revokeAllDevicesAndSignOut()
            return
        }
        signOutLocalDevice(banner = host.str(R.string.signed_out_banner), revokeRemote = true)
    }

    private fun revokeAllDevicesAndSignOut() {
        val activeClient = host.client
        if (activeClient == null) {
            val msg = host.str(R.string.revoke_all_failed).ifBlank { host.str(R.string.error_server_unreachable) }
            host.state.update { it.copy(errorMessage = msg, statusBanner = null) }
            return
        }
        val expectedGen = sessionTransitionGen.get()
        revokeAllJob?.cancel()
        host.state.update { it.copy(isBusy = true, errorMessage = null, statusBanner = null) }
        revokeAllJob = host.scope.launch {
            val revoked = suspendRunCatching { activeClient.revokeAllSessions() }.getOrDefault(false)
            if (sessionTransitionGen.get() != expectedGen || host.client !== activeClient) return@launch
            if (!revoked) {
                val msg = host.str(R.string.revoke_all_failed).ifBlank { host.str(R.string.error_server_unreachable) }
                host.state.update { it.copy(isBusy = false, errorMessage = msg, statusBanner = null) }
                return@launch
            }
            signOutLocalDevice(banner = host.str(R.string.signed_out_all_banner), revokeRemote = false)
        }
    }

    private fun signOutLocalDevice(banner: String, revokeRemote: Boolean) {
        switchingFromPairedSession.set(false)
        val myGen = sessionTransitionGen.incrementAndGet()
        pairGeneration.incrementAndGet()
        pairJob?.cancel()
        pairJob = null
        revokeAllJob?.cancel()
        revokeAllJob = null
        val activeClient = host.replaceClient(null)
        host.cancelSessionJobs()
        syncEngine.attachTransport(null)
        syncEngine.setOfflineOverride(null)
        host.state.update {
            TonaStateReducers.clearWorkspaceFields(it).copy(
                isInitializing = false,
                isBusy = false,
                isLocked = false,
                biometricError = null,
                showOnboarding = true,
                offlineDemo = false,
                authRevoked = false,
                errorMessage = null,
            )
        }
        val previousWipe = pendingWipeJob
        pendingWipeJob = host.scope.launch {
            previousWipe?.join()
            storageMutex.withLock {
                if (revokeRemote && activeClient != null) {
                    withContext(Dispatchers.IO) { activeClient.syncCredentialsFromStore(store) }
                }
                TonaRemoteActions.clearLocalSignOutState(
                    syncEngine = syncEngine,
                    store = store,
                    state = host.state,
                    banner = banner,
                    isCurrent = { sessionTransitionGen.get() == myGen },
                )
            }
            if (revokeRemote && activeClient != null) {
                host.scope.launch {
                    TonaRemoteActions.revokeRemoteBestEffort(activeClient, revokeAll = false)
                }
            }
            if (sessionTransitionGen.get() == myGen && enableNsdDiscovery) {
                startDiscovery()
            }
        }
    }
}
