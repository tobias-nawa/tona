// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

data class StoredSession(
    val serverName: String,
    val baseUrl: String,
    val cookieHeader: String,
    val transport: String,
    val deviceToken: String? = null,
    val deviceId: String? = null,
    val tokenlessLan: Boolean = false,
) {
    internal fun matchesIdentity(expectedBaseUrl: String, expectedDeviceId: String?): Boolean {
        val normalizedSelf = baseUrl.trim().trimEnd('/')
        val normalizedExpected = expectedBaseUrl.trim().trimEnd('/')
        if (!normalizedSelf.equals(normalizedExpected, ignoreCase = true)) {
            return false
        }
        return deviceId == expectedDeviceId
    }
}

internal data class SessionBootstrap(
    val session: StoredSession?,
    val biometricEnabled: Boolean,
    val language: AppLanguage,
    val themeMode: AppThemeMode,
    val keystoreUnavailable: Boolean,
    val hasUnreadablePersistedSession: Boolean = false,
)

/**
 * Stores authentication sessions encrypted with Android Keystore AES-256-GCM
 * (`TONA-2026-12-A2-006`). When Android Keystore is unavailable, sessions stay strictly in
 * memory and are NEVER written to unencrypted `SharedPreferences`. Keystore/TEE opening is
 * deferred off the constructor so calling `SessionStore(context)` on Main does zero IPC.
 */
class SessionStore private constructor(
    private val appContext: Context?,
    private val injectedSecurePrefs: SharedPreferences?,
    private val injectedUiPrefs: SharedPreferences?,
    private val injectedCipher: SessionCipher?,
    private val injectedKeystoreUnavailable: Boolean?,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    private val storageLock = Any()
    private val reauthMutexes = ConcurrentHashMap<String, Mutex>()

    internal fun reauthMutexFor(baseUrl: String, deviceId: String?): Mutex {
        val key = "${baseUrl.trim().trimEnd('/').lowercase(Locale.US)}|${deviceId.orEmpty()}"
        return reauthMutexes.computeIfAbsent(key) { Mutex() }
    }

    @Volatile
    private var secureInitialized = appContext == null

    @Volatile
    private var resolvedSecurePrefs: SharedPreferences? = injectedSecurePrefs

    @Volatile
    private var resolvedCipher: SessionCipher? = injectedCipher

    @Volatile
    private var resolvedUiPrefs: SharedPreferences? = injectedUiPrefs

    @Volatile
    private var inMemorySession: StoredSession? = null

    @Volatile
    private var cachedLanguage: AppLanguage? = null

    @Volatile
    internal var secureStorageOpenerForTest: ((Context) -> Pair<SharedPreferences, SessionCipher>?)? = null

    private val _authRevokedEvents = MutableSharedFlow<Unit>(extraBufferCapacity = 1)
    val authRevokedEvents: SharedFlow<Unit> = _authRevokedEvents.asSharedFlow()

    fun notifyAuthRevoked() {
        _authRevokedEvents.tryEmit(Unit)
    }

    constructor(context: Context) : this(
        appContext = context.applicationContext,
        injectedSecurePrefs = null,
        injectedUiPrefs = null,
        injectedCipher = null,
        injectedKeystoreUnavailable = null,
    )

    internal constructor(
        securePrefs: SharedPreferences?,
        uiPrefs: SharedPreferences,
        cipher: SessionCipher? = null,
        keystoreUnavailable: Boolean = securePrefs == null || cipher == null,
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    ) : this(
        appContext = null,
        injectedSecurePrefs = securePrefs,
        injectedUiPrefs = uiPrefs,
        injectedCipher = cipher,
        injectedKeystoreUnavailable = keystoreUnavailable,
        ioDispatcher = ioDispatcher,
    )

    val keystoreUnavailable: Boolean
        get() {
            injectedKeystoreUnavailable?.let { return it }
            ensureSecureStorage()
            return resolvedSecurePrefs == null || resolvedCipher == null
        }

    internal suspend fun loadBootstrapAsync(): SessionBootstrap = withContext(ioDispatcher) {
        val unavailable = keystoreUnavailable
        val (session, unreadablePersisted) = synchronized(storageLock) {
            val (loaded, transientError) = loadSessionDetailedLocked()
            val hasUnreadable = loaded == null && (transientError || (unavailable && hasPersistedSessionBlobLocked()))
            loaded to hasUnreadable
        }
        SessionBootstrap(
            session = session,
            biometricEnabled = isBiometricEnabled(),
            language = loadLanguage(),
            themeMode = loadTheme(),
            keystoreUnavailable = unavailable,
            hasUnreadablePersistedSession = unreadablePersisted,
        )
    }

    suspend fun loadSessionAsync(): StoredSession? = withContext(ioDispatcher) { loadSession() }

    suspend fun saveSessionAsync(session: StoredSession): Boolean = withContext(ioDispatcher) { saveSession(session) }

    suspend fun clearSessionAsync() = withContext(ioDispatcher) { clearSession() }

    suspend fun clearSessionIfMatchingAsync(
        expectedBaseUrl: String,
        expectedDeviceId: String?,
        expectedDeviceToken: String? = UNSPECIFIED_TOKEN,
    ): Boolean = withContext(ioDispatcher) {
        clearSessionIfMatching(expectedBaseUrl, expectedDeviceId, expectedDeviceToken)
    }

    suspend fun saveLanguageAsync(language: AppLanguage) = withContext(ioDispatcher) { saveLanguage(language) }

    suspend fun saveThemeAsync(theme: AppThemeMode) = withContext(ioDispatcher) { saveTheme(theme) }

    suspend fun setBiometricEnabledAsync(enabled: Boolean) = withContext(ioDispatcher) { setBiometricEnabled(enabled) }

    fun loadSession(): StoredSession? = synchronized(storageLock) { loadSessionLocked() }

    private fun loadSessionLocked(): StoredSession? = loadSessionDetailedLocked().first

    private fun loadSessionDetailedLocked(): Pair<StoredSession?, Boolean> {
        inMemorySession?.let { return it to false }
        ensureSecureStorageLocked()
        val prefs = resolvedSecurePrefs ?: return null to false
        val activeCipher = resolvedCipher ?: return null to false
        val envelope = readEnvelopeOrClear(prefs) ?: return null to false
        when (val result = activeCipher.decryptDetailed(envelope, SESSION_AAD)) {
            is DecryptResult.TransientError -> {
                // Fail closed without deleting valid ciphertext on transient Keystore/IPC errors.
                return null to true
            }
            is DecryptResult.Corrupt -> {
                prefs.edit().remove(KEY_SESSION_BLOB).apply()
                return null to false
            }
            is DecryptResult.Success -> {
                val session = decodeSession(result.plaintext)
                if (session == null) {
                    prefs.edit().remove(KEY_SESSION_BLOB).apply()
                    return null to false
                }
                inMemorySession = session
                return session to false
            }
        }
    }

    /**
     * Encrypts and persists the session when Android Keystore is available; returns `false` if
     * Keystore is unavailable or encryption fails, clearing any stale persisted blob while keeping
     * the session in memory only.
     */
    fun saveSession(session: StoredSession): Boolean = synchronized(storageLock) {
        saveSessionLocked(session)
    }

    private fun saveSessionLocked(
        session: StoredSession,
        clearPersistedOnFailure: Boolean = true,
    ): Boolean {
        inMemorySession = session
        ensureSecureStorageLocked()
        val prefs = resolvedSecurePrefs
        val activeCipher = resolvedCipher
        val envelope = if (prefs != null && activeCipher != null) {
            activeCipher.encrypt(encodeSession(session), SESSION_AAD)
        } else {
            null
        }
        if (prefs == null || envelope == null) {
            if (clearPersistedOnFailure) {
                clearPersistedSessionLocked()
            }
            return false
        }
        prefs.edit()
            .clear()
            .putString(KEY_SESSION_BLOB, envelope)
            .apply()
        return true
    }

    fun clearSession() = synchronized(storageLock) { clearSessionLocked() }

    private fun clearSessionLocked() {
        inMemorySession = null
        ensureSecureStorageLocked()
        clearPersistedSessionLocked()
    }

    private fun clearPersistedSessionLocked() {
        val prefs = resolvedSecurePrefs
        if (prefs != null) {
            prefs.edit().clear().apply()
            return
        }
        val ctx = appContext ?: return
        val deleted = runCatching { ctx.deleteSharedPreferences(SECURE_PREFS_NAME) }.getOrDefault(false)
        if (!deleted) {
            runCatching { File(ctx.dataDir, "shared_prefs/$SECURE_PREFS_NAME.xml").delete() }
        }
    }

    private fun hasPersistedSessionBlobLocked(): Boolean {
        val prefs = resolvedSecurePrefs
        if (prefs != null) {
            return runCatching { prefs.contains(KEY_SESSION_BLOB) }.getOrDefault(false)
        }
        val ctx = appContext ?: return false
        return runCatching {
            val file = File(ctx.dataDir, "shared_prefs/$SECURE_PREFS_NAME.xml")
            file.exists() && file.length() > 0L
        }.getOrDefault(false)
    }

    fun matchesSession(expectedBaseUrl: String, expectedDeviceId: String?): Boolean = synchronized(storageLock) {
        val current = loadSessionLocked() ?: return@synchronized false
        current.matchesIdentity(expectedBaseUrl, expectedDeviceId)
    }

    fun saveSessionIfMatching(
        updated: StoredSession,
        expectedBaseUrl: String,
        expectedDeviceId: String?,
    ): Boolean = synchronized(storageLock) {
        val current = loadSessionLocked() ?: return@synchronized false
        if (!current.matchesIdentity(expectedBaseUrl, expectedDeviceId)) {
            return@synchronized false
        }
        // Keep the existing encrypted deviceToken on disk if Keystore hits a transient error.
        saveSessionLocked(updated, clearPersistedOnFailure = false)
        true
    }

    fun clearSessionIfMatching(
        expectedBaseUrl: String,
        expectedDeviceId: String?,
        expectedDeviceToken: String? = UNSPECIFIED_TOKEN,
    ): Boolean = synchronized(storageLock) {
        val current = loadSessionLocked() ?: return@synchronized false
        if (!current.matchesIdentity(expectedBaseUrl, expectedDeviceId)) {
            return@synchronized false
        }
        if (expectedDeviceToken != UNSPECIFIED_TOKEN && current.deviceToken != expectedDeviceToken) {
            return@synchronized false
        }
        clearSessionLocked()
        true
    }

    fun isBiometricEnabled(): Boolean = uiPrefs().getBoolean(KEY_BIOMETRIC, false)

    fun setBiometricEnabled(enabled: Boolean) {
        uiPrefs().edit().putBoolean(KEY_BIOMETRIC, enabled).apply()
    }

    fun loadLanguage(): AppLanguage {
        val saved = uiPrefs().getString(KEY_LANGUAGE, null)
        val resolved = if (saved.isNullOrBlank()) {
            AppLanguage.fromTag(Locale.getDefault().language)
        } else {
            AppLanguage.fromTag(saved)
        }
        cachedLanguage = resolved
        return resolved
    }

    fun saveLanguage(language: AppLanguage) {
        cachedLanguage = language
        uiPrefs().edit().putString(KEY_LANGUAGE, language.tag).apply()
    }

    internal fun currentLanguage(): AppLanguage = cachedLanguage ?: loadLanguage()

    internal fun updateCachedLanguage(language: AppLanguage) {
        cachedLanguage = language
    }

    fun loadTheme(): AppThemeMode = AppThemeMode.fromId(uiPrefs().getString(KEY_THEME, "system"))

    fun saveTheme(theme: AppThemeMode) {
        uiPrefs().edit().putString(KEY_THEME, theme.id).apply()
    }

    private fun uiPrefs(): SharedPreferences {
        resolvedUiPrefs?.let { return it }
        return synchronized(storageLock) {
            resolvedUiPrefs ?: requireNotNull(appContext)
                .getSharedPreferences(UI_PREFS_NAME, Context.MODE_PRIVATE)
                .also { resolvedUiPrefs = it }
        }
    }

    private fun ensureSecureStorage() {
        if (secureInitialized) return
        synchronized(storageLock) { ensureSecureStorageLocked() }
    }

    private fun ensureSecureStorageLocked() {
        if (secureInitialized) return
        val ctx = appContext ?: run {
            secureInitialized = true
            return
        }
        val opened = (secureStorageOpenerForTest ?: ::openSecureStorage).invoke(ctx)
        if (opened != null) {
            resolvedSecurePrefs = opened.first
            resolvedCipher = opened.second
            secureInitialized = true
        }
    }

    private fun readEnvelopeOrClear(prefs: SharedPreferences): String? {
        val envelope = try {
            prefs.getString(KEY_SESSION_BLOB, null)
        } catch (_: ClassCastException) {
            prefs.edit().clear().apply()
            return null
        }
        if (envelope == null) {
            if (prefs.all.isNotEmpty()) {
                prefs.edit().clear().apply()
            }
            return null
        }
        return envelope
    }

    companion object {
        private const val SECURE_PREFS_NAME = "tona_secure_session"
        private const val UI_PREFS_NAME = "tona_ui_prefs"
        internal const val KEY_SESSION_BLOB = "session_v1"
        internal const val SESSION_AAD = "dev.tona.mobile:tona_secure_session:session_v1"
        private const val KEY_SERVER_NAME = "server_name"
        private const val KEY_BASE_URL = "base_url"
        private const val KEY_COOKIE = "session_cookie"
        private const val KEY_TRANSPORT = "transport"
        private const val KEY_DEVICE_TOKEN = "device_token"
        private const val KEY_DEVICE_ID = "device_id"
        private const val KEY_TOKENLESS_LAN = "tokenless_lan"
        private const val KEY_BIOMETRIC = "biometric_lock"
        private const val KEY_LANGUAGE = "language"
        private const val KEY_THEME = "theme"
        internal const val UNSPECIFIED_TOKEN = "\u0000__unspecified__"

        private fun openSecureStorage(appContext: Context): Pair<SharedPreferences, SessionCipher>? {
            val cipher = AesGcmSessionCipher.openAndroidKeystore(
                onKeyReset = { appContext.deleteSharedPreferences(SECURE_PREFS_NAME) },
            ) ?: return null
            val prefs = runCatching {
                appContext.getSharedPreferences(SECURE_PREFS_NAME, Context.MODE_PRIVATE)
            }.getOrNull() ?: return null
            return prefs to cipher
        }

        private fun encodeSession(session: StoredSession): String = buildJsonObject {
            put(KEY_SERVER_NAME, session.serverName)
            put(KEY_BASE_URL, session.baseUrl)
            put(KEY_COOKIE, session.cookieHeader)
            put(KEY_TRANSPORT, session.transport)
            session.deviceToken?.let { put(KEY_DEVICE_TOKEN, it) }
            session.deviceId?.let { put(KEY_DEVICE_ID, it) }
            if (session.tokenlessLan) put(KEY_TOKENLESS_LAN, true)
        }.toString()

        private fun decodeSession(payload: String): StoredSession? {
            val obj = runCatching {
                TonaJsonMappers.json.parseToJsonElement(payload).jsonObject
            }.getOrNull() ?: return null
            val baseUrl = obj.optionalString(KEY_BASE_URL)?.takeIf { it.isNotBlank() } ?: return null
            val cookie = obj.optionalString(KEY_COOKIE).orEmpty()
            val deviceToken = obj.optionalString(KEY_DEVICE_TOKEN)?.takeIf { it.isNotBlank() }
            val tokenlessLan = obj.optionalBoolean(KEY_TOKENLESS_LAN) == true && isPrivateLanBaseUrl(baseUrl)
            if (cookie.isBlank() && deviceToken == null && !tokenlessLan) return null
            val deviceId = obj.optionalString(KEY_DEVICE_ID)?.takeIf { it.isNotBlank() }
            val name = obj.optionalString(KEY_SERVER_NAME).orEmpty().ifBlank { "tona" }
            val transport = obj.optionalString(KEY_TRANSPORT).orEmpty().ifBlank {
                if (baseUrl.startsWith("https://")) "HTTPS" else "LAN"
            }
            return StoredSession(
                serverName = name,
                baseUrl = baseUrl,
                cookieHeader = cookie,
                transport = transport,
                deviceToken = deviceToken,
                deviceId = deviceId,
                tokenlessLan = tokenlessLan,
            )
        }

        internal fun isPrivateLanBaseUrl(baseUrl: String): Boolean {
            val parsed = PairingUrl.parse(baseUrl, requireToken = false) as? PairingParseResult.Valid ?: return false
            return PairingUrl.isPrivateLanHost(parsed.value.host)
        }

        private fun JsonObject.optionalString(key: String): String? =
            (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content

        private fun JsonObject.optionalBoolean(key: String): Boolean? =
            (this[key] as? JsonPrimitive)?.takeIf { !it.isString }?.booleanOrNull
    }
}
