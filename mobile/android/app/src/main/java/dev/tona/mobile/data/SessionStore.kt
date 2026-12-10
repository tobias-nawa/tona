// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.Context
import android.content.SharedPreferences
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey
import java.util.Locale

data class StoredSession(
    val serverName: String,
    val baseUrl: String,
    val cookieHeader: String,
    val transport: String,
    val deviceToken: String? = null,
    val deviceId: String? = null,
)

/**
 * Stores authentication sessions strictly in Android Keystore-backed [EncryptedSharedPreferences]
 * (TONA-2026-12-A2-006). If Android Keystore is unavailable, sessions stay strictly in memory and
 * are NEVER persisted to unencrypted SharedPreferences. Non-sensitive UI preferences live in a
 * separate private preferences file.
 */
class SessionStore internal constructor(
    private val securePrefs: SharedPreferences?,
    private val uiPrefs: SharedPreferences,
    val keystoreUnavailable: Boolean = securePrefs == null,
) {
    @Volatile
    private var inMemorySession: StoredSession? = null

    constructor(context: Context) : this(
        securePrefs = openEncryptedPrefs(context.applicationContext),
        uiPrefs = context.applicationContext.getSharedPreferences(UI_PREFS_NAME, Context.MODE_PRIVATE),
    )

    fun loadSession(): StoredSession? {
        inMemorySession?.let { return it }
        val prefs = securePrefs ?: return null
        val baseUrl = prefs.getString(KEY_BASE_URL, null)?.takeIf { it.isNotBlank() } ?: return null
        val cookie = prefs.getString(KEY_COOKIE, null).orEmpty()
        val deviceToken = prefs.getString(KEY_DEVICE_TOKEN, null)?.takeIf { it.isNotBlank() }
        if (cookie.isBlank() && deviceToken == null) return null
        val deviceId = prefs.getString(KEY_DEVICE_ID, null)?.takeIf { it.isNotBlank() }
        val name = prefs.getString(KEY_SERVER_NAME, null).orEmpty().ifBlank { "Local Server" }
        val transport = prefs.getString(KEY_TRANSPORT, null).orEmpty().ifBlank {
            if (baseUrl.startsWith("https://")) "HTTPS" else "LAN"
        }
        return StoredSession(
            serverName = name,
            baseUrl = baseUrl,
            cookieHeader = cookie,
            transport = transport,
            deviceToken = deviceToken,
            deviceId = deviceId,
        )
    }

    /**
     * Persists the session when Android Keystore is available; returns `false` if Keystore failed
     * and the session could only be kept in memory.
     */
    fun saveSession(session: StoredSession): Boolean {
        inMemorySession = session
        val prefs = securePrefs ?: return false
        prefs.edit()
            .putString(KEY_SERVER_NAME, session.serverName)
            .putString(KEY_BASE_URL, session.baseUrl)
            .putString(KEY_COOKIE, session.cookieHeader)
            .putString(KEY_TRANSPORT, session.transport)
            .putString(KEY_DEVICE_TOKEN, session.deviceToken)
            .putString(KEY_DEVICE_ID, session.deviceId)
            .apply()
        return true
    }

    fun clearSession() {
        inMemorySession = null
        securePrefs?.edit()
            ?.remove(KEY_SERVER_NAME)
            ?.remove(KEY_BASE_URL)
            ?.remove(KEY_COOKIE)
            ?.remove(KEY_TRANSPORT)
            ?.remove(KEY_DEVICE_TOKEN)
            ?.remove(KEY_DEVICE_ID)
            ?.apply()
    }

    fun isBiometricEnabled(): Boolean = uiPrefs.getBoolean(KEY_BIOMETRIC, false)

    fun setBiometricEnabled(enabled: Boolean) {
        uiPrefs.edit().putBoolean(KEY_BIOMETRIC, enabled).apply()
    }

    fun loadLanguage(): AppLanguage {
        val saved = uiPrefs.getString(KEY_LANGUAGE, null)
        return if (saved.isNullOrBlank()) {
            AppLanguage.fromTag(Locale.getDefault().language)
        } else {
            AppLanguage.fromTag(saved)
        }
    }

    fun saveLanguage(language: AppLanguage) {
        uiPrefs.edit().putString(KEY_LANGUAGE, language.tag).apply()
    }

    fun loadTheme(): AppThemeMode = AppThemeMode.fromId(uiPrefs.getString(KEY_THEME, "system"))

    fun saveTheme(theme: AppThemeMode) {
        uiPrefs.edit().putString(KEY_THEME, theme.id).apply()
    }

    companion object {
        private const val SECURE_PREFS_NAME = "tona_secure_session"
        private const val UI_PREFS_NAME = "tona_ui_prefs"
        private const val KEY_SERVER_NAME = "server_name"
        private const val KEY_BASE_URL = "base_url"
        private const val KEY_COOKIE = "session_cookie"
        private const val KEY_TRANSPORT = "transport"
        private const val KEY_DEVICE_TOKEN = "device_token"
        private const val KEY_DEVICE_ID = "device_id"
        private const val KEY_BIOMETRIC = "biometric_lock"
        private const val KEY_LANGUAGE = "language"
        private const val KEY_THEME = "theme"

        private fun openEncryptedPrefs(appContext: Context): SharedPreferences? {
            return try {
                createEncryptedPrefs(appContext)
            } catch (_: Exception) {
                // Keystore key invalidation (e.g., backup restore): wipe corrupted store and retry once.
                runCatching { appContext.deleteSharedPreferences(SECURE_PREFS_NAME) }
                try {
                    createEncryptedPrefs(appContext)
                } catch (_: Exception) {
                    // Fail closed: never fall back to plaintext storage for session cookies.
                    null
                }
            }
        }

        private fun createEncryptedPrefs(appContext: Context): SharedPreferences {
            val masterKey = MasterKey.Builder(appContext)
                .setKeyScheme(MasterKey.KeyScheme.AES256_GCM)
                .build()
            return EncryptedSharedPreferences.create(
                appContext,
                SECURE_PREFS_NAME,
                masterKey,
                EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
                EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
            )
        }
    }
}
