// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.Context
import android.content.SharedPreferences
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey

data class StoredSession(
    val serverName: String,
    val baseUrl: String,
    val cookieHeader: String,
    val transport: String,
)

class SessionStore(context: Context) {
    private val appContext = context.applicationContext
    private val prefs: SharedPreferences = openEncryptedPrefs()

    private fun openEncryptedPrefs(): SharedPreferences {
        return try {
            createEncryptedPrefs()
        } catch (_: Exception) {
            // If Android Keystore keys were invalidated (e.g., backup restore), reset cleanly.
            appContext.deleteSharedPreferences(PREFS_NAME)
            try {
                createEncryptedPrefs()
            } catch (_: Exception) {
                appContext.getSharedPreferences(FALLBACK_PREFS_NAME, Context.MODE_PRIVATE)
            }
        }
    }

    private fun createEncryptedPrefs(): SharedPreferences {
        val masterKey = MasterKey.Builder(appContext)
            .setKeyScheme(MasterKey.KeyScheme.AES256_GCM)
            .build()
        return EncryptedSharedPreferences.create(
            appContext,
            PREFS_NAME,
            masterKey,
            EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
            EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
        )
    }

    fun loadSession(): StoredSession? {
        val baseUrl = prefs.getString(KEY_BASE_URL, null)?.takeIf { it.isNotBlank() } ?: return null
        val cookie = prefs.getString(KEY_COOKIE, null)?.takeIf { it.isNotBlank() } ?: return null
        val name = prefs.getString(KEY_SERVER_NAME, null).orEmpty().ifBlank { "Local Server" }
        val transport = prefs.getString(KEY_TRANSPORT, null).orEmpty().ifBlank {
            if (baseUrl.startsWith("https://")) "HTTPS" else "LAN"
        }
        return StoredSession(
            serverName = name,
            baseUrl = baseUrl,
            cookieHeader = cookie,
            transport = transport,
        )
    }

    fun saveSession(session: StoredSession) {
        prefs.edit()
            .putString(KEY_SERVER_NAME, session.serverName)
            .putString(KEY_BASE_URL, session.baseUrl)
            .putString(KEY_COOKIE, session.cookieHeader)
            .putString(KEY_TRANSPORT, session.transport)
            .apply()
    }

    fun clearSession() {
        prefs.edit()
            .remove(KEY_SERVER_NAME)
            .remove(KEY_BASE_URL)
            .remove(KEY_COOKIE)
            .remove(KEY_TRANSPORT)
            .apply()
    }

    fun isBiometricEnabled(): Boolean = prefs.getBoolean(KEY_BIOMETRIC, false)

    fun setBiometricEnabled(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_BIOMETRIC, enabled).apply()
    }

    fun loadLanguage(): AppLanguage = AppLanguage.fromTag(prefs.getString(KEY_LANGUAGE, "en"))

    fun saveLanguage(language: AppLanguage) {
        prefs.edit().putString(KEY_LANGUAGE, language.tag).apply()
    }

    fun loadTheme(): AppThemeMode = AppThemeMode.fromId(prefs.getString(KEY_THEME, "system"))

    fun saveTheme(theme: AppThemeMode) {
        prefs.edit().putString(KEY_THEME, theme.id).apply()
    }

    companion object {
        private const val PREFS_NAME = "tona_secure_session"
        private const val FALLBACK_PREFS_NAME = "tona_session_fallback"
        private const val KEY_SERVER_NAME = "server_name"
        private const val KEY_BASE_URL = "base_url"
        private const val KEY_COOKIE = "session_cookie"
        private const val KEY_TRANSPORT = "transport"
        private const val KEY_BIOMETRIC = "biometric_lock"
        private const val KEY_LANGUAGE = "language"
        private const val KEY_THEME = "theme"
    }
}
