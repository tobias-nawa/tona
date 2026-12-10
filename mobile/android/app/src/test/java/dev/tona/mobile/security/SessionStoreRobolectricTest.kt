// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.security

import android.app.Application
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.data.AesGcmSessionCipher
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.StoredSession
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.util.Base64
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class SessionStoreRobolectricTest {

    @Test
    fun contextConstructorFailsClosedWhenAndroidKeyStoreIsAbsentInRobolectric() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val store = SessionStore(app)
        assertTrue("Robolectric lacks AndroidKeyStore; store must fail closed", store.keystoreUnavailable)

        val session = StoredSession(
            serverName = "Workstation",
            baseUrl = "http://192.168.1.50:8667",
            cookieHeader = "tona_session=robolectric_secret",
            transport = "LAN",
        )
        assertFalse(store.saveSession(session))
        assertEquals(session, store.loadSession())

        val rawPrefs = app.getSharedPreferences("tona_secure_session", Context.MODE_PRIVATE)
        assertTrue("No plaintext credentials may be written on Keystore absence", rawPrefs.all.isEmpty())
    }

    @Test
    fun encryptedSharedPreferencesRoundTripTamperAndCorruptRecovery() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val securePrefs = app.getSharedPreferences("sec_test_${System.nanoTime()}", Context.MODE_PRIVATE)
        val uiPrefs = app.getSharedPreferences("ui_test_${System.nanoTime()}", Context.MODE_PRIVATE)
        val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val cipher = AesGcmSessionCipher.forTestKey(key)

        val session = StoredSession(
            serverName = "Home Server",
            baseUrl = "https://tona.local",
            cookieHeader = "tona_session=abc_xyz",
            transport = "HTTPS",
            deviceToken = "tona_dev_999",
            deviceId = "dev-robo",
        )

        val writer = SessionStore(securePrefs, uiPrefs, cipher)
        assertTrue(writer.saveSession(session))
        val firstBlob = securePrefs.getString(SessionStore.KEY_SESSION_BLOB, null)!!
        assertTrue(firstBlob.startsWith(AesGcmSessionCipher.ENVELOPE_PREFIX))
        assertFalse(firstBlob.contains("abc_xyz"))
        assertFalse(firstBlob.contains("tona_dev_999"))

        // Second save of the same session produces a new envelope with a fresh random IV.
        assertTrue(writer.saveSession(session))
        val secondBlob = securePrefs.getString(SessionStore.KEY_SESSION_BLOB, null)!!
        assertNotEquals(firstBlob, secondBlob)

        // Fresh SessionStore instance reads and decrypts the saved session.
        assertEquals(session, SessionStore(securePrefs, uiPrefs, cipher).loadSession())

        // Corrupt the stored envelope by flipping a ciphertext byte; loadSession clears it without crashing.
        val bytes = Base64.getDecoder().decode(secondBlob.removePrefix(AesGcmSessionCipher.ENVELOPE_PREFIX))
        bytes[AesGcmSessionCipher.GCM_IV_BYTES + 1] = (bytes[AesGcmSessionCipher.GCM_IV_BYTES + 1].toInt() xor 0x40).toByte()
        val tampered = AesGcmSessionCipher.ENVELOPE_PREFIX + Base64.getEncoder().encodeToString(bytes)
        securePrefs.edit().putString(SessionStore.KEY_SESSION_BLOB, tampered).apply()

        assertNull(SessionStore(securePrefs, uiPrefs, cipher).loadSession())
        assertFalse(securePrefs.contains(SessionStore.KEY_SESSION_BLOB))

        // Non-string corrupt preference type is cleared without throwing ClassCastException.
        securePrefs.edit().putInt(SessionStore.KEY_SESSION_BLOB, 42).apply()
        assertNull(SessionStore(securePrefs, uiPrefs, cipher).loadSession())
        assertTrue(securePrefs.all.isEmpty())
    }
}
