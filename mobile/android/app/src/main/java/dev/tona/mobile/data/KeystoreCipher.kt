// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyPermanentlyInvalidatedException
import android.security.keystore.KeyProperties
import java.io.IOException
import java.security.GeneralSecurityException
import java.security.InvalidAlgorithmParameterException
import java.security.InvalidKeyException
import java.security.KeyStore
import java.security.UnrecoverableKeyException
import java.util.Base64
import javax.crypto.AEADBadTagException
import javax.crypto.BadPaddingException
import javax.crypto.Cipher
import javax.crypto.IllegalBlockSizeException
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

sealed interface DecryptResult {
    data class Success(val plaintext: String) : DecryptResult

    data object Corrupt : DecryptResult

    data object TransientError : DecryptResult
}

/**
 * Authenticated encryption contract for persisting local credentials at rest.
 * Implementations must generate a fresh random IV on every write and reject any
 * tampered or malformed ciphertext by returning `null` from [decrypt].
 */
interface SessionCipher {
    fun encrypt(plaintext: String, aad: String = ""): String?

    fun decrypt(envelope: String, aad: String = ""): String?

    fun decryptDetailed(envelope: String, aad: String = ""): DecryptResult =
        decrypt(envelope, aad)?.let { DecryptResult.Success(it) } ?: DecryptResult.Corrupt
}

/**
 * AES-256-GCM authenticated encryption backed by a [SecretKey] (in production, stored inside
 * `AndroidKeyStore`). Ciphertexts use a versioned envelope:
 * `v1:<base64(iv_12_bytes || ciphertext || gcm_tag_16_bytes)>`.
 */
class AesGcmSessionCipher internal constructor(
    private val keySupplier: () -> SecretKey,
) : SessionCipher {

    override fun encrypt(plaintext: String, aad: String): String? {
        return try {
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, keySupplier())
            val iv = cipher.iv
            if (iv == null || iv.size != GCM_IV_BYTES) return null
            if (aad.isNotEmpty()) {
                cipher.updateAAD(aad.toByteArray(Charsets.UTF_8))
            }
            val ciphertext = cipher.doFinal(plaintext.toByteArray(Charsets.UTF_8))
            if (ciphertext.size < GCM_TAG_BYTES) return null
            val combined = ByteArray(GCM_IV_BYTES + ciphertext.size)
            System.arraycopy(iv, 0, combined, 0, GCM_IV_BYTES)
            System.arraycopy(ciphertext, 0, combined, GCM_IV_BYTES, ciphertext.size)
            ENVELOPE_PREFIX + Base64.getEncoder().encodeToString(combined)
        } catch (_: GeneralSecurityException) {
            null
        } catch (_: IOException) {
            null
        } catch (_: RuntimeException) {
            null
        }
    }

    override fun decrypt(envelope: String, aad: String): String? =
        (decryptDetailed(envelope, aad) as? DecryptResult.Success)?.plaintext

    override fun decryptDetailed(envelope: String, aad: String): DecryptResult {
        if (!envelope.startsWith(ENVELOPE_PREFIX)) return DecryptResult.Corrupt
        val encoded = envelope.substring(ENVELOPE_PREFIX.length)
        if (encoded.isEmpty()) return DecryptResult.Corrupt
        val combined = try {
            Base64.getDecoder().decode(encoded)
        } catch (_: IllegalArgumentException) {
            return DecryptResult.Corrupt
        }
        if (combined.size < GCM_IV_BYTES + GCM_TAG_BYTES) return DecryptResult.Corrupt
        val iv = combined.copyOfRange(0, GCM_IV_BYTES)
        val ciphertext = combined.copyOfRange(GCM_IV_BYTES, combined.size)
        return try {
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, keySupplier(), GCMParameterSpec(GCM_TAG_BITS, iv))
            if (aad.isNotEmpty()) {
                cipher.updateAAD(aad.toByteArray(Charsets.UTF_8))
            }
            DecryptResult.Success(String(cipher.doFinal(ciphertext), Charsets.UTF_8))
        } catch (err: GeneralSecurityException) {
            if (isCorruptOrInvalidKeyFailure(err)) DecryptResult.Corrupt else DecryptResult.TransientError
        } catch (_: IOException) {
            // Transient KeyStore.load() I/O failure: do not wipe valid stored ciphertext.
            DecryptResult.TransientError
        } catch (err: RuntimeException) {
            // Transient Keystore/TEE IPC or ProviderException: preserve ciphertext unless key is permanently invalid.
            if (isPermanentKeyInvalidation(err)) DecryptResult.Corrupt else DecryptResult.TransientError
        }
    }

    companion object {
        const val ENVELOPE_PREFIX = "v1:"
        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val DEFAULT_KEY_ALIAS = "dev.tona.mobile.session_key_v1"
        private const val TRANSFORMATION = "AES/GCM/NoPadding"
        private const val AES_KEY_BITS = 256
        internal const val GCM_IV_BYTES = 12
        private const val GCM_TAG_BYTES = 16
        private const val GCM_TAG_BITS = GCM_TAG_BYTES * 8

        /**
         * Opens or generates an AES-256-GCM key inside `AndroidKeyStore`.
         * Deletes the alias and calls [onKeyReset] ONLY on permanent key invalidation
         * ([KeyPermanentlyInvalidatedException], [UnrecoverableKeyException], [InvalidKeyException]).
         * On transient Keystore/IPC/provider errors, fails closed without wiping key or ciphertext.
         */
        fun openAndroidKeystore(
            alias: String = DEFAULT_KEY_ALIAS,
            onKeyReset: () -> Unit = {},
        ): AesGcmSessionCipher? = openWithOps(
            loadKey = { loadOrGenerateKey(alias) },
            probeKey = { key -> Cipher.getInstance(TRANSFORMATION).init(Cipher.ENCRYPT_MODE, key) },
            deleteKey = { deleteKey(alias) },
            generateKey = { generateKey(alias) },
            onKeyReset = onKeyReset,
        )

        internal fun openWithOps(
            loadKey: () -> SecretKey,
            probeKey: (SecretKey) -> Unit,
            deleteKey: () -> Unit,
            generateKey: () -> SecretKey,
            onKeyReset: () -> Unit,
        ): AesGcmSessionCipher? {
            return try {
                val key = loadKey()
                probeKey(key)
                AesGcmSessionCipher(loadKey)
            } catch (err: Exception) {
                if (!isPermanentKeyInvalidation(err)) {
                    return null
                }
                runCatching { deleteKey() }
                runCatching { onKeyReset() }
                try {
                    val key = generateKey()
                    probeKey(key)
                    AesGcmSessionCipher(loadKey)
                } catch (_: Exception) {
                    null
                }
            }
        }

        internal fun isPermanentKeyInvalidation(error: Throwable): Boolean =
            generateSequence(error) { it.cause }.any { cause ->
                cause is KeyPermanentlyInvalidatedException ||
                    cause is UnrecoverableKeyException ||
                    cause is InvalidKeyException
            }

        private fun isCorruptOrInvalidKeyFailure(error: Throwable): Boolean =
            error is AEADBadTagException ||
                error is BadPaddingException ||
                error is IllegalBlockSizeException ||
                error is InvalidAlgorithmParameterException ||
                isPermanentKeyInvalidation(error)

        internal fun forTestKey(secretKey: SecretKey): AesGcmSessionCipher =
            AesGcmSessionCipher { secretKey }

        private fun loadOrGenerateKey(alias: String): SecretKey {
            val keyStore = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            val existing = (keyStore.getEntry(alias, null) as? KeyStore.SecretKeyEntry)?.secretKey
            if (existing != null) return existing
            if (keyStore.containsAlias(alias)) {
                keyStore.deleteEntry(alias)
            }
            return generateKey(alias)
        }

        private fun generateKey(alias: String): SecretKey {
            val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
            val spec = KeyGenParameterSpec.Builder(
                alias,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(AES_KEY_BITS)
                .setRandomizedEncryptionRequired(true)
                .build()
            generator.init(spec)
            return generator.generateKey()
        }

        private fun deleteKey(alias: String) {
            val keyStore = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            if (keyStore.containsAlias(alias)) {
                keyStore.deleteEntry(alias)
            }
        }
    }
}
