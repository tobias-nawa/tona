// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.annotation.StringRes
import dev.tona.mobile.R
import okhttp3.Dns
import okhttp3.HttpUrl
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import okhttp3.Response
import java.io.IOException
import java.net.InetAddress
import java.net.UnknownHostException
import java.util.Locale
import java.util.concurrent.TimeUnit

private val TONA_AUTH_ERROR_CODES = setOf("signed_out", "bad_token")

internal fun isTonaAuthErrorCode(errorCode: String?): Boolean =
    errorCode?.trim()?.lowercase(Locale.US) in TONA_AUTH_ERROR_CODES

class TonaApiException(
    val code: Int,
    message: String,
    @get:StringRes val messageResId: Int? = null,
    val errorCode: String? = null,
    val isAuthRevoked: Boolean = code == 401 && isTonaAuthErrorCode(errorCode),
) : IOException(message) {
    fun resolveMessage(stringProvider: (Int) -> String): String =
        messageResId?.let { runCatching { stringProvider(it) }.getOrNull()?.takeIf(String::isNotBlank) }
            ?: message.orEmpty()
}

internal fun resolveLocalizedString(
    @StringRes resId: Int,
    stringProvider: (Int) -> String,
    fallback: String,
): String = runCatching { stringProvider(resId) }.getOrNull()?.takeIf(String::isNotBlank) ?: fallback

internal fun formatLocalizedInt(
    @StringRes resId: Int,
    value: Int,
    stringProvider: (Int) -> String,
    fallback: String,
): String {
    val template = runCatching { stringProvider(resId) }.getOrNull()?.takeIf(String::isNotBlank) ?: return fallback
    return runCatching { String.format(Locale.getDefault(), template, value) }.getOrDefault(fallback)
}

internal class PrivateLanDns(
    private val delegate: Dns = Dns.SYSTEM,
) : Dns {
    override fun lookup(hostname: String): List<InetAddress> {
        val resolved = delegate.lookup(hostname)
        val privateOnly = resolved.filter { PairingUrl.isPrivateLanAddress(it) }
        if (privateOnly.isEmpty()) {
            throw UnknownHostException("Blocked cleartext HTTP DNS resolution to non-private IP for host: $hostname")
        }
        return privateOnly
    }
}

internal fun buildHardenedHttpClient(
    lanGuard: PrivateLanCleartextInterceptor,
    dns: Dns = Dns.SYSTEM,
): OkHttpClient {
    val builder = OkHttpClient.Builder()
        .followRedirects(false)
        .followSslRedirects(false)
        .addInterceptor(lanGuard)
        .addNetworkInterceptor(lanGuard)
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
    if (lanGuard.enforcesPrivateLanDns) {
        builder.dns(PrivateLanDns(dns))
    } else if (dns !== Dns.SYSTEM) {
        builder.dns(dns)
    }
    return builder.build()
}

// The server reads an upload body for up to 5 minutes (app/internal/server/documents.go, audio.go) and ingests it
// inside the request, so a 60 s read timeout cut slow OCR uploads and made clients retry. The extra 30 s lets the
// server answer with its own deadline error first.
internal const val UPLOAD_READ_TIMEOUT_MS = 5 * 60_000L + 30_000L

internal fun buildUploadHttpClient(baseClient: OkHttpClient, timeoutMs: Long = UPLOAD_READ_TIMEOUT_MS): OkHttpClient =
    baseClient.newBuilder()
        .readTimeout(timeoutMs, TimeUnit.MILLISECONDS)
        .writeTimeout(timeoutMs, TimeUnit.MILLISECONDS)
        .build()

internal const val IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"

/** Same key with different bytes; retrying can never succeed. */
internal val TonaApiException.isIdempotencyConflict: Boolean
    get() = code == 409 && errorCode == "idempotency_conflict"

internal fun buildSignOutHttpClient(baseClient: OkHttpClient, timeoutMs: Long): OkHttpClient =
    baseClient.newBuilder()
        .connectTimeout(timeoutMs, TimeUnit.MILLISECONDS)
        .readTimeout(timeoutMs, TimeUnit.MILLISECONDS)
        .writeTimeout(timeoutMs, TimeUnit.MILLISECONDS)
        .callTimeout(timeoutMs, TimeUnit.MILLISECONDS)
        .build()

internal fun localizedApiError(
    code: Int,
    @StringRes resId: Int,
    stringProvider: (Int) -> String,
): TonaApiException {
    val resolved = runCatching { stringProvider(resId) }.getOrNull().orEmpty()
    val fallback = when (resId) {
        R.string.error_api_device_revoked -> "HTTP 401 (revoked)"
        R.string.error_api_missing_session_token -> "HTTP $code (missing session)"
        R.string.error_api_transcription_unavailable -> "Transcription endpoint unavailable."
        R.string.error_stream_interrupted -> "Stream interrupted."
        else -> "HTTP $code"
    }
    return TonaApiException(
        code = code,
        message = resolved.ifBlank { fallback },
        messageResId = resId,
        isAuthRevoked = code == 401 && resId == R.string.error_api_device_revoked,
    )
}

data class PairingAuthResult(
    val cookieHeader: String,
    val deviceToken: String? = null,
    val deviceId: String? = null,
)

class PrivateLanCleartextInterceptor(
    private val expectedOrigin: HttpUrl? = null,
) : Interceptor {
    internal val enforcesPrivateLanDns: Boolean
        get() = expectedOrigin != null && !expectedOrigin.isHttps

    override fun intercept(chain: Interceptor.Chain): Response {
        val req = chain.request()
        if (!req.url.isHttps) {
            if (!PairingUrl.isPrivateLanHost(req.url.host)) {
                throw IOException("Blocked cleartext HTTP request to non-private host: ${req.url.host}")
            }
            val peerAddress = chain.connection()?.socket()?.inetAddress
                ?: chain.connection()?.route()?.socketAddress?.address
            if (peerAddress != null && !PairingUrl.isPrivateLanAddress(peerAddress)) {
                throw IOException("Blocked cleartext HTTP connection to non-private address: ${peerAddress.hostAddress}")
            }
        }
        val carriesAuth = req.header("Cookie") != null || req.header("Authorization") != null
        if (expectedOrigin != null && carriesAuth && !sameOrigin(req.url, expectedOrigin)) {
            throw IOException("Blocked cross-origin auth forwarding to ${req.url.host}")
        }
        return chain.proceed(req)
    }

    private fun sameOrigin(a: HttpUrl, b: HttpUrl): Boolean =
        a.scheme == b.scheme && a.host.equals(b.host, ignoreCase = true) && a.port == b.port
}
