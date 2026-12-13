// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.annotation.StringRes
import dev.tona.mobile.R
import okhttp3.HttpUrl
import okhttp3.Interceptor
import okhttp3.Response
import java.io.IOException

class TonaApiException(
    val code: Int,
    message: String,
    @get:StringRes val messageResId: Int? = null,
) : IOException(message) {
    fun resolveMessage(stringProvider: (Int) -> String): String =
        messageResId?.let { runCatching { stringProvider(it) }.getOrNull()?.takeIf(String::isNotBlank) }
            ?: message.orEmpty()
}

internal fun localizedApiError(
    code: Int,
    @StringRes resId: Int,
    stringProvider: (Int) -> String,
): TonaApiException {
    val resolved = runCatching { stringProvider(resId) }.getOrNull().orEmpty()
    val fallback = when (resId) {
        R.string.error_api_device_revoked -> "HTTP 401 (revoked)"
        R.string.error_api_missing_session_token -> "HTTP $code (missing session)"
        else -> "HTTP $code"
    }
    return TonaApiException(
        code = code,
        message = resolved.ifBlank { fallback },
        messageResId = resId,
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
    override fun intercept(chain: Interceptor.Chain): Response {
        val req = chain.request()
        if (!req.url.isHttps && !PairingUrl.isPrivateLanHost(req.url.host)) {
            throw IOException("Blocked cleartext HTTP request to non-private host: ${req.url.host}")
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
