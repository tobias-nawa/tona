// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import androidx.compose.runtime.Immutable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonPrimitive

data class ServerInfo(
    val apiVersion: Int = 0,
    val minClientApi: Int = 0,
    val capabilities: Set<String> = emptySet(),
    val version: String = "",
) {
    companion object {
        fun fromJson(obj: JsonObject): ServerInfo {
            val apiVersion = obj["api_version"]?.jsonPrimitive?.intOrNull ?: 0
            val minClientApi = obj["min_client_api"]?.jsonPrimitive?.intOrNull ?: 0
            val caps = (obj["capabilities"] as? JsonArray).orEmpty().mapNotNull { el ->
                runCatching { el.jsonPrimitive.contentOrNull }.getOrNull()?.takeIf { it.isNotBlank() }
            }.toSet()
            val version = obj["version"]?.jsonPrimitive?.contentOrNull.orEmpty()
            return ServerInfo(
                apiVersion = apiVersion,
                minClientApi = minClientApi,
                capabilities = caps,
                version = version,
            )
        }
    }
}

@Immutable
sealed interface CompatibilityState {
    @Immutable
    data object Unknown : CompatibilityState

    @Immutable
    data object Compatible : CompatibilityState

    @Immutable
    data class Degraded(
        val missingCapabilities: Set<String>,
        val serverVersion: String = "",
    ) : CompatibilityState

    @Immutable
    data class ServerUpdateRequired(
        val serverVersion: String,
        val serverApi: Int,
    ) : CompatibilityState

    @Immutable
    data class AppUpdateRequired(
        val minClientApi: Int,
        val serverVersion: String = "",
    ) : CompatibilityState
}

/**
 * Evaluates Android companion compatibility against `GET /api/devices/info`.
 *
 * Mirrors iOS `APICompatibility` and Go `sync.EvaluateCompatibility`:
 * - `minClientApi > clientApiVersion` -> `AppUpdateRequired`
 * - `apiVersion < minServerApiVersion` (including legacy `apiVersion == 0`) -> `ServerUpdateRequired`
 * - missing expected capabilities -> `Degraded`
 * - otherwise -> `Compatible`
 */
object ApiCompatibility {
    const val CLIENT_API_VERSION = 1
    const val MIN_SERVER_API_VERSION = 1

    const val CAP_SYNC_V1 = "sync_v1"
    const val CAP_DEVICE_TOKENS_V1 = "device_tokens_v1"
    const val CAP_BACKUP_V1 = "backup_v1"

    val EXPECTED_CAPABILITIES: Set<String> = setOf(CAP_SYNC_V1, CAP_DEVICE_TOKENS_V1)

    fun evaluateServerCompatibility(
        info: ServerInfo,
        clientApiVersion: Int = CLIENT_API_VERSION,
        minServerApiVersion: Int = MIN_SERVER_API_VERSION,
        expectedCapabilities: Set<String> = EXPECTED_CAPABILITIES,
    ): CompatibilityState {
        if (info.minClientApi > clientApiVersion) {
            return CompatibilityState.AppUpdateRequired(
                minClientApi = info.minClientApi,
                serverVersion = info.version,
            )
        }
        if (info.apiVersion < minServerApiVersion) {
            return CompatibilityState.ServerUpdateRequired(
                serverVersion = info.version,
                serverApi = info.apiVersion,
            )
        }
        val missing = expectedCapabilities - info.capabilities
        if (missing.isNotEmpty()) {
            return CompatibilityState.Degraded(
                missingCapabilities = missing,
                serverVersion = info.version,
            )
        }
        return CompatibilityState.Compatible
    }
}
