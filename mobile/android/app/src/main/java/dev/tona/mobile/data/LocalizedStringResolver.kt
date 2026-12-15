// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.content.Context
import android.content.res.Configuration
import java.util.Locale

/**
 * Resolves string resources through a cached locale-configured [Context] keyed on the active
 * [AppLanguage], so ViewModel, client, and SyncEngine strings honor in-app language switches on
 * Android 8-12 (API 26-32) where AppCompatDelegate only overrides Activity contexts.
 */
internal class LocalizedStringResolver(
    private val baseContext: Context,
    private val languageProvider: () -> AppLanguage,
) {
    private val lock = Any()

    @Volatile
    private var cached: Pair<AppLanguage, Context>? = null

    fun getString(resId: Int): String = resolveContext().getString(resId)

    fun getString(resId: Int, vararg formatArgs: Any): String = resolveContext().getString(resId, *formatArgs)

    internal fun resolveContext(): Context {
        val target = languageProvider()
        val current = cached
        if (current != null && current.first == target) return current.second
        return synchronized(lock) {
            val existing = cached
            if (existing != null && existing.first == target) return@synchronized existing.second
            val config = Configuration(baseContext.resources.configuration).apply {
                setLocale(Locale.forLanguageTag(target.tag))
            }
            val created = runCatching { baseContext.createConfigurationContext(config) }.getOrElse { baseContext }
            cached = target to created
            created
        }
    }
}
