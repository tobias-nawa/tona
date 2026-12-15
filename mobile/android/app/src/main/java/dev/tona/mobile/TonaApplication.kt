// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import dev.tona.mobile.data.LocalizedStringResolver
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.sync.AndroidConnectivityObserver
import dev.tona.mobile.sync.ConnectivityObserver
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.SyncEngine
import kotlinx.coroutines.flow.SharedFlow

/**
 * Process-wide holder sharing a single [OfflineWorkspaceStore], [SyncEngine],
 * [ConnectivityObserver], and [SessionStore] across [MainActivity] and [ShareReceiverActivity]
 * so offline shares appear immediately and never clobber workspace state.
 */
class TonaAppGraph private constructor(appContext: Context) {
    val sessionStore: SessionStore = SessionStore(appContext)
    val offlineStore: OfflineWorkspaceStore = OfflineWorkspaceStore(appContext)
    val connectivity: ConnectivityObserver = AndroidConnectivityObserver(appContext)
    internal val stringResolver: LocalizedStringResolver =
        LocalizedStringResolver(appContext) { sessionStore.currentLanguage() }
    val syncEngine: SyncEngine = SyncEngine(offlineStore, connectivity, stringProvider = stringResolver::getString)
    val authRevokedEvents: SharedFlow<Unit>
        get() = sessionStore.authRevokedEvents

    companion object {
        @Volatile
        private var instance: TonaAppGraph? = null

        fun get(context: Context): TonaAppGraph {
            val app = context.applicationContext
            if (app is TonaApplication) {
                return app.appGraph
            }
            return instance ?: synchronized(this) {
                instance ?: TonaAppGraph(app).also { instance = it }
            }
        }

        internal fun createForApplication(application: Application): TonaAppGraph =
            synchronized(this) {
                instance ?: TonaAppGraph(application.applicationContext).also { instance = it }
            }

        internal fun resetForTest() {
            synchronized(this) {
                instance?.connectivity?.stop()
                instance = null
            }
        }
    }
}

class TonaApplication : Application() {
    val appGraph: TonaAppGraph by lazy { TonaAppGraph.createForApplication(this) }
}
