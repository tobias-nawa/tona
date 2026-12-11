// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile

import android.app.Application
import android.content.Context
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performScrollTo
import androidx.test.core.app.ApplicationProvider
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.ServerProfile
import dev.tona.mobile.data.SessionStore
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.OfflineWorkspaceStore
import dev.tona.mobile.sync.StaticConnectivityObserver
import dev.tona.mobile.sync.SyncEngine
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.chat.VoiceDictationSheetContent
import dev.tona.mobile.ui.scanner.DocumentScannerScreen
import dev.tona.mobile.ui.settings.SettingsScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class StoreComplianceAuditTest {
    @get:Rule
    val composeRule = createComposeRule()

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val createdViewModels = mutableListOf<TonaAppViewModel>()

    @After
    fun tearDown() {
        val jobs = createdViewModels.mapNotNull { it.cancelForTest() }
        createdViewModels.clear()
        val deadline = System.nanoTime() + 2_000L * 1_000_000L
        while (jobs.any { !it.isCompleted } && System.nanoTime() < deadline) {
            ShadowLooper.idleMainLooper()
            Thread.sleep(5L)
        }
        ShadowLooper.idleMainLooper()
    }

    @Test
    fun fastlaneMetadataRespectsStoreCharLimitsAndIncludesChangelog1() {
        val androidDir = locateAndroidRoot()
        val locales = listOf("en-US", "de-DE")
        for (locale in locales) {
            val dir = File(androidDir, "fastlane/metadata/android/$locale")
            assertTrue("Missing fastlane locale dir: ${dir.path}", dir.isDirectory)

            val title = File(dir, "title.txt").readText().trim()
            val shortDesc = File(dir, "short_description.txt").readText().trim()
            val fullDesc = File(dir, "full_description.txt").readText().trim()
            val changelog = File(dir, "changelogs/1.txt").readText().trim()

            assertTrue("$locale title must be 1..30 chars (was ${title.length})", title.length in 1..30)
            assertTrue("$locale short_description must be 1..80 chars (was ${shortDesc.length})", shortDesc.length in 1..80)
            assertTrue("$locale full_description must be 1..4000 chars (was ${fullDesc.length})", fullDesc.length in 1..4000)
            assertTrue("$locale changelogs/1.txt must be 1..500 chars (was ${changelog.length})", changelog.length in 1..500)
        }
        val enTitle = File(androidDir, "fastlane/metadata/android/en-US/title.txt").readText().trim()
        assertEquals("tona - Local AI Companion", enTitle)
    }

    @Test
    fun manifestBackupRulesIconsAndThemesMeetPlayRequirements() {
        val mainDir = File(locateAndroidRoot(), "app/src/main")
        val manifest = File(mainDir, "AndroidManifest.xml").readText()
        assertTrue(manifest.contains("""android:allowBackup="false""""))
        assertTrue(manifest.contains("""android:dataExtractionRules="@xml/data_extraction_rules""""))
        assertTrue(manifest.contains("""android:fullBackupContent="@xml/backup_rules""""))
        assertTrue(manifest.contains("""android:enableOnBackInvokedCallback="true""""))

        val dataRules = File(mainDir, "res/xml/data_extraction_rules.xml").readText()
        val backupRules = File(mainDir, "res/xml/backup_rules.xml").readText()
        for (domain in listOf("root", "file", "database", "sharedpref", "external")) {
            assertTrue("data_extraction_rules missing $domain", dataRules.contains("""domain="$domain""""))
            assertTrue("backup_rules missing $domain", backupRules.contains("""domain="$domain""""))
        }
        assertTrue(dataRules.contains("<cloud-backup>"))
        assertTrue(dataRules.contains("<device-transfer>"))

        val icon = File(mainDir, "res/mipmap-anydpi-v26/ic_launcher.xml").readText()
        val roundIcon = File(mainDir, "res/mipmap-anydpi-v26/ic_launcher_round.xml").readText()
        assertTrue(icon.contains("""<monochrome android:drawable="@drawable/ic_launcher_monochrome" />"""))
        assertTrue(roundIcon.contains("""<monochrome android:drawable="@drawable/ic_launcher_monochrome" />"""))
        assertTrue(File(mainDir, "res/drawable/ic_launcher_monochrome.xml").isFile)

        val fg = File(mainDir, "res/drawable/ic_launcher_foreground.xml").readText()
        assertTrue("Foreground icon must use >= 68 viewport for 66dp safe zone", fg.contains("""android:viewportWidth="70""""))

        val baseTheme = File(mainDir, "res/values/themes.xml").readText()
        assertFalse("Deprecated statusBarColor must be removed", baseTheme.contains("statusBarColor"))
        assertFalse("Deprecated navigationBarColor must be removed", baseTheme.contains("navigationBarColor"))

        val v31Theme = File(mainDir, "res/values-v31/themes.xml").readText()
        assertTrue(v31Theme.contains("windowSplashScreenBackground"))
        assertTrue(v31Theme.contains("windowSplashScreenAnimatedIcon"))
    }

    @Test
    fun documentScannerHidesShutterAndShowsPermissionActionsWithoutCameraPermission() {
        var savedBytes: ByteArray? = null
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.DARK, language = AppLanguage.EN) {
                DocumentScannerScreen(
                    onSaveScan = { _, bytes -> savedBytes = bytes },
                    onCancel = {},
                )
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.SCANNER_GRANT_PERMISSION).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.SCANNER_OPEN_SETTINGS).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.SCANNER_SHUTTER_BUTTON).assertDoesNotExist()
        assertTrue("No corrupt fallback JPEG may be saved without permission", savedBytes == null)
    }

    @Test
    fun voiceDictationDisablesSendAndShowsGrantPromptWithoutMicPermission() {
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT, language = AppLanguage.EN) {
                VoiceDictationSheetContent(
                    offlineDemo = false,
                    onTranscribe = { Result.success("ignored") },
                    onSendTranscript = {},
                    onCancel = {},
                )
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag(TestTags.VOICE_GRANT_PERMISSION).assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.VOICE_SEND_BUTTON).assertIsNotEnabled()
    }

    @Test
    fun settingsShowsHttpsLabelAndPrivacyPolicyRow() {
        val vm = buildViewModel()
        val httpsState = TonaUiState(
            showOnboarding = false,
            offlineDemo = false,
            language = AppLanguage.EN,
            server = ServerProfile(
                name = "Home Server",
                baseUrl = "https://tona.example.net",
                hostLabel = "tona.example.net",
                transport = "HTTPS",
            ),
        )
        composeRule.setContent {
            TonaAppTheme(themeMode = AppThemeMode.LIGHT, language = AppLanguage.EN) {
                SettingsScreen(state = httpsState, viewModel = vm)
            }
        }
        composeRule.waitForIdle()
        composeRule.onNodeWithText("tona.example.net · Connected via HTTPS").assertIsDisplayed()
        composeRule.onNodeWithTag(TestTags.SETTINGS_PRIVACY_POLICY).performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithText("Privacy Policy").assertIsDisplayed()
    }

    @Test
    fun nsdDiscoveryStopsWhenEnteringDemoMode() {
        val vm = buildViewModel()
        vm.startDiscovery()
        vm.enterOfflineDemo()
        assertFalse("NSD discovery must stop when entering offline demo", vm.isDiscoveryActive())
    }

    private fun buildViewModel(): TonaAppViewModel {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val uiPrefs = app.getSharedPreferences("audit_test_${System.nanoTime()}", Context.MODE_PRIVATE)
        val sessionStore = SessionStore(securePrefs = null, uiPrefs = uiPrefs, keystoreUnavailable = false)
        val wsStore = OfflineWorkspaceStore(tempFolder.newFolder("ws_${System.nanoTime()}"))
        val connectivity = StaticConnectivityObserver(initialOnline = true)
        return TonaAppViewModel(
            application = app,
            store = sessionStore,
            connectivity = connectivity,
            syncEngine = SyncEngine(wsStore, connectivity),
            enableNsdDiscovery = false,
        ).also { createdViewModels += it }
    }

    private fun locateAndroidRoot(): File {
        val candidates = listOf(
            File(".."),
            File("."),
            File("mobile/android"),
        )
        return candidates.firstOrNull { File(it, "app/src/main/AndroidManifest.xml").isFile }
            ?: error("Unable to locate mobile/android root from ${File(".").absolutePath}")
    }
}
