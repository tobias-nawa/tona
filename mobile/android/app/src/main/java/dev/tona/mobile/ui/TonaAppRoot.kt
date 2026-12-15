// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Chat
import androidx.compose.material.icons.outlined.CheckBox
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.material3.rememberDrawerState
import androidx.compose.material3.windowsizeclass.WindowWidthSizeClass
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.tona.mobile.R
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.ui.chat.CanvasPaneContent
import dev.tona.mobile.ui.chat.ChatsDrawerContent
import dev.tona.mobile.ui.chat.VoiceDictationSheetContent
import dev.tona.mobile.ui.components.AuthRevokedBanner
import dev.tona.mobile.ui.components.CompatibilityBanner
import dev.tona.mobile.ui.components.ConflictCopyBanner
import dev.tona.mobile.ui.components.OfflineDemoBanner
import dev.tona.mobile.ui.components.SyncStatusBanner
import dev.tona.mobile.ui.components.TonaAppIconTile
import dev.tona.mobile.ui.documents.DocumentZoomViewer
import dev.tona.mobile.ui.onboarding.OnboardingScreen
import dev.tona.mobile.ui.scanner.DocumentScannerScreen
import dev.tona.mobile.ui.scanner.QrScannerScreen
import dev.tona.mobile.ui.theme.TonaAppTheme
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TonaAppRoot(
    viewModel: TonaAppViewModel,
    widthSizeClass: WindowWidthSizeClass,
    onRequestBiometricUnlock: () -> Unit,
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val isTablet = widthSizeClass != WindowWidthSizeClass.Compact
    val openDocumentLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) viewModel.handlePickedAttachment(uri, "application/pdf")
    }
    val pickPhotoLauncher = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) viewModel.handlePickedAttachment(uri, "image/jpeg")
    }
    val onPickFile: () -> Unit = {
        runCatching { openDocumentLauncher.launch(arrayOf("application/pdf", "image/*", "text/plain")) }
    }
    val onPickPhoto: () -> Unit = {
        runCatching {
            pickPhotoLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
    }

    TonaAppTheme(themeMode = state.themeMode, language = state.language) {
        if (state.isInitializing) {
            Box(
                modifier = Modifier.fillMaxSize().background(TonaTheme.colors.sheet),
                contentAlignment = Alignment.Center,
            ) {
                TonaAppIconTile(tileSize = 56.dp)
            }
            return@TonaAppTheme
        }
        if (state.isLocked) {
            BiometricLockScreen(
                errorText = state.biometricError,
                onUnlock = onRequestBiometricUnlock,
                onSignOut = { viewModel.signOut(false) },
            )
            return@TonaAppTheme
        }
        AppContentRouter(
            state = state,
            viewModel = viewModel,
            isTablet = isTablet,
            onPickFile = onPickFile,
            onPickPhoto = onPickPhoto,
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun AppContentRouter(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    onPickFile: () -> Unit,
    onPickPhoto: () -> Unit,
) {
    var showQrScanner by rememberSaveable { mutableStateOf(false) }
    var showDocScanner by rememberSaveable { mutableStateOf(false) }
    var showVoiceSheet by rememberSaveable { mutableStateOf(false) }
    var zoomDocId by rememberSaveable { mutableStateOf<String?>(null) }

    val activeDoc = state.activeDocument
    val showDocZoom = zoomDocId != null && activeDoc?.id == zoomDocId
    val overlayBlocked = state.showOnboarding || state.authRevoked
    LaunchedEffect(state.showOnboarding, state.authRevoked, state.server.baseUrl, state.offlineDemo) {
        showDocScanner = false
        showVoiceSheet = false
        zoomDocId = null
    }
    LaunchedEffect(activeDoc?.id) {
        if (zoomDocId != null && (activeDoc == null || activeDoc.id != zoomDocId)) {
            zoomDocId = null
        }
    }

    BackHandler(enabled = showQrScanner || (!overlayBlocked && (showDocScanner || showDocZoom || showVoiceSheet))) {
        when {
            !overlayBlocked && showVoiceSheet -> showVoiceSheet = false
            !overlayBlocked && showDocZoom -> zoomDocId = null
            !overlayBlocked && showDocScanner -> showDocScanner = false
            showQrScanner -> showQrScanner = false
        }
    }

    when {
        showQrScanner -> QrScannerScreen(
            onCodeScanned = { raw -> showQrScanner = false; viewModel.pairWithUrl(raw) },
            onSimulateDemo = { showQrScanner = false; viewModel.enterOfflineDemo() },
            onCancel = { showQrScanner = false },
        )
        state.showOnboarding -> OnboardingScreen(
            state = state,
            onSelectLanguage = viewModel::setLanguage,
            onOpenQrScanner = { showQrScanner = true },
            onPairServer = { url, name -> viewModel.pairWithUrl(url, name) },
            onEnterOfflineDemo = viewModel::enterOfflineDemo,
        )
        showDocScanner && !state.authRevoked -> DocumentScannerScreen(
            onSaveScan = { name, bytes -> showDocScanner = false; viewModel.uploadCapturedDocument(name, bytes) },
            onCancel = { showDocScanner = false },
        )
        showDocZoom && !state.authRevoked && activeDoc != null -> {
            val preview by viewModel.docPreview.collectAsStateWithLifecycle()
            DocumentZoomViewer(
                doc = activeDoc,
                previewBytes = preview?.takeIf { it.docId == activeDoc.id }?.bytes,
                onClose = { zoomDocId = null },
            )
        }
        else -> key(state.server.baseUrl, state.offlineDemo) {
            AdaptiveMainShell(
                state = state,
                viewModel = viewModel,
                isTablet = isTablet,
                callbacks = ShellCallbacks(
                    onOpenDrawer = {},
                    onOpenVoiceSheet = { showVoiceSheet = true },
                    onOpenDocScanner = { showDocScanner = true },
                    onOpenDocZoom = { zoomDocId = state.activeDocument?.id },
                    onPickFile = onPickFile,
                    onPickPhoto = onPickPhoto,
                ),
            )
        }
    }

    if (showVoiceSheet && !overlayBlocked) {
        VoiceDictationOverlay(
            offlineDemo = state.offlineDemo,
            viewModel = viewModel,
            onDismiss = { showVoiceSheet = false },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VoiceDictationOverlay(
    offlineDemo: Boolean,
    viewModel: TonaAppViewModel,
    onDismiss: () -> Unit,
) {
    ModalBottomSheet(onDismissRequest = onDismiss, containerColor = TonaTheme.colors.sheet) {
        VoiceDictationSheetContent(
            offlineDemo = offlineDemo,
            onTranscribe = { wav -> viewModel.transcribeVoice(wav) },
            onSendTranscript = { txt -> onDismiss(); viewModel.sendChatMessage(txt) },
            onCancel = onDismiss,
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun AdaptiveMainShell(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    callbacks: ShellCallbacks,
) {
    val colors = TonaTheme.colors
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }

    val hasDetailOpen = !isTablet && (
        (state.activeTab == MainTab.TODOS && state.activeTodoId != null) ||
            (state.activeTab == MainTab.DOCS && state.activeDocId != null) ||
            (state.activeTab == MainTab.NOTES && state.activeNoteId != null)
        )
    BackHandler(enabled = drawerState.isOpen || state.canvasOpen || hasDetailOpen) {
        when {
            drawerState.isOpen -> scope.launch { drawerState.close() }
            state.canvasOpen -> viewModel.setCanvasOpen(false)
            state.activeTab == MainTab.TODOS && state.activeTodoId != null -> viewModel.openTodo(null)
            state.activeTab == MainTab.DOCS && state.activeDocId != null -> viewModel.openDocument(null)
            state.activeTab == MainTab.NOTES && state.activeNoteId != null -> viewModel.openNote(null)
        }
    }

    LaunchedEffect(state.statusBanner, state.errorMessage) {
        val msg = state.statusBanner ?: state.errorMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.clearBanner()
    }
    val rejectedNotice = state.syncStatus.rejectedNotices.firstOrNull()
    val rejectedText = rejectedNotice?.let { stringResource(R.string.sync_rejected_op_notice, it) }
    LaunchedEffect(rejectedText) {
        val msg = rejectedText ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.dismissRejectedNotices()
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        gesturesEnabled = state.activeTab == MainTab.CHAT,
        drawerContent = {
            ChatsDrawerContent(
                chats = state.chats,
                activeChatId = state.activeChatId,
                onSelectChat = { id -> viewModel.selectChat(id); scope.launch { drawerState.close() } },
                onNewChat = { viewModel.startNewChat(); scope.launch { drawerState.close() } },
                onClose = { scope.launch { drawerState.close() } },
            )
        },
    ) {
        Scaffold(
            containerColor = colors.sheet,
            snackbarHost = { SnackbarHost(snackbarHostState) },
            bottomBar = { if (!isTablet) TonaBottomBar(state.activeTab, viewModel::selectTab) },
        ) { innerPadding ->
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .consumeWindowInsets(innerPadding)
                    .imePadding(),
            ) {
                if (isTablet) {
                    TonaNavRail(state.activeTab, viewModel::selectTab)
                    VerticalDivider(color = colors.line)
                }
                Column(modifier = Modifier.weight(1f).fillMaxHeight()) {
                    if (state.offlineDemo) OfflineDemoBanner(onConnectClick = viewModel::openOnboarding)
                    if (state.authRevoked) AuthRevokedBanner(onRepairClick = viewModel::openOnboarding)
                    CompatibilityBanner(compatibility = state.compatibility)
                    SyncStatusBanner(status = state.syncStatus, onSyncNow = viewModel::syncNow)
                    state.syncStatus.conflictCopies.firstOrNull()?.let { conflictPath ->
                        ConflictCopyBanner(conflictPath = conflictPath, onDismiss = viewModel::dismissConflictNotice)
                    }
                    ActiveTabContent(
                        state = state,
                        viewModel = viewModel,
                        isTablet = isTablet,
                        callbacks = callbacks.copy(onOpenDrawer = { scope.launch { drawerState.open() } }),
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }
    }

    if (!isTablet && state.canvasOpen) {
        ModalBottomSheet(
            onDismissRequest = { viewModel.setCanvasOpen(false) },
            containerColor = colors.shell,
        ) {
            Box(modifier = Modifier.height(540.dp)) {
                CanvasPaneContent(
                    widgets = state.activeChat?.widgets.orEmpty(),
                    onUpdateCalculator = viewModel::updateCalculatorExpression,
                    onClose = { viewModel.setCanvasOpen(false) },
                )
            }
        }
    }
}

private data class NavDest(val tab: MainTab, val labelRes: Int, val icon: ImageVector)

private val NAV_DESTINATIONS = listOf(
    NavDest(MainTab.CHAT, R.string.tab_chat, Icons.AutoMirrored.Outlined.Chat),
    NavDest(MainTab.TODOS, R.string.tab_todos, Icons.Outlined.CheckBox),
    NavDest(MainTab.DOCS, R.string.tab_docs, Icons.Outlined.Folder),
    NavDest(MainTab.NOTES, R.string.tab_notes, Icons.Outlined.Description),
    NavDest(MainTab.SETTINGS, R.string.tab_settings, Icons.Outlined.Settings),
)

@Composable
private fun TonaBottomBar(activeTab: MainTab, onSelectTab: (MainTab) -> Unit) {
    val colors = TonaTheme.colors
    NavigationBar(containerColor = colors.subpane) {
        NAV_DESTINATIONS.forEach { dest ->
            NavigationBarItem(
                modifier = Modifier.testTag(TestTags.navTab(dest.tab)),
                selected = activeTab == dest.tab,
                onClick = { onSelectTab(dest.tab) },
                icon = { Icon(dest.icon, contentDescription = stringResource(dest.labelRes)) },
                label = { Text(stringResource(dest.labelRes), fontSize = 11.sp, maxLines = 1) },
                colors = NavigationBarItemDefaults.colors(
                    selectedIconColor = colors.accent,
                    selectedTextColor = colors.ink,
                    indicatorColor = colors.activeSoft,
                    unselectedIconColor = colors.muted,
                    unselectedTextColor = colors.muted,
                ),
            )
        }
    }
}

@Composable
private fun TonaNavRail(activeTab: MainTab, onSelectTab: (MainTab) -> Unit) {
    val colors = TonaTheme.colors
    NavigationRail(containerColor = colors.subpane) {
        Spacer(Modifier.height(12.dp))
        NAV_DESTINATIONS.forEach { dest ->
            NavigationRailItem(
                modifier = Modifier.testTag(TestTags.navTab(dest.tab)),
                selected = activeTab == dest.tab,
                onClick = { onSelectTab(dest.tab) },
                icon = { Icon(dest.icon, contentDescription = stringResource(dest.labelRes)) },
                label = { Text(stringResource(dest.labelRes), fontSize = 11.sp) },
                colors = NavigationRailItemDefaults.colors(
                    selectedIconColor = colors.accent,
                    selectedTextColor = colors.ink,
                    indicatorColor = colors.activeSoft,
                    unselectedIconColor = colors.muted,
                    unselectedTextColor = colors.muted,
                ),
            )
        }
    }
}

@Composable
private fun BiometricLockScreen(
    errorText: String?,
    onUnlock: () -> Unit,
    onSignOut: () -> Unit = {},
) {
    val colors = TonaTheme.colors
    LaunchedEffect(Unit) { onUnlock() }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(colors.sheet)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        TonaAppIconTile(tileSize = 56.dp)
        Spacer(Modifier.height(16.dp))
        Text(
            text = stringResource(R.string.biometric_locked_title),
            color = colors.ink,
            fontSize = 18.sp,
            fontWeight = FontWeight.SemiBold,
        )
        errorText?.let {
            Spacer(Modifier.height(8.dp))
            Text(text = it, color = colors.danger, fontSize = 13.sp)
        }
        Spacer(Modifier.height(16.dp))
        Button(
            onClick = onUnlock,
            shape = RoundedCornerShape(8.dp),
            colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
        ) {
            Text(text = stringResource(R.string.biometric_unlock_cta))
        }
        if (errorText != null) {
            Spacer(Modifier.height(8.dp))
            TextButton(
                onClick = onSignOut,
                modifier = Modifier.testTag(TestTags.BIOMETRIC_LOCK_SIGN_OUT),
            ) {
                Text(text = stringResource(R.string.sign_out_disconnect), color = colors.danger)
            }
        }
    }
}
