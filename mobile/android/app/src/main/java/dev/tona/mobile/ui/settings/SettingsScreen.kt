// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.settings

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.OpenInNew
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.BuildConfig
import dev.tona.mobile.R
import dev.tona.mobile.data.ApiCompatibility
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.BiometricPolicy
import dev.tona.mobile.data.CompatibilityState
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.TonaSegmentedControl
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun SettingsScreen(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Column(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        Row(
            modifier = Modifier.fillMaxWidth().height(52.dp).padding(horizontal = 16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(stringResource(R.string.settings_heading), color = colors.ink, fontSize = 20.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp)
        }
        HorizontalDivider(color = colors.lineSubtle)

        Column(
            modifier = Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Column(modifier = Modifier.widthIn(max = 600.dp).fillMaxWidth()) {
                ServerSettingsSection(state, viewModel::openOnboarding)
                SyncSettingsSection(state, viewModel)
                DraftsSettingsSection(viewModel)
                SecuritySettingsSection(state, viewModel)
                PreferencesSettingsSection(state, viewModel)
                LegalSettingsSection()
                Spacer(Modifier.height(24.dp))
                Text(
                    text = stringResource(R.string.settings_version_footer, BuildConfig.VERSION_NAME),
                    color = colors.faint,
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth(),
                )
                Spacer(Modifier.height(24.dp))
            }
        }
    }
}

@Composable
private fun ServerSettingsSection(state: TonaUiState, onSwitchServer: () -> Unit) {
    val colors = TonaTheme.colors
    var confirmSwitch by remember { mutableStateOf(false) }
    // Pairing another server resets the local store, so unsynced work needs an explicit go-ahead.
    val pendingCount = if (state.offlineDemo) 0 else state.syncStatus.totalPending
    SectionLabel(stringResource(R.string.settings_server))
    Column(modifier = Modifier.padding(vertical = 10.dp)) {
        Text(state.server.name, color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        val modeRes = when {
            state.offlineDemo -> R.string.connected_demo
            state.server.transport.equals("HTTPS", ignoreCase = true) ||
                state.server.baseUrl.startsWith("https://", ignoreCase = true) -> R.string.connected_https
            else -> R.string.connected_lan
        }
        val mode = stringResource(modeRes)
        val subtitle = if (state.offlineDemo || state.server.hostLabel.isBlank()) mode else "${state.server.hostLabel} · $mode"
        Text(subtitle, color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
    }
    HorizontalDivider(color = colors.lineSubtle)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.SETTINGS_SWITCH_SERVER)
            .clickable { if (pendingCount > 0) confirmSwitch = true else onSwitchServer() }
            .padding(vertical = 14.dp),
    ) {
        Text(stringResource(R.string.switch_server), color = colors.accent, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
    }
    HorizontalDivider(color = colors.lineSubtle)
    if (confirmSwitch) {
        SwitchServerConfirmDialog(
            pendingCount = pendingCount,
            onDismiss = { confirmSwitch = false },
            onConfirm = { confirmSwitch = false; onSwitchServer() },
        )
    }
}

@Composable
private fun SwitchServerConfirmDialog(pendingCount: Int, onDismiss: () -> Unit, onConfirm: () -> Unit) {
    val colors = TonaTheme.colors
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = colors.sheet,
        title = { Text(stringResource(R.string.switch_server), color = colors.ink, fontWeight = FontWeight.SemiBold) },
        text = { Text(stringResource(R.string.switch_server_pending_message, pendingCount), color = colors.inkBody, fontSize = 14.sp) },
        confirmButton = {
            TextButton(onClick = onConfirm, modifier = Modifier.testTag(TestTags.SETTINGS_SWITCH_SERVER_CONFIRM)) {
                Text(stringResource(R.string.switch_server_confirm_action), color = colors.danger, fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss, modifier = Modifier.testTag(TestTags.SETTINGS_SWITCH_SERVER_CANCEL)) {
                Text(stringResource(R.string.cancel), color = colors.inkSoft)
            }
        },
    )
}

@Composable
private fun SyncSettingsSection(state: TonaUiState, viewModel: TonaAppViewModel) {
    val colors = TonaTheme.colors
    SectionLabel(stringResource(R.string.settings_sync))
    val degraded = state.compatibility as? CompatibilityState.Degraded
    if (degraded != null && ApiCompatibility.CAP_SYNC_V1 in degraded.missingCapabilities) {
        Text(
            text = stringResource(R.string.compat_degraded_sync),
            color = colors.muted,
            fontSize = 12.5.sp,
            modifier = Modifier.testTag(TestTags.DEGRADED_SYNC_NOTICE).padding(vertical = 6.dp),
        )
        HorizontalDivider(color = colors.lineSubtle)
    } else if (degraded != null && ApiCompatibility.CAP_DEVICE_TOKENS_V1 in degraded.missingCapabilities) {
        Text(
            text = stringResource(R.string.compat_degraded_device_tokens),
            color = colors.muted,
            fontSize = 12.5.sp,
            modifier = Modifier.testTag(TestTags.DEGRADED_SYNC_NOTICE).padding(vertical = 6.dp),
        )
        HorizontalDivider(color = colors.lineSubtle)
    }
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.settings_offline_mode), color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
            Text(
                text = stringResource(R.string.settings_pending_changes, state.syncStatus.totalPending),
                color = colors.muted,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
            )
        }
        Switch(
            modifier = Modifier.testTag(TestTags.SETTINGS_OFFLINE_TOGGLE),
            checked = !state.syncStatus.isOnline,
            onCheckedChange = { offline -> viewModel.setOfflineOverride(if (offline) true else null) },
            colors = SwitchDefaults.colors(
                checkedThumbColor = colors.sheet,
                checkedTrackColor = colors.accent,
                uncheckedThumbColor = colors.sheet,
                uncheckedTrackColor = colors.lineStrong,
            ),
        )
    }
    HorizontalDivider(color = colors.lineSubtle)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.SETTINGS_SYNC_NOW)
            .clickable(enabled = state.syncStatus.isOnline) { viewModel.syncNow() }
            .padding(vertical = 14.dp),
    ) {
        Text(
            text = stringResource(R.string.sync_now),
            color = if (state.syncStatus.isOnline) colors.accent else colors.muted,
            fontSize = 14.5.sp,
            fontWeight = FontWeight.Medium,
        )
    }
    HorizontalDivider(color = colors.lineSubtle)
}

private enum class SignOutConfirmMode {
    LOCAL_DEVICE,
    ALL_DEVICES,
}

@Composable
private fun SecuritySettingsSection(state: TonaUiState, viewModel: TonaAppViewModel) {
    val colors = TonaTheme.colors
    val context = LocalContext.current
    var pendingConfirm by remember { mutableStateOf<SignOutConfirmMode?>(null) }
    val signOutEnabled = !state.isBusy
    val signOutColor = if (signOutEnabled) colors.danger else colors.muted
    SectionLabel(stringResource(R.string.settings_security))
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.biometric_unlock), color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        Switch(
            modifier = Modifier.testTag(TestTags.SETTINGS_BIOMETRIC_TOGGLE),
            checked = state.biometricEnabled,
            onCheckedChange = { enabled ->
                if (enabled) {
                    viewModel.setBiometricEnabled(true, canAuthenticateStatus = BiometricPolicy.checkAvailability(context))
                } else {
                    viewModel.setBiometricEnabled(false)
                }
            },
            colors = SwitchDefaults.colors(
                checkedThumbColor = colors.sheet,
                checkedTrackColor = colors.accent,
                uncheckedThumbColor = colors.sheet,
                uncheckedTrackColor = colors.lineStrong,
            ),
        )
    }
    HorizontalDivider(color = colors.lineSubtle)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.SETTINGS_SIGN_OUT)
            .clickable(enabled = signOutEnabled) { pendingConfirm = SignOutConfirmMode.LOCAL_DEVICE }
            .padding(vertical = 14.dp),
    ) {
        Text(stringResource(R.string.sign_out_disconnect), color = signOutColor, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
    }
    HorizontalDivider(color = colors.lineSubtle)
    if (!state.offlineDemo) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .testTag(TestTags.SETTINGS_SIGN_OUT_ALL)
                .clickable(enabled = signOutEnabled) { pendingConfirm = SignOutConfirmMode.ALL_DEVICES }
                .padding(vertical = 14.dp),
        ) {
            Text(stringResource(R.string.sign_out_all_devices), color = signOutColor, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        }
        HorizontalDivider(color = colors.lineSubtle)
    }
    pendingConfirm?.let { mode ->
        SignOutConfirmDialog(
            mode = mode,
            pendingCount = state.syncStatus.totalPending,
            enabled = signOutEnabled,
            onDismiss = { pendingConfirm = null },
            onConfirm = {
                pendingConfirm = null
                viewModel.signOut(mode == SignOutConfirmMode.ALL_DEVICES)
            },
        )
    }
}

@Composable
private fun SignOutConfirmDialog(
    mode: SignOutConfirmMode,
    pendingCount: Int,
    enabled: Boolean,
    onDismiss: () -> Unit,
    onConfirm: () -> Unit,
) {
    val colors = TonaTheme.colors
    val isAll = mode == SignOutConfirmMode.ALL_DEVICES
    val titleRes = if (isAll) R.string.sign_out_all_devices else R.string.sign_out_disconnect
    val confirmLabelRes = if (isAll) R.string.sign_out_all_devices else R.string.sign_out_confirm_action
    val message = when {
        isAll && pendingCount > 0 -> stringResource(R.string.sign_out_all_confirm_pending_message, pendingCount)
        isAll -> stringResource(R.string.sign_out_all_confirm_message)
        pendingCount > 0 -> stringResource(R.string.sign_out_confirm_pending_message, pendingCount)
        else -> stringResource(R.string.sign_out_confirm_message)
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = colors.sheet,
        title = { Text(stringResource(titleRes), color = colors.ink, fontWeight = FontWeight.SemiBold) },
        text = { Text(message, color = colors.inkBody, fontSize = 14.sp) },
        confirmButton = {
            TextButton(
                onClick = onConfirm,
                enabled = enabled,
                modifier = Modifier.testTag(TestTags.SETTINGS_SIGN_OUT_CONFIRM),
            ) {
                Text(stringResource(confirmLabelRes), color = if (enabled) colors.danger else colors.muted, fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = {
            TextButton(
                onClick = onDismiss,
                modifier = Modifier.testTag(TestTags.SETTINGS_SIGN_OUT_CANCEL),
            ) {
                Text(stringResource(R.string.cancel), color = colors.inkSoft)
            }
        },
    )
}

@Composable
private fun PreferencesSettingsSection(state: TonaUiState, viewModel: TonaAppViewModel) {
    val colors = TonaTheme.colors
    SectionLabel(stringResource(R.string.settings_preferences))
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.language), color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        TonaSegmentedControl(
            options = listOf(
                AppLanguage.EN to stringResource(R.string.language_english),
                AppLanguage.DE to stringResource(R.string.language_german),
            ),
            selected = state.language,
            onSelect = viewModel::setLanguage,
            optionTag = TestTags::settingsLanguage,
        )
    }
    HorizontalDivider(color = colors.lineSubtle)
    Column(modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(stringResource(R.string.appearance), color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        TonaSegmentedControl(
            options = listOf(
                AppThemeMode.SYSTEM to stringResource(R.string.theme_system),
                AppThemeMode.LIGHT to stringResource(R.string.theme_light),
                AppThemeMode.DARK to stringResource(R.string.theme_dark),
            ),
            selected = state.themeMode,
            onSelect = viewModel::setThemeMode,
            fillWidth = true,
            modifier = Modifier.fillMaxWidth(),
            optionTag = TestTags::settingsTheme,
        )
    }
    HorizontalDivider(color = colors.lineSubtle)
}

@Composable
private fun LegalSettingsSection() {
    val colors = TonaTheme.colors
    val uriHandler = LocalUriHandler.current
    SectionLabel(stringResource(R.string.settings_legal))
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.SETTINGS_PRIVACY_POLICY)
            .clickable { runCatching { uriHandler.openUri(PRIVACY_POLICY_URL) } }
            .padding(vertical = 14.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.privacy_policy), color = colors.accent, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        Icon(Icons.AutoMirrored.Outlined.OpenInNew, null, tint = colors.muted, modifier = Modifier.size(16.dp))
    }
    HorizontalDivider(color = colors.lineSubtle)
}

@Composable
internal fun SectionLabel(text: String) {
    Text(
        text = text,
        color = TonaTheme.colors.muted,
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(top = 18.dp, bottom = 6.dp),
    )
}

internal const val PRIVACY_POLICY_URL = "https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md"
