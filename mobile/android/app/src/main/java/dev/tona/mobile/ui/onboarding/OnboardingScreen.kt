// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.onboarding

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.OpenInNew
import androidx.compose.material.icons.outlined.Computer
import androidx.compose.material.icons.outlined.Dns
import androidx.compose.material.icons.outlined.QrCodeScanner
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.DiscoveredServer
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.TonaAppIconTile
import dev.tona.mobile.ui.components.TonaSegmentedControl
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun OnboardingScreen(
    state: TonaUiState,
    onSelectLanguage: (AppLanguage) -> Unit,
    onOpenQrScanner: () -> Unit,
    onPairServer: (url: String, name: String?) -> Unit,
    onEnterOfflineDemo: () -> Unit,
) {
    val colors = TonaTheme.colors
    var manualOpen by rememberSaveable { mutableStateOf(false) }
    var manualUrl by rememberSaveable { mutableStateOf("") }
    val servers = state.discoveredServers

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(colors.sheet)
            .statusBarsPadding()
            .navigationBarsPadding()
            .imePadding(),
        contentAlignment = Alignment.TopCenter,
    ) {
        Column(
            modifier = Modifier
                .widthIn(max = 460.dp)
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 24.dp, vertical = 28.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            OnboardingHero(state.language, onSelectLanguage)
            ScanQrPrimaryButton(busy = state.isBusy, onClick = onOpenQrScanner)
            val noticeMessage = state.errorMessage?.takeIf { it.isNotBlank() }
                ?: if (state.authRevoked) stringResource(R.string.auth_revoked_notice) else null
            noticeMessage?.let {
                Spacer(Modifier.height(12.dp))
                OnboardingErrorNotice(it)
            }
            if (servers.isNotEmpty()) {
                DiscoveredServersSection(servers = servers, onPairServer = onPairServer)
            }
            if (manualOpen) {
                Spacer(Modifier.height(12.dp))
                ManualUrlCard(
                    value = manualUrl,
                    onValueChange = { manualUrl = it },
                    onConnect = { onPairServer(manualUrl, null) },
                    busy = state.isBusy,
                )
            }
            Spacer(Modifier.weight(1f, fill = true))
            OnboardingFooter(
                onToggleManual = { manualOpen = !manualOpen },
                onEnterDemo = onEnterOfflineDemo,
            )
        }
    }
}

@Composable
private fun OnboardingHero(
    language: AppLanguage,
    onSelectLanguage: (AppLanguage) -> Unit,
) {
    val colors = TonaTheme.colors
    TonaAppIconTile(tileSize = 56.dp)
    Spacer(Modifier.height(14.dp))
    Text(
        text = stringResource(R.string.onboarding_welcome),
        color = colors.ink,
        fontSize = 22.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = (-0.4).sp,
        textAlign = TextAlign.Center,
    )
    Spacer(Modifier.height(4.dp))
    Text(
        text = stringResource(R.string.onboarding_subtitle),
        color = colors.muted,
        fontSize = 13.5.sp,
        textAlign = TextAlign.Center,
        modifier = Modifier.widthIn(max = 300.dp),
    )
    Spacer(Modifier.height(20.dp))
    TonaSegmentedControl(
        options = listOf(
            AppLanguage.EN to stringResource(R.string.language_english),
            AppLanguage.DE to stringResource(R.string.language_german),
        ),
        selected = language,
        onSelect = onSelectLanguage,
        optionTag = TestTags::settingsLanguage,
    )
    Spacer(Modifier.height(20.dp))
}

@Composable
private fun ScanQrPrimaryButton(busy: Boolean, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Button(
        onClick = onClick,
        modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
        shape = RoundedCornerShape(8.dp),
        colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
        enabled = !busy,
    ) {
        Icon(Icons.Outlined.QrCodeScanner, null, modifier = Modifier.size(18.dp))
        Spacer(Modifier.size(8.dp))
        Text(stringResource(R.string.scan_qr_code), fontSize = 14.sp, fontWeight = FontWeight.Medium)
    }
    if (busy) {
        Spacer(Modifier.height(12.dp))
        CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.dp, color = colors.accent)
    }
}

@Composable
private fun DiscoveredServersSection(
    servers: List<DiscoveredServer>,
    onPairServer: (String, String?) -> Unit,
) {
    val colors = TonaTheme.colors
    Spacer(Modifier.height(24.dp))
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.Start,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.discovered_on_lan), color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
    }
    Spacer(Modifier.height(8.dp))
    HorizontalDivider(color = colors.lineSubtle)
    servers.forEach { srv ->
        DiscoveredServerRow(srv) { onPairServer(srv.baseUrl, srv.name) }
        HorizontalDivider(color = colors.lineSubtle)
    }
}

@Composable
private fun OnboardingFooter(onToggleManual: () -> Unit, onEnterDemo: () -> Unit) {
    val colors = TonaTheme.colors
    val uriHandler = LocalUriHandler.current
    Spacer(Modifier.height(20.dp))
    TextButton(onClick = onToggleManual) {
        Text(stringResource(R.string.enter_server_manually), color = colors.accent, fontSize = 13.5.sp, fontWeight = FontWeight.Medium)
    }
    TextButton(onClick = onEnterDemo, modifier = Modifier.testTag(TestTags.ONBOARDING_DEMO_BUTTON)) {
        Text(stringResource(R.string.try_offline_demo), color = colors.muted, fontSize = 13.5.sp, fontWeight = FontWeight.Medium)
    }
    Spacer(Modifier.height(4.dp))
    TextButton(onClick = { runCatching { uriHandler.openUri(DESKTOP_SERVER_URL) } }) {
        Text(stringResource(R.string.get_server_github), color = colors.muted, fontSize = 12.5.sp)
        Spacer(Modifier.size(4.dp))
        Icon(Icons.AutoMirrored.Outlined.OpenInNew, null, tint = colors.muted, modifier = Modifier.size(13.dp))
    }
}

private const val DESKTOP_SERVER_URL = "https://github.com/tobias-nawa/tona/blob/main/docs/desktop-server.md"

@Composable
private fun DiscoveredServerRow(server: DiscoveredServer, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().clickable(onClick = onClick).padding(vertical = 12.dp, horizontal = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(
            modifier = Modifier.size(36.dp).clip(RoundedCornerShape(8.dp)).background(colors.surface),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                imageVector = if (server.transport == "HTTPS") Icons.Outlined.Dns else Icons.Outlined.Computer,
                contentDescription = null,
                tint = colors.inkSoft,
                modifier = Modifier.size(18.dp),
            )
        }
        Column(modifier = Modifier.weight(1f)) {
            Text(server.name, color = colors.ink, fontSize = 14.sp, fontWeight = FontWeight.Medium)
            Text("${server.hostLabel} · ${server.transport}", color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
        }
    }
}

@Composable
private fun ManualUrlCard(
    value: String,
    onValueChange: (String) -> Unit,
    onConnect: () -> Unit,
    busy: Boolean,
) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.subpane)
            .border(1.dp, colors.line, RoundedCornerShape(12.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        OutlinedTextField(
            value = value,
            onValueChange = onValueChange,
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
            placeholder = { Text(stringResource(R.string.server_url_placeholder), color = colors.faint, fontFamily = FontFamily.Monospace) },
        )
        Button(
            onClick = onConnect,
            modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
            shape = RoundedCornerShape(8.dp),
            colors = ButtonDefaults.buttonColors(containerColor = colors.cta, contentColor = colors.ctaInk),
            enabled = !busy && value.isNotBlank(),
        ) {
            Text(stringResource(R.string.connect))
        }
    }
}

@Composable
private fun OnboardingErrorNotice(message: String) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(IntrinsicSize.Min)
            .heightIn(min = 48.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.surface),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(modifier = Modifier.width(3.dp).fillMaxHeight().background(colors.danger))
        Text(message, color = colors.inkBody, fontSize = 13.sp, modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp))
    }
}
