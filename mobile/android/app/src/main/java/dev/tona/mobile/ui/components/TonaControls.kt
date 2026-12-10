// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CloudOff
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material.icons.outlined.Sync
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.CompatibilityState
import dev.tona.mobile.sync.CachedNote
import dev.tona.mobile.sync.SyncPhase
import dev.tona.mobile.sync.SyncStatus
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun localizedTimestampLabel(raw: String): String = when (raw) {
    "", CachedNote.LABEL_JUST_NOW -> stringResource(R.string.just_now)
    CachedNote.LABEL_RECENT -> stringResource(R.string.recent_label)
    CachedNote.LABEL_CURRENT -> stringResource(R.string.version_current)
    else -> raw
}

@Composable
fun <T> TonaSegmentedControl(
    options: List<Pair<T, String>>,
    selected: T,
    onSelect: (T) -> Unit,
    modifier: Modifier = Modifier,
    fillWidth: Boolean = false,
    optionTag: ((T) -> String)? = null,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(colors.surface)
            .padding(3.dp),
        horizontalArrangement = Arrangement.spacedBy(2.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        options.forEach { (value, label) ->
            val isSelected = value == selected
            val baseMod = if (fillWidth) Modifier.weight(1f) else Modifier
            val taggedMod = optionTag?.let { baseMod.testTag(it(value)) } ?: baseMod
            Box(
                modifier = taggedMod
                    .height(32.dp)
                    .then(
                        if (isSelected) {
                            Modifier.shadow(1.dp, RoundedCornerShape(7.dp))
                        } else {
                            Modifier
                        },
                    )
                    .clip(RoundedCornerShape(7.dp))
                    .background(if (isSelected) colors.sheet else colors.surface)
                    .clickable { onSelect(value) }
                    .padding(horizontal = 12.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = label,
                    color = if (isSelected) colors.ink else colors.muted,
                    fontSize = 13.sp,
                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

@Composable
fun OfflineDemoBanner(
    onConnectClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Column(modifier = modifier.fillMaxWidth().background(colors.surface)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = stringResource(R.string.demo_banner),
                color = colors.muted,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                text = stringResource(R.string.connect_server),
                color = colors.inkSoft,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .clickable(onClick = onConnectClick)
                    .padding(horizontal = 6.dp, vertical = 2.dp),
            )
        }
        HorizontalDivider(color = colors.lineSubtle)
    }
}

@Composable
fun SyncStatusBanner(
    status: SyncStatus,
    onSyncNow: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val showBanner = !status.isOnline ||
        status.totalPending > 0 ||
        status.phase is SyncPhase.Syncing ||
        status.phase is SyncPhase.Error
    if (!showBanner) return

    val colors = TonaTheme.colors
    val accentBar = when {
        status.phase is SyncPhase.Error -> colors.danger
        !status.isOnline -> colors.muted
        else -> colors.accent
    }
    val message = when (val phase = status.phase) {
        is SyncPhase.Syncing -> stringResource(R.string.sync_status_syncing)
        is SyncPhase.Error -> {
            val detail = phase.message.ifBlank { stringResource(R.string.sync_failed_default) }
            stringResource(R.string.sync_error_prefix, detail)
        }
        is SyncPhase.Offline -> if (status.totalPending > 0) {
            stringResource(R.string.sync_status_offline_pending, status.totalPending)
        } else {
            stringResource(R.string.sync_status_offline)
        }
        SyncPhase.Synced -> stringResource(R.string.sync_status_pending, status.totalPending)
    }

    Row(
        modifier = modifier
            .fillMaxWidth()
            .testTag(TestTags.OFFLINE_BANNER)
            .padding(horizontal = 16.dp, vertical = 4.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.surface),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(modifier = Modifier.width(3.dp).height(36.dp).background(accentBar))
        Row(
            modifier = Modifier.weight(1f).padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(
                modifier = Modifier.weight(1f),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = if (!status.isOnline) Icons.Outlined.CloudOff else Icons.Outlined.Sync,
                    contentDescription = null,
                    tint = accentBar,
                    modifier = Modifier.size(16.dp),
                )
                Text(
                    text = message,
                    color = colors.ink,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            if (status.isOnline && status.phase !is SyncPhase.Syncing) {
                Text(
                    text = stringResource(R.string.sync_now),
                    color = colors.accent,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .testTag(TestTags.SYNC_NOW_BUTTON)
                        .clip(RoundedCornerShape(4.dp))
                        .clickable(onClick = onSyncNow)
                        .padding(horizontal = 6.dp, vertical = 2.dp),
                )
            }
        }
    }
}

@Composable
fun ConflictCopyBanner(
    conflictPath: String,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .testTag(TestTags.CONFLICT_COPY_BANNER)
            .padding(horizontal = 16.dp, vertical = 4.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.activeSoft)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Row(
            modifier = Modifier.weight(1f),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(Icons.Outlined.WarningAmber, null, tint = colors.accent, modifier = Modifier.size(16.dp))
            Text(
                text = stringResource(R.string.sync_conflict_copy_notice, conflictPath),
                color = colors.ink,
                fontSize = 12.5.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
        Text(
            text = stringResource(R.string.dismiss),
            color = colors.accent,
            fontSize = 12.sp,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier
                .testTag(TestTags.CONFLICT_DISMISS_BUTTON)
                .clip(RoundedCornerShape(4.dp))
                .clickable(onClick = onDismiss)
                .padding(horizontal = 6.dp, vertical = 2.dp),
        )
    }
}

@Composable
fun HostOnlyDisabledNotice(
    tag: String,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .testTag(tag)
            .padding(horizontal = 12.dp, vertical = 8.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(colors.surface)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(Icons.Outlined.Info, null, tint = colors.muted, modifier = Modifier.size(16.dp))
        Text(
            text = stringResource(R.string.offline_host_required),
            color = colors.inkSoft,
            fontSize = 12.5.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

@Composable
fun CompatibilityBanner(
    compatibility: CompatibilityState,
    modifier: Modifier = Modifier,
) {
    val message = when (compatibility) {
        is CompatibilityState.ServerUpdateRequired -> stringResource(R.string.compat_server_update_required)
        is CompatibilityState.AppUpdateRequired -> stringResource(R.string.compat_app_update_required)
        else -> return
    }
    val colors = TonaTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .testTag(TestTags.COMPATIBILITY_BANNER)
            .padding(horizontal = 16.dp, vertical = 4.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.surface),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(modifier = Modifier.width(3.dp).height(40.dp).background(colors.danger))
        Row(
            modifier = Modifier.weight(1f).padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(Icons.Outlined.WarningAmber, null, tint = colors.danger, modifier = Modifier.size(16.dp))
            Text(
                text = message,
                color = colors.ink,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
fun AuthRevokedBanner(
    onRepairClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .testTag(TestTags.AUTH_REVOKED_BANNER)
            .padding(horizontal = 16.dp, vertical = 4.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.surface),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(modifier = Modifier.width(3.dp).height(40.dp).background(colors.danger))
        Row(
            modifier = Modifier.weight(1f).padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = stringResource(R.string.auth_revoked_notice),
                color = colors.ink,
                fontSize = 12.5.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            Text(
                text = stringResource(R.string.repair_device_action),
                color = colors.accent,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .clickable(onClick = onRepairClick)
                    .padding(horizontal = 6.dp, vertical = 2.dp),
            )
        }
    }
}
