// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowForward
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
internal fun ChatComposer(
    value: String,
    enabled: Boolean = true,
    onValueChange: (String) -> Unit,
    onAttach: () -> Unit,
    onVoice: () -> Unit,
    onSend: () -> Unit,
) {
    val colors = TonaTheme.colors
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(colors.sheet)
            .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .alpha(if (enabled) 1f else 0.55f)
                .clip(RoundedCornerShape(16.dp))
                .background(colors.sheet)
                .border(1.dp, colors.lineStrong, RoundedCornerShape(16.dp))
                .padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            IconButton(onClick = onAttach, modifier = Modifier.size(36.dp)) {
                Icon(
                    imageVector = Icons.Outlined.Add,
                    contentDescription = stringResource(R.string.attach_title),
                    tint = colors.inkSoft,
                    modifier = Modifier.size(20.dp),
                )
            }
            Box(modifier = Modifier.weight(1f)) {
                if (value.isEmpty()) {
                    Text(
                        text = stringResource(R.string.chat_placeholder),
                        color = colors.faint,
                        fontSize = 15.5.sp,
                    )
                }
                BasicTextField(
                    value = value,
                    onValueChange = onValueChange,
                    enabled = enabled,
                    singleLine = true,
                    textStyle = TextStyle(color = colors.ink, fontSize = 15.5.sp),
                    cursorBrush = SolidColor(colors.accent),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = { if (enabled) onSend() }),
                    modifier = Modifier.fillMaxWidth().testTag(TestTags.CHAT_INPUT_FIELD),
                )
            }
            IconButton(
                onClick = onVoice,
                enabled = enabled,
                modifier = Modifier.size(36.dp).testTag(TestTags.CHAT_VOICE_BUTTON),
            ) {
                Icon(
                    imageVector = Icons.Outlined.Mic,
                    contentDescription = stringResource(R.string.voice_dictation),
                    tint = colors.inkSoft,
                    modifier = Modifier.size(20.dp),
                )
            }
            val canSend = enabled && value.isNotBlank()
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .testTag(TestTags.CHAT_SEND_BUTTON)
                    .clip(RoundedCornerShape(8.dp))
                    .background(if (canSend) colors.cta else colors.surface)
                    .clickable(enabled = canSend, onClick = onSend),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = Icons.Outlined.ArrowUpward,
                    contentDescription = stringResource(R.string.send),
                    tint = if (canSend) colors.ctaInk else colors.faint,
                    modifier = Modifier.size(18.dp),
                )
            }
        }
    }
}

@Composable
internal fun AttachBottomSheetContent(
    onScanDoc: () -> Unit,
    onPickFile: () -> Unit,
    onPickPhoto: () -> Unit,
    onBrowseFiles: () -> Unit,
) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(
            text = stringResource(R.string.attach_title),
            color = colors.ink,
            fontSize = 16.sp,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.padding(bottom = 8.dp),
        )
        HorizontalDivider(color = colors.lineSubtle)
        AttachSheetRow(label = stringResource(R.string.attach_scan), onClick = onScanDoc)
        HorizontalDivider(color = colors.lineSubtle)
        AttachSheetRow(label = stringResource(R.string.attach_pick_file), onClick = onPickFile)
        HorizontalDivider(color = colors.lineSubtle)
        AttachSheetRow(label = stringResource(R.string.attach_pick_photo), onClick = onPickPhoto)
        HorizontalDivider(color = colors.lineSubtle)
        AttachSheetRow(label = stringResource(R.string.attach_browse), onClick = onBrowseFiles)
        Spacer(Modifier.height(20.dp))
    }
}

@Composable
private fun AttachSheetRow(label: String, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(vertical = 14.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(text = label, color = colors.inkBody, fontSize = 14.5.sp)
        Icon(
            imageVector = Icons.AutoMirrored.Outlined.ArrowForward,
            contentDescription = null,
            tint = colors.muted,
            modifier = Modifier.size(16.dp),
        )
    }
}
