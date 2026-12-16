// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.sync.DraftEntry
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.TonaTheme

/** Lists text that could not be queued or was rejected, so nothing the user typed is lost silently. */
@Composable
internal fun DraftsSettingsSection(viewModel: TonaAppViewModel) {
    val drafts = viewModel.drafts.collectAsState(initial = emptyList()).value
    if (drafts.isEmpty()) return
    SectionLabel(stringResource(R.string.settings_drafts))
    drafts.forEach { draft -> DraftRow(draft, onDiscard = { viewModel.discardDraft(draft.id) }) }
}

@Composable
private fun DraftRow(draft: DraftEntry, onDiscard: () -> Unit) {
    val colors = TonaTheme.colors
    val clipboard = LocalClipboardManager.current
    Column(modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(draft.entityId, color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace, maxLines = 1, overflow = TextOverflow.Ellipsis)
        Text(draft.text, color = colors.ink, fontSize = 14.sp, maxLines = 4, overflow = TextOverflow.Ellipsis)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            TextButton(
                onClick = { clipboard.setText(AnnotatedString(draft.text)) },
                modifier = Modifier.testTag(TestTags.SETTINGS_DRAFT_COPY),
            ) { Text(stringResource(R.string.draft_copy), color = colors.accent) }
            TextButton(
                onClick = onDiscard,
                modifier = Modifier.testTag(TestTags.SETTINGS_DRAFT_DISCARD),
            ) { Text(stringResource(R.string.draft_discard), color = colors.muted) }
        }
    }
    HorizontalDivider(color = colors.lineSubtle)
}
