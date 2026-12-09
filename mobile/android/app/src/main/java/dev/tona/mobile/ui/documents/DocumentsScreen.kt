// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.documents

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CloudUpload
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.DocumentScanner
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.sync.PendingUpload
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun DocumentsScreen(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    onOpenScanner: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val folders = remember(state.documents) { listOf("all") + state.documents.map { it.folder }.distinct() }
    val filtered = remember(state.documents, state.selectedDocFolder) {
        if (state.selectedDocFolder == "all") state.documents else state.documents.filter { it.folder == state.selectedDocFolder }
    }

    Box(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        Column(modifier = Modifier.fillMaxSize()) {
            DocumentsHeader(state.documents.size)
            HorizontalDivider(color = colors.lineSubtle)
            FolderFilterStrip(folders, state.selectedDocFolder, viewModel::setDocFolder)
            HorizontalDivider(color = colors.lineSubtle)
            LazyColumn(
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 4.dp),
            ) {
                if (state.pendingUploads.isNotEmpty()) {
                    item(key = "pending-uploads-header") {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .testTag(TestTags.PENDING_UPLOADS_SECTION)
                                .padding(top = 12.dp, bottom = 6.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(stringResource(R.string.pending_uploads_heading), color = colors.accent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                            Text(state.pendingUploads.size.toString(), color = colors.accent, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                        }
                    }
                    items(state.pendingUploads, key = { "upload-${it.id}" }) { upload ->
                        PendingUploadRow(upload)
                        HorizontalDivider(color = colors.lineSubtle)
                    }
                }
                items(filtered, key = { it.id }) { doc ->
                    DocumentListRow(doc, doc.id == state.activeDocId) { viewModel.openDocument(doc.id) }
                    HorizontalDivider(color = colors.lineSubtle)
                }
                item { Spacer(Modifier.height(84.dp)) }
            }
        }
        ExtendedFloatingActionButton(
            onClick = onOpenScanner,
            containerColor = colors.cta,
            contentColor = colors.ctaInk,
            shape = RoundedCornerShape(16.dp),
            icon = { Icon(Icons.Outlined.DocumentScanner, null, modifier = Modifier.size(20.dp)) },
            text = { Text(stringResource(R.string.scan), fontWeight = FontWeight.SemiBold) },
            modifier = Modifier.align(Alignment.BottomEnd).padding(16.dp).testTag(TestTags.DOC_SCAN_FAB),
        )
    }
}

@Composable
private fun PendingUploadRow(upload: PendingUpload) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.pendingUploadRow(upload.id))
            .background(colors.subpane)
            .padding(vertical = 10.dp, horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(
            modifier = Modifier.size(36.dp).clip(RoundedCornerShape(8.dp)).background(colors.activeSoft),
            contentAlignment = Alignment.Center,
        ) {
            Icon(Icons.Outlined.CloudUpload, null, tint = colors.accent, modifier = Modifier.size(18.dp))
        }
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(upload.filename, color = colors.ink, fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(stringResource(R.string.upload_queued_badge), color = colors.accent, fontSize = 12.sp, fontWeight = FontWeight.Medium)
        }
    }
}

@Composable
private fun DocumentsHeader(count: Int) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().height(52.dp).padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(stringResource(R.string.documents_heading), color = colors.ink, fontSize = 20.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp)
        Text(count.toString(), color = colors.muted, fontSize = 13.sp, fontFamily = FontFamily.Monospace)
    }
}

@Composable
private fun FolderFilterStrip(
    folders: List<String>,
    selectedFolder: String,
    onSelect: (String) -> Unit,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        folders.forEach { folder ->
            val active = folder == selectedFolder
            val label = if (folder == "all") stringResource(R.string.all_documents) else folder
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(999.dp))
                    .background(if (active) colors.activeSoft else colors.surface)
                    .border(1.dp, if (active) colors.accent else colors.surface, RoundedCornerShape(999.dp))
                    .clickable { onSelect(folder) }
                    .padding(horizontal = 12.dp, vertical = 6.dp),
            ) {
                Text(label, color = if (active) colors.accent else colors.inkSoft, fontSize = 12.5.sp, fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium)
            }
        }
    }
}

@Composable
private fun DocumentListRow(doc: DocumentItem, selected: Boolean, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.docRow(doc.id))
            .background(if (selected) colors.activeSoft else colors.sheet)
            .clickable(onClick = onClick)
            .padding(vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(
            modifier = Modifier.size(36.dp).clip(RoundedCornerShape(8.dp)).background(colors.surface),
            contentAlignment = Alignment.Center,
        ) {
            Icon(Icons.Outlined.Description, null, tint = colors.inkSoft, modifier = Modifier.size(18.dp))
        }
        Column(modifier = Modifier.weight(1f)) {
            Text(doc.title, color = colors.ink, fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(doc.folder, color = colors.muted, fontSize = 12.sp)
        }
        Column(horizontalAlignment = Alignment.End) {
            Text(doc.amount, color = colors.ink, fontSize = 13.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.SemiBold)
            Text(doc.date, color = colors.muted, fontSize = 11.5.sp)
        }
    }
}
