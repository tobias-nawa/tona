// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.documents

import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.DocumentItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.HostOnlyDisabledNotice
import dev.tona.mobile.ui.components.TonaSegmentedControl
import dev.tona.mobile.ui.theme.TonaTheme
import dev.tona.mobile.ui.todos.StickyAskBar

@Composable
fun DocumentDetailScreen(
    doc: DocumentItem,
    previewBytes: ByteArray?,
    showBack: Boolean,
    hostOnlyDisabled: Boolean,
    viewModel: TonaAppViewModel,
    onOpenZoom: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    var detailTab by rememberSaveable(doc.id) { mutableStateOf("summary") }
    var askText by rememberSaveable(doc.id) { mutableStateOf("") }

    Column(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        DocumentDetailTopBar(doc.amount, showBack) { viewModel.openDocument(null) }
        HorizontalDivider(color = colors.lineSubtle)
        Column(
            modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            DocumentTitleBlock(doc)
            DocumentPreviewCard(doc, previewBytes, onOpenZoom)
            TonaSegmentedControl(
                options = listOf("summary" to stringResource(R.string.summary), "items" to stringResource(R.string.extracted_line_items)),
                selected = detailTab,
                onSelect = { detailTab = it },
                fillWidth = true,
                modifier = Modifier.fillMaxWidth(),
            )
            if (detailTab == "summary") DocumentSummaryCard(doc.summary) else DocumentLineItemsList(doc)
        }
        HorizontalDivider(color = colors.lineSubtle)
        if (hostOnlyDisabled) {
            HostOnlyDisabledNotice(tag = TestTags.DOC_HOST_ONLY_NOTICE)
        }
        StickyAskBar(
            value = askText,
            placeholder = stringResource(R.string.ask_doc_placeholder),
            enabled = !hostOnlyDisabled,
            onValueChange = { askText = it },
            onSend = {
                if (!hostOnlyDisabled && askText.isNotBlank()) {
                    viewModel.askAboutContext(doc.title, askText)
                    askText = ""
                }
            },
        )
    }
}

@Composable
private fun DocumentDetailTopBar(amount: String, showBack: Boolean, onBack: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().height(52.dp).padding(horizontal = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (showBack) {
            IconButton(onClick = onBack) {
                Icon(Icons.AutoMirrored.Outlined.ArrowBack, stringResource(R.string.back), tint = colors.ink)
            }
        } else {
            Spacer(Modifier.size(8.dp))
        }
        Text(amount, color = colors.muted, fontFamily = FontFamily.Monospace, fontSize = 13.sp, modifier = Modifier.padding(end = 8.dp))
    }
}

@Composable
private fun DocumentTitleBlock(doc: DocumentItem) {
    val colors = TonaTheme.colors
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(doc.title, color = colors.ink, fontSize = 18.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.3).sp)
        Text("${doc.filename} · ${doc.folder} · ${doc.date}", color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
    }
}

@Composable
private fun DocumentPreviewCard(doc: DocumentItem, previewBytes: ByteArray?, onOpenZoom: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.subpane)
            .border(1.dp, colors.line, RoundedCornerShape(12.dp))
            .clickable(onClick = onOpenZoom)
            .padding(14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        PageOneThumb(doc, previewBytes)
        Column(modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.page_preview_title), color = colors.ink, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            Text(stringResource(R.string.page_preview_subtitle), color = colors.muted, fontSize = 12.5.sp)
            Spacer(Modifier.height(8.dp))
            Text(stringResource(R.string.doc_pages_pdf, doc.pages), color = colors.accent, fontSize = 12.sp, fontWeight = FontWeight.Medium)
        }
    }
}

@Composable
private fun DocumentSummaryCard(summary: String) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.subpane).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(stringResource(R.string.summary), color = colors.muted, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
        Text(summary.ifBlank { stringResource(R.string.no_summary_yet) }, color = colors.inkBody, fontSize = 14.sp, lineHeight = 22.sp)
    }
}

@Composable
private fun DocumentLineItemsList(doc: DocumentItem) {
    val colors = TonaTheme.colors
    Column {
        doc.lineItems.forEachIndexed { idx, line ->
            Row(modifier = Modifier.fillMaxWidth().padding(vertical = 10.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(line.label, color = colors.inkBody, fontSize = 13.5.sp, modifier = Modifier.weight(1f))
                Text(line.amount, color = colors.ink, fontSize = 13.5.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Medium)
            }
            if (idx < doc.lineItems.lastIndex) HorizontalDivider(color = colors.lineSubtle)
        }
    }
}

@Composable
private fun PageOneThumb(doc: DocumentItem, previewBytes: ByteArray?) {
    val bmp = remember(previewBytes) { previewBytes?.let { BitmapFactory.decodeByteArray(it, 0, it.size) } }
    if (bmp != null) {
        Image(
            bitmap = bmp.asImageBitmap(),
            contentDescription = doc.title,
            contentScale = ContentScale.Crop,
            modifier = Modifier
                .size(width = 76.dp, height = 100.dp)
                .clip(RoundedCornerShape(6.dp))
                .border(1.dp, Color(0xFFD5DCE6), RoundedCornerShape(6.dp)),
        )
        return
    }
    Column(
        modifier = Modifier
            .size(width = 76.dp, height = 100.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(Color.White)
            .border(1.dp, Color(0xFFD5DCE6), RoundedCornerShape(6.dp))
            .padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Text(doc.title.substringBefore('-').trim().take(12), color = Color(0xFF102A43), fontSize = 8.sp, fontWeight = FontWeight.Bold, maxLines = 1)
        Box(Modifier.fillMaxWidth().height(3.dp).background(Color(0xFFD5DCE6), RoundedCornerShape(2.dp)))
        Box(Modifier.width(50.dp).height(3.dp).background(Color(0xFFD5DCE6), RoundedCornerShape(2.dp)))
        Box(Modifier.width(38.dp).height(3.dp).background(Color(0xFFD5DCE6), RoundedCornerShape(2.dp)))
        Spacer(Modifier.weight(1f))
        Text(doc.amount, color = Color(0xFF0F1722), fontSize = 8.sp, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold)
    }
}
