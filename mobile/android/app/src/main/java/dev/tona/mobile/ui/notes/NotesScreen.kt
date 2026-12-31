// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.notes

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.SearchHitItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.localizedTimestampLabel
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun NotesScreen(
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
            Text(stringResource(R.string.notes_heading), color = colors.ink, fontSize = 20.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp)
        }
        HorizontalDivider(color = colors.lineSubtle)
        UnifiedSearchField(state.searchQuery, viewModel::updateSearchQuery)
        if (state.searchQuery.isBlank()) {
            RecentNotesList(state.notes, state.activeNoteId, viewModel::openNote, Modifier.weight(1f))
        } else {
            SearchResultsList(state.searchHits, viewModel, Modifier.weight(1f))
        }
    }
}

@Composable
private fun UnifiedSearchField(query: String, onQueryChange: (String) -> Unit) {
    val colors = TonaTheme.colors
    Box(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp)
                .clip(RoundedCornerShape(8.dp))
                .background(colors.surface)
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(Icons.Outlined.Search, null, tint = colors.muted, modifier = Modifier.size(18.dp))
            Box(modifier = Modifier.weight(1f)) {
                if (query.isEmpty()) Text(stringResource(R.string.search_all_placeholder), color = colors.faint, fontSize = 15.sp)
                BasicTextField(
                    value = query,
                    onValueChange = onQueryChange,
                    singleLine = true,
                    textStyle = TextStyle(color = colors.ink, fontSize = 15.sp),
                    cursorBrush = SolidColor(colors.accent),
                    modifier = Modifier.fillMaxWidth().testTag(TestTags.NOTE_SEARCH_FIELD),
                )
            }
        }
    }
}

@Composable
private fun RecentNotesList(
    notes: List<NoteItem>,
    selectedNoteId: String?,
    onOpenNote: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    LazyColumn(modifier = modifier, contentPadding = PaddingValues(horizontal = 16.dp, vertical = 4.dp)) {
        item {
            Row(modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(stringResource(R.string.recent_notes), color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                Text(notes.size.toString(), color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
            }
        }
        items(notes, key = { it.id }) { note ->
            val latestBody = note.versions.lastOrNull()?.body
            val snippet = remember(note.id, note.updated, latestBody) {
                latestBody
                    ?.lines()
                    ?.dropWhile { it.startsWith('#') || it.isBlank() }
                    ?.joinToString(" ") { it.trim().removePrefix("- ").removePrefix("* ") }
                    ?.replace("`", "")
                    ?.replace("**", "")
                    .orEmpty()
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag(TestTags.noteRow(note.id))
                    .background(if (note.id == selectedNoteId) colors.activeSoft else colors.sheet)
                    .clickable { onOpenNote(note.id) }
                    .padding(vertical = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(note.title, color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
                        if (note.pendingSync) {
                            Text(
                                text = stringResource(R.string.pending_sync_badge),
                                color = colors.accent,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.Medium,
                                modifier = Modifier.testTag(TestTags.notePendingBadge(note.id)),
                            )
                        }
                    }
                    if (snippet.isNotBlank()) {
                        Text(snippet, color = colors.muted, fontSize = 12.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }
                }
                Text(localizedTimestampLabel(note.updated), color = colors.faint, fontSize = 12.sp)
            }
            HorizontalDivider(color = colors.lineSubtle)
        }
        item { Spacer(Modifier.height(24.dp)) }
    }
}

internal val SUPPORTED_SEARCH_KINDS: Set<String> = setOf("note", "document", "chat", "todo")

internal fun groupSupportedSearchHits(hits: List<SearchHitItem>): Map<String, List<SearchHitItem>> =
    hits.filter { it.kind in SUPPORTED_SEARCH_KINDS }.groupBy { it.kind }

@Composable
private fun SearchResultsList(
    hits: List<SearchHitItem>,
    viewModel: TonaAppViewModel,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val grouped = remember(hits) { groupSupportedSearchHits(hits) }
    if (grouped.isEmpty()) {
        Box(modifier = modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
            Text(stringResource(R.string.no_matches), color = colors.muted, fontSize = 14.sp)
        }
        return
    }
    LazyColumn(modifier = modifier, contentPadding = PaddingValues(horizontal = 16.dp, vertical = 4.dp)) {
        grouped.forEach { (kind, groupHits) ->
            item(key = "hdr-$kind") { SearchGroupHeader(kind, groupHits.size) }
            itemsIndexed(
                items = groupHits,
                key = { idx, hit -> "${hit.kind}-${hit.id.ifBlank { idx.toString() }}-$idx" },
            ) { _, hit ->
                SearchHitRow(hit) {
                    when (hit.kind) {
                        "note" -> viewModel.openNote(hit.id)
                        "document" -> viewModel.openDocument(hit.id)
                        "chat" -> viewModel.selectChat(hit.id)
                        "todo" -> viewModel.openTodo(hit.id)
                    }
                }
                HorizontalDivider(color = colors.lineSubtle)
            }
        }
    }
}

@Composable
private fun SearchGroupHeader(kind: String, count: Int) {
    val colors = TonaTheme.colors
    val label = when (kind) {
        "note" -> stringResource(R.string.notes_heading)
        "document" -> stringResource(R.string.documents_heading)
        "todo" -> stringResource(R.string.tab_todos)
        else -> stringResource(R.string.chats_title)
    }
    Row(modifier = Modifier.fillMaxWidth().padding(top = 12.dp, bottom = 6.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        Text(count.toString(), color = colors.muted, fontSize = 12.sp)
    }
}

@Composable
private fun SearchHitRow(hit: SearchHitItem, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clickable(onClick = onClick).padding(vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text(hit.title, color = colors.ink, fontSize = 14.5.sp, fontWeight = FontWeight.Medium)
        if (hit.subtitle.isNotBlank()) {
            Text(hit.subtitle, color = colors.muted, fontSize = 12.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}
