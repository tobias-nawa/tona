// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.notes

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.tona.mobile.R
import dev.tona.mobile.data.NoteItem
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.MarkdownBody
import dev.tona.mobile.ui.components.localizedTimestampLabel
import dev.tona.mobile.ui.theme.TonaTheme
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

@Composable
fun NoteDetailScreen(
    note: NoteItem,
    showBack: Boolean,
    viewModel: TonaAppViewModel,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    var showHistory by rememberSaveable(note.id) { mutableStateOf(false) }
    var editing by rememberSaveable(note.id) { mutableStateOf(false) }
    val maxIdx = (note.versions.size - 1).coerceAtLeast(0)
    val currentIdx = note.versions.indexOfLast { it.id == "current" }.takeIf { it >= 0 } ?: maxIdx
    var versionIdx by rememberSaveable(note.id, note.versions.size) { mutableIntStateOf(currentIdx) }
    val currentVersion = note.versions.getOrNull(versionIdx.coerceIn(0, maxIdx))
    var draftBody by rememberSaveable(note.id) { mutableStateOf(currentVersion?.body.orEmpty()) }
    var editBaselineBody by rememberSaveable(note.id) { mutableStateOf("") }
    var editBaseSyncRev by rememberSaveable(note.id) { mutableLongStateOf(note.syncRev) }
    var editBaseContentRev by rememberSaveable(note.id) { mutableStateOf(note.rev) }
    var pendingAutosaveBody by rememberSaveable(note.id) { mutableStateOf<String?>(null) }
    var autosaveSeenPending by rememberSaveable(note.id) { mutableStateOf(false) }
    val latestNoteRef = remember(note.id) { mutableStateOf(note) }.apply { value = note }
    val latestMaxIdxRef = remember(note.id) { mutableIntStateOf(maxIdx) }.apply { intValue = maxIdx }
    val openedServerUrl = remember(note.id) { viewModel.state.value.server.baseUrl }
    val openedOfflineDemo = remember(note.id) { viewModel.state.value.offlineDemo }
    val commitGuard = remember(note.id) { AtomicBoolean(false) }
    val lifecycleOwner = LocalLifecycleOwner.current

    fun commitPendingEdit(exitEditing: Boolean = true) {
        val uiState = viewModel.state.value
        val sessionChanged = uiState.showOnboarding ||
            uiState.authRevoked ||
            uiState.server.baseUrl != openedServerUrl ||
            uiState.offlineDemo != openedOfflineDemo
        if (sessionChanged) return
        val bodyToSave = draftBody
        if (!editing || bodyToSave == editBaselineBody) return
        if (exitEditing && !commitGuard.compareAndSet(false, true)) return
        // The editor's copy is passed along: a pull may have removed the note while the user typed,
        // and the text must still be queued (the server recreates the note or makes a conflict copy).
        val queued = viewModel.saveNoteBody(
            latestNoteRef.value.id,
            latestMaxIdxRef.intValue,
            bodyToSave,
            baseSyncRev = editBaseSyncRev,
            baseContentRev = editBaseContentRev,
            fallbackNote = latestNoteRef.value,
        )
        if (!queued) {
            // Over the size cap or blocked: stay in edit mode with the draft instead of dropping it.
            if (exitEditing) commitGuard.set(false)
            return
        }
        editBaselineBody = bodyToSave
        if (exitEditing) {
            editing = false
            pendingAutosaveBody = null
            autosaveSeenPending = false
        } else {
            pendingAutosaveBody = bodyToSave
            autosaveSeenPending = latestNoteRef.value.pendingSync
        }
    }

    LaunchedEffect(
        note.id,
        editing,
        note.pendingSync,
        note.syncRev,
        note.rev,
        note.versions.lastOrNull()?.body,
        note.versions.lastOrNull()?.loaded,
    ) {
        val expectedBody = pendingAutosaveBody ?: return@LaunchedEffect
        if (!editing) {
            pendingAutosaveBody = null
            autosaveSeenPending = false
            return@LaunchedEffect
        }
        if (note.pendingSync) {
            autosaveSeenPending = true
            return@LaunchedEffect
        }
        val latest = note.versions.lastOrNull { it.id == "current" } ?: note.versions.lastOrNull()
        val settledWithOurBody = latest != null && latest.loaded && latest.body == expectedBody
        val revChanged = note.syncRev > editBaseSyncRev || note.rev != editBaseContentRev
        if (settledWithOurBody && (autosaveSeenPending || revChanged)) {
            editBaseSyncRev = note.syncRev
            editBaseContentRev = note.rev
            pendingAutosaveBody = null
            autosaveSeenPending = false
        } else if (autosaveSeenPending) {
            // Autosave conflicted or diverged on server; keep original base revision for conflict detection.
            pendingAutosaveBody = null
            autosaveSeenPending = false
        }
    }

    LaunchedEffect(note.id, currentVersion?.id, currentVersion?.loaded) {
        if (currentVersion != null && !currentVersion.loaded) {
            viewModel.loadNoteVersion(note.id, currentVersion.id)
        }
    }
    LaunchedEffect(note.id, versionIdx, currentVersion?.body) {
        if (!editing) draftBody = currentVersion?.body.orEmpty()
    }
    DisposableEffect(lifecycleOwner, note.id) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                commitPendingEdit(exitEditing = false)
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            commitPendingEdit(exitEditing = true)
        }
    }

    Column(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        NoteDetailTopBar(
            showBack = showBack,
            showHistory = showHistory,
            editing = editing,
            onBack = {
                commitPendingEdit()
                viewModel.openNote(null)
            },
            onToggleHistory = {
                if (showHistory) {
                    showHistory = false
                    versionIdx = maxIdx
                    val latest = note.versions.getOrNull(maxIdx)
                    if (latest != null && !latest.loaded) {
                        viewModel.loadNoteVersion(note.id, latest.id)
                    } else if (!editing) {
                        draftBody = latest?.body.orEmpty()
                    }
                } else {
                    showHistory = true
                }
            },
            onToggleEdit = {
                if (editing) {
                    val bodyToSave = draftBody
                    val queued = bodyToSave == editBaselineBody || viewModel.saveNoteBody(
                        note.id,
                        maxIdx,
                        bodyToSave,
                        baseSyncRev = editBaseSyncRev,
                        baseContentRev = editBaseContentRev,
                        fallbackNote = note,
                    )
                    // A rejected save (over the size cap) keeps the editor open with the draft.
                    if (queued) {
                        editing = false
                        pendingAutosaveBody = null
                        autosaveSeenPending = false
                        if (bodyToSave != editBaselineBody) {
                            editBaselineBody = bodyToSave
                            commitGuard.set(true)
                        }
                    }
                } else {
                    val latestVersion = note.versions.lastOrNull { it.id == "current" } ?: note.versions.getOrNull(maxIdx)
                    if (latestVersion != null && !latestVersion.loaded) {
                        viewModel.loadNoteVersion(note.id, latestVersion.id)
                        return@NoteDetailTopBar
                    }
                    showHistory = false
                    versionIdx = currentIdx
                    val latestBody = latestVersion?.body.orEmpty()
                    draftBody = latestBody
                    editBaselineBody = latestBody
                    editBaseSyncRev = note.syncRev
                    editBaseContentRev = note.rev
                    pendingAutosaveBody = null
                    autosaveSeenPending = false
                    commitGuard.set(false)
                    editing = true
                }
            },
        )
        HorizontalDivider(color = colors.lineSubtle)
        if (showHistory && note.versions.size > 1) {
            NoteVersionBar(
                label = localizedTimestampLabel(currentVersion?.label.orEmpty()),
                versionIdx = versionIdx,
                maxIdx = maxIdx,
                onSelect = { versionIdx = it },
            )
            HorizontalDivider(color = colors.lineSubtle)
        }
        NoteBodyPane(
            title = note.title,
            pendingSync = note.pendingSync,
            noteId = note.id,
            body = draftBody,
            editing = editing,
            onBodyChange = { draftBody = it },
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun NoteDetailTopBar(
    showBack: Boolean,
    showHistory: Boolean,
    editing: Boolean,
    onBack: () -> Unit,
    onToggleHistory: () -> Unit,
    onToggleEdit: () -> Unit,
) {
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
        Row(verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = onToggleHistory) {
                Text(stringResource(R.string.version_history), color = if (showHistory) colors.accent else colors.inkSoft)
            }
            TextButton(onClick = onToggleEdit, modifier = Modifier.testTag(TestTags.NOTE_EDIT_BUTTON)) {
                Text(stringResource(if (editing) R.string.done else R.string.edit), color = colors.accent, fontWeight = FontWeight.SemiBold)
            }
        }
    }
}

@Composable
private fun NoteVersionBar(
    label: String,
    versionIdx: Int,
    maxIdx: Int,
    onSelect: (Int) -> Unit,
) {
    val colors = TonaTheme.colors
    Column(modifier = Modifier.fillMaxWidth().background(colors.subpane).padding(horizontal = 16.dp, vertical = 10.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(stringResource(R.string.version_history), color = colors.muted, fontSize = 12.sp)
            Text(label, color = colors.accent, fontFamily = FontFamily.Monospace, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        }
        Slider(
            value = versionIdx.toFloat(),
            onValueChange = { onSelect(it.roundToInt().coerceIn(0, maxIdx)) },
            valueRange = 0f..maxIdx.toFloat(),
            steps = (maxIdx - 1).coerceAtLeast(0),
            colors = SliderDefaults.colors(thumbColor = colors.accent, activeTrackColor = colors.accent, inactiveTrackColor = colors.lineStrong),
        )
    }
}

@Composable
private fun NoteBodyPane(
    title: String,
    pendingSync: Boolean,
    noteId: String,
    body: String,
    editing: Boolean,
    onBodyChange: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    Column(
        modifier = modifier.verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(title, color = colors.ink, fontSize = 20.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp)
            if (pendingSync) {
                Text(
                    text = stringResource(R.string.pending_sync_badge),
                    color = colors.accent,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier.testTag(TestTags.notePendingBadge(noteId)),
                )
            }
        }
        if (editing) {
            BasicTextField(
                value = body,
                onValueChange = onBodyChange,
                textStyle = TextStyle(color = colors.ink, fontFamily = FontFamily.Monospace, fontSize = 13.5.sp, lineHeight = 22.sp),
                cursorBrush = SolidColor(colors.accent),
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag(TestTags.NOTE_BODY_EDITOR)
                    .clip(RoundedCornerShape(8.dp))
                    .background(colors.subpane)
                    .border(1.dp, colors.lineStrong, RoundedCornerShape(8.dp))
                    .padding(12.dp),
            )
        } else {
            MarkdownBody(markdown = body)
        }
    }
}
