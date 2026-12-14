// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.width
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.tona.mobile.data.MainTab
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.ui.chat.CanvasPaneContent
import dev.tona.mobile.ui.chat.ChatCallbacks
import dev.tona.mobile.ui.chat.ChatScreen
import dev.tona.mobile.ui.documents.DocumentDetailScreen
import dev.tona.mobile.ui.documents.DocumentsScreen
import dev.tona.mobile.ui.notes.NoteDetailScreen
import dev.tona.mobile.ui.notes.NotesScreen
import dev.tona.mobile.ui.settings.SettingsScreen
import dev.tona.mobile.ui.theme.TonaTheme
import dev.tona.mobile.ui.todos.TodoDetailScreen
import dev.tona.mobile.ui.todos.TodosScreen

internal data class ShellCallbacks(
    val onOpenDrawer: () -> Unit,
    val onOpenVoiceSheet: () -> Unit,
    val onOpenDocScanner: () -> Unit,
    val onOpenDocZoom: () -> Unit,
    val onPickFile: () -> Unit = {},
    val onPickPhoto: () -> Unit = {},
)

@Composable
internal fun ActiveTabContent(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    callbacks: ShellCallbacks,
    modifier: Modifier = Modifier,
) {
    when (state.activeTab) {
        MainTab.CHAT -> ChatTabPane(state, viewModel, isTablet, callbacks, modifier)
        MainTab.TODOS -> TodosTabPane(state, viewModel, isTablet, modifier)
        MainTab.DOCS -> DocsTabPane(state, viewModel, isTablet, callbacks, modifier)
        MainTab.NOTES -> NotesTabPane(state, viewModel, isTablet, modifier)
        MainTab.SETTINGS -> SettingsScreen(
            state = state,
            viewModel = viewModel,
            modifier = modifier,
        )
    }
}

@Composable
private fun ChatTabPane(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    callbacks: ShellCallbacks,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val chatCallbacks = ChatCallbacks(
        onOpenChatsDrawer = callbacks.onOpenDrawer,
        onSelectModel = viewModel::selectModel,
        onToggleCanvas = { viewModel.setCanvasOpen(!state.canvasOpen) },
        onSendMessage = viewModel::sendChatMessage,
        onOpenDocument = viewModel::openDocument,
        onOpenVoiceSheet = callbacks.onOpenVoiceSheet,
        onOpenDocScanner = callbacks.onOpenDocScanner,
        onPickFile = callbacks.onPickFile,
        onPickPhoto = callbacks.onPickPhoto,
        onBrowseFiles = { viewModel.selectTab(MainTab.DOCS) },
        onOpenNote = viewModel::openNote,
    )
    Row(modifier = modifier.fillMaxSize()) {
        ChatScreen(
            state = state,
            streamingText = viewModel.streamingText,
            callbacks = chatCallbacks,
            modifier = Modifier.weight(1f),
        )
        if (isTablet && state.canvasOpen) {
            VerticalDivider(color = colors.line)
            CanvasPaneContent(
                widgets = state.activeChat?.widgets.orEmpty(),
                onUpdateCalculator = viewModel::updateCalculatorExpression,
                onClose = { viewModel.setCanvasOpen(false) },
                modifier = Modifier.width(380.dp),
            )
        }
    }
}

@Composable
private fun TodosTabPane(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val detail = state.activeTodo
    val availableLists = state.todos.map { it.listName }.filter { it.isNotBlank() }.distinct()
    val onJumpSource: (String, String) -> Unit = { type, id ->
        if (type == "doc") viewModel.openDocument(id) else viewModel.openNote(id.substringBefore("#"))
    }
    if (isTablet) {
        Row(modifier = modifier.fillMaxSize()) {
            TodosScreen(state = state, viewModel = viewModel, modifier = Modifier.weight(1f))
            if (detail != null) {
                VerticalDivider(color = colors.line)
                key(detail.id) {
                    TodoDetailScreen(
                        item = detail,
                        availableLists = availableLists,
                        showBack = false,
                        hostOnlyDisabled = state.hostOnlyActionsDisabled,
                        viewModel = viewModel,
                        onJumpSource = onJumpSource,
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }
    } else if (detail != null) {
        key(detail.id) {
            TodoDetailScreen(
                item = detail,
                availableLists = availableLists,
                showBack = true,
                hostOnlyDisabled = state.hostOnlyActionsDisabled,
                viewModel = viewModel,
                onJumpSource = onJumpSource,
                modifier = modifier,
            )
        }
    } else {
        TodosScreen(state = state, viewModel = viewModel, modifier = modifier)
    }
}

@Composable
private fun DocsTabPane(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    callbacks: ShellCallbacks,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val detail = state.activeDocument
    val preview by viewModel.docPreview.collectAsStateWithLifecycle()
    val previewBytes = detail?.let { d -> preview?.takeIf { it.docId == d.id }?.bytes }
    if (isTablet) {
        Row(modifier = modifier.fillMaxSize()) {
            DocumentsScreen(
                state = state,
                viewModel = viewModel,
                onOpenScanner = callbacks.onOpenDocScanner,
                modifier = Modifier.weight(1f),
            )
            if (detail != null) {
                VerticalDivider(color = colors.line)
                DocumentDetailScreen(
                    doc = detail,
                    previewBytes = previewBytes,
                    showBack = false,
                    hostOnlyDisabled = state.hostOnlyActionsDisabled,
                    viewModel = viewModel,
                    onOpenZoom = callbacks.onOpenDocZoom,
                    modifier = Modifier.weight(1f),
                )
            }
        }
    } else if (detail != null) {
        DocumentDetailScreen(
            doc = detail,
            previewBytes = previewBytes,
            showBack = true,
            hostOnlyDisabled = state.hostOnlyActionsDisabled,
            viewModel = viewModel,
            onOpenZoom = callbacks.onOpenDocZoom,
            modifier = modifier,
        )
    } else {
        DocumentsScreen(
            state = state,
            viewModel = viewModel,
            onOpenScanner = callbacks.onOpenDocScanner,
            modifier = modifier,
        )
    }
}

@Composable
private fun NotesTabPane(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    isTablet: Boolean,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val detail = state.activeNote
    if (isTablet) {
        Row(modifier = modifier.fillMaxSize()) {
            NotesScreen(state = state, viewModel = viewModel, modifier = Modifier.weight(1f))
            if (detail != null) {
                VerticalDivider(color = colors.line)
                NoteDetailScreen(
                    note = detail,
                    showBack = false,
                    viewModel = viewModel,
                    modifier = Modifier.weight(1f),
                )
            }
        }
    } else if (detail != null) {
        NoteDetailScreen(note = detail, showBack = true, viewModel = viewModel, modifier = modifier)
    } else {
        NotesScreen(state = state, viewModel = viewModel, modifier = modifier)
    }
}
