// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.chat

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.GridView
import androidx.compose.material.icons.outlined.KeyboardArrowDown
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.ModelOption
import dev.tona.mobile.data.ShareUriValidator
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.HostOnlyDisabledNotice
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class ChatCallbacks(
    val onOpenChatsDrawer: () -> Unit,
    val onSelectModel: (ModelOption) -> Unit,
    val onToggleCanvas: () -> Unit,
    val onSendMessage: (String) -> Unit,
    val onOpenDocument: (String) -> Unit,
    val onOpenVoiceSheet: () -> Unit,
    val onOpenDocScanner: () -> Unit,
    val onAttachFile: (filename: String, bytes: ByteArray, mimeType: String) -> Unit,
    val onAttachError: (String) -> Unit,
    val onBrowseFiles: () -> Unit,
    val onOpenNote: (String) -> Unit = {},
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    state: TonaUiState,
    callbacks: ChatCallbacks,
    modifier: Modifier = Modifier,
    streamingText: StateFlow<String> = MutableStateFlow(""),
) {
    val colors = TonaTheme.colors
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var inputText by rememberSaveable { mutableStateOf("") }
    var attachSheetOpen by rememberSaveable { mutableStateOf(false) }
    val activeChat = state.activeChat
    val widgetCount = activeChat?.widgets?.size ?: 0
    val listState = rememberLazyListState()
    val attachErrorMsg = stringResource(R.string.attach_file_too_large)

    val handlePickedUri: (Uri?, String) -> Unit = { uri, fallbackMime ->
        if (uri != null) {
            scope.launch {
                val picked = withContext(Dispatchers.IO) { readPickedUri(context, uri, fallbackMime) }
                if (picked != null) {
                    callbacks.onAttachFile(picked.filename, picked.bytes, picked.mimeType)
                } else {
                    callbacks.onAttachError(attachErrorMsg)
                }
            }
        }
    }
    val openDocumentLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        handlePickedUri(uri, "application/pdf")
    }
    val pickPhotoLauncher = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        handlePickedUri(uri, "image/jpeg")
    }

    LaunchedEffect(activeChat?.messages?.size) {
        val count = activeChat?.messages?.size ?: 0
        if (count > 0) listState.animateScrollToItem(count - 1)
    }

    Column(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        ChatTopBar(
            state = state,
            widgetCount = widgetCount,
            onOpenDrawer = callbacks.onOpenChatsDrawer,
            onSelectModel = callbacks.onSelectModel,
            onToggleCanvas = callbacks.onToggleCanvas,
        )
        HorizontalDivider(color = colors.lineSubtle)

        if (activeChat == null || activeChat.messages.isEmpty()) {
            EmptyChatView(onSelectStarter = callbacks.onSendMessage, modifier = Modifier.weight(1f))
        } else {
            val lastAsstIdx = activeChat.messages.indexOfLast { it.role == "assistant" }
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(20.dp),
            ) {
                itemsIndexed(activeChat.messages, key = { _, m -> m.id }) { idx, msg ->
                    if (msg.role == "user") {
                        UserMessageBubble(msg.text)
                    } else {
                        AssistantMessageBlock(
                            message = msg,
                            streamingText = if (msg.streaming) streamingText else null,
                            widgetCount = if (idx == lastAsstIdx) widgetCount else 0,
                            onOpenDocument = callbacks.onOpenDocument,
                            onOpenCanvas = callbacks.onToggleCanvas,
                            onOpenNote = callbacks.onOpenNote,
                        )
                    }
                }
            }
        }

        if (state.hostOnlyActionsDisabled) {
            HostOnlyDisabledNotice(tag = TestTags.CHAT_HOST_ONLY_NOTICE)
        }
        ChatComposer(
            value = inputText,
            enabled = !state.hostOnlyActionsDisabled && !state.isStreaming,
            onValueChange = { inputText = it },
            onAttach = { attachSheetOpen = true },
            onVoice = callbacks.onOpenVoiceSheet,
            onSend = {
                if (!state.hostOnlyActionsDisabled && !state.isStreaming && inputText.isNotBlank()) {
                    callbacks.onSendMessage(inputText)
                    inputText = ""
                }
            },
        )
    }

    if (attachSheetOpen) {
        ModalBottomSheet(onDismissRequest = { attachSheetOpen = false }, containerColor = colors.sheet) {
            AttachBottomSheetContent(
                onScanDoc = { attachSheetOpen = false; callbacks.onOpenDocScanner() },
                onPickFile = {
                    attachSheetOpen = false
                    runCatching { openDocumentLauncher.launch(arrayOf("application/pdf", "image/*", "text/plain")) }
                },
                onPickPhoto = {
                    attachSheetOpen = false
                    runCatching {
                        pickPhotoLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    }
                },
                onBrowseFiles = { attachSheetOpen = false; callbacks.onBrowseFiles() },
            )
        }
    }
}

private data class PickedAttachment(
    val filename: String,
    val mimeType: String,
    val bytes: ByteArray,
)

private fun readPickedUri(context: Context, uri: Uri, fallbackMime: String): PickedAttachment? {
    if (!ShareUriValidator.isAllowedUri(uri.scheme, uri.authority, context.packageName)) return null
    val bytes = runCatching {
        context.contentResolver.openInputStream(uri)?.use { ShareUriValidator.readBoundedBytes(it) }
    }.getOrNull() ?: return null
    val displayName = runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull()
    val mime = context.contentResolver.getType(uri) ?: fallbackMime
    val fallbackName = if (mime.startsWith("image/")) "attached-photo.jpg" else "attached-document.pdf"
    return PickedAttachment(filename = displayName?.ifBlank { null } ?: fallbackName, mimeType = mime, bytes = bytes)
}

@Composable
private fun ChatTopBar(
    state: TonaUiState,
    widgetCount: Int,
    onOpenDrawer: () -> Unit,
    onSelectModel: (ModelOption) -> Unit,
    onToggleCanvas: () -> Unit,
) {
    val colors = TonaTheme.colors
    var modelMenuOpen by rememberSaveable { mutableStateOf(false) }

    Row(
        modifier = Modifier.fillMaxWidth().height(52.dp).padding(horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
            IconButton(
                onClick = onOpenDrawer,
                modifier = Modifier.testTag(TestTags.CHAT_DRAWER_BUTTON),
            ) {
                Icon(
                    imageVector = Icons.Outlined.Menu,
                    contentDescription = stringResource(R.string.chats_title),
                    tint = colors.inkSoft,
                    modifier = Modifier.size(20.dp),
                )
            }
            ModelSelectorTrigger(
                activeModel = state.activeModel,
                models = state.models,
                expanded = modelMenuOpen,
                onToggle = { modelMenuOpen = !modelMenuOpen },
                onSelect = { modelMenuOpen = false; onSelectModel(it) },
            )
        }
        CanvasToggleButton(widgetCount = widgetCount, canvasOpen = state.canvasOpen, onClick = onToggleCanvas)
    }
}

@Composable
private fun ModelSelectorTrigger(
    activeModel: String,
    models: List<ModelOption>,
    expanded: Boolean,
    onToggle: () -> Unit,
    onSelect: (ModelOption) -> Unit,
) {
    val colors = TonaTheme.colors
    Box {
        Row(
            modifier = Modifier
                .clip(RoundedCornerShape(8.dp))
                .clickable(onClick = onToggle)
                .padding(horizontal = 8.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text(
                text = activeModel,
                color = colors.ink,
                fontSize = 14.5.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Icon(
                imageVector = Icons.Outlined.KeyboardArrowDown,
                contentDescription = null,
                tint = colors.muted,
                modifier = Modifier.size(16.dp),
            )
        }
        DropdownMenu(expanded = expanded, onDismissRequest = onToggle, containerColor = colors.sheet) {
            models.forEach { option ->
                val selected = option.name == activeModel
                DropdownMenuItem(
                    text = {
                        Text(
                            text = option.name,
                            color = colors.ink,
                            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                        )
                    },
                    trailingIcon = if (selected) {
                        { Icon(Icons.Outlined.Check, null, tint = colors.accent, modifier = Modifier.size(16.dp)) }
                    } else {
                        null
                    },
                    onClick = { onSelect(option) },
                )
            }
        }
    }
}

@Composable
private fun CanvasToggleButton(widgetCount: Int, canvasOpen: Boolean, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .testTag(TestTags.CHAT_CANVAS_TOGGLE)
            .clip(RoundedCornerShape(8.dp))
            .background(if (canvasOpen) colors.activeSoft else colors.sheet)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Icon(
            imageVector = Icons.Outlined.GridView,
            contentDescription = stringResource(R.string.canvas_title),
            tint = colors.inkSoft,
            modifier = Modifier.size(18.dp),
        )
        if (widgetCount > 0) {
            Text(
                text = widgetCount.toString(),
                color = colors.muted,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Medium,
            )
        }
    }
}
