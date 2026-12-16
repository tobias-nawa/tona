// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.todos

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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.CalendarToday
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Folder
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.tona.mobile.R
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoStep
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.TodoFieldPatch
import dev.tona.mobile.sync.TodoLimits
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.HostOnlyDisabledNotice
import dev.tona.mobile.ui.theme.TonaTheme
import java.time.LocalDate

@Composable
fun TodoDetailScreen(
    item: TodoItem,
    availableLists: List<String> = emptyList(),
    showBack: Boolean,
    hostOnlyDisabled: Boolean,
    viewModel: TonaAppViewModel,
    onJumpSource: (type: String, id: String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val focusManager = LocalFocusManager.current
    var askText by rememberSaveable(item.id) { mutableStateOf("") }
    var titleDraft by rememberSaveable(item.id) { mutableStateOf(item.title) }
    var lastSyncedTitle by rememberSaveable(item.id) { mutableStateOf(item.title) }
    var lastCommittedTitle by rememberSaveable(item.id) { mutableStateOf(item.title) }
    var titleFocused by remember(item.id) { mutableStateOf(false) }
    var deleted by remember(item.id) { mutableStateOf(false) }
    val latestItemRef = remember(item.id) { mutableStateOf(item) }.apply { value = item }
    val latestDraftRef = remember(item.id) { mutableStateOf(titleDraft) }.apply { value = titleDraft }
    val openedServerUrl = remember(item.id) { viewModel.state.value.server.baseUrl }
    val openedOfflineDemo = remember(item.id) { viewModel.state.value.offlineDemo }
    val lifecycleOwner = LocalLifecycleOwner.current

    LaunchedEffect(item.id, item.title) {
        titleDraft = reconcileTodoTitleDraft(titleDraft, lastSyncedTitle, item.title, titleFocused)
        lastSyncedTitle = item.title
        lastCommittedTitle = item.title
    }

    fun commitTitleIfChanged() {
        if (deleted) return
        val uiState = viewModel.state.value
        val currentItem = latestItemRef.value
        val sessionChanged = uiState.showOnboarding ||
            uiState.authRevoked ||
            uiState.server.baseUrl != openedServerUrl ||
            uiState.offlineDemo != openedOfflineDemo
        if (sessionChanged || uiState.todos.none { it.id == currentItem.id }) return
        val trimmed = latestDraftRef.value.trim()
        if (trimmed.isNotEmpty() && trimmed != currentItem.title && trimmed != lastCommittedTitle) {
            lastCommittedTitle = trimmed
            viewModel.patchTodo(currentItem.id, TodoFieldPatch(title = trimmed))
        }
    }

    DisposableEffect(lifecycleOwner, item.id) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                commitTitleIfChanged()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            commitTitleIfChanged()
        }
    }

    Column(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        TodoDetailTopBar(
            done = item.done,
            showBack = showBack,
            onBack = {
                commitTitleIfChanged()
                viewModel.openTodo(null)
            },
            onDelete = {
                deleted = true
                viewModel.deleteTodo(item.id)
            },
            onToggleDone = {
                commitTitleIfChanged()
                viewModel.toggleTodo(item.id)
            },
        )
        HorizontalDivider(color = colors.lineSubtle)

        Column(
            modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            BasicTextField(
                value = titleDraft,
                onValueChange = { titleDraft = TodoLimits.capInput(it, SyncMutations.MAX_TODO_TITLE) },
                textStyle = TextStyle(color = colors.ink, fontSize = 20.sp, fontWeight = FontWeight.SemiBold, lineHeight = 26.sp),
                cursorBrush = SolidColor(colors.accent),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                keyboardActions = KeyboardActions(onDone = { commitTitleIfChanged(); focusManager.clearFocus() }),
                modifier = Modifier
                    .fillMaxWidth()
                    .onFocusChanged { state ->
                        if (titleFocused && !state.isFocused) {
                            commitTitleIfChanged()
                        }
                        titleFocused = state.isFocused
                    },
            )
            TodoPropertyStrip(
                item = item,
                availableLists = availableLists,
                onPatch = { patch -> viewModel.patchTodo(item.id, patch) },
            )
            HorizontalDivider(color = colors.lineSubtle)
            TodoSourceCard(item = item, onJumpSource = onJumpSource)
            TodoStepsSection(
                item = item,
                onPatch = { patch -> viewModel.patchTodo(item.id, patch) },
            )
        }

        HorizontalDivider(color = colors.lineSubtle)
        if (hostOnlyDisabled) {
            HostOnlyDisabledNotice(tag = TestTags.TODO_HOST_ONLY_NOTICE)
        }
        StickyAskBar(
            value = askText,
            placeholder = stringResource(R.string.ask_task_placeholder),
            enabled = !hostOnlyDisabled,
            onValueChange = { askText = it },
            onSend = {
                if (!hostOnlyDisabled && askText.isNotBlank()) {
                    viewModel.askAboutContext(item.title, askText)
                    askText = ""
                }
            },
        )
    }
}

@Composable
private fun TodoDetailTopBar(
    done: Boolean,
    showBack: Boolean,
    onBack: () -> Unit,
    onDelete: () -> Unit,
    onToggleDone: () -> Unit,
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
            TextButton(onClick = onDelete, modifier = Modifier.testTag(TestTags.TODO_DETAIL_DELETE)) {
                Text(stringResource(R.string.todo_delete), color = colors.danger)
            }
            TextButton(onClick = onToggleDone) {
                Text(stringResource(if (done) R.string.reopen else R.string.done), color = colors.inkSoft)
            }
        }
    }
}

@Composable
private fun TodoPropertyStrip(
    item: TodoItem,
    availableLists: List<String>,
    onPatch: (TodoFieldPatch) -> Unit,
) {
    val today = remember { LocalDate.now() }
    val todayIso = today.toString()
    val tomorrowIso = today.plusDays(1).toString()
    val inThreeDaysIso = today.plusDays(3).toString()
    val nextWeekIso = today.plusDays(7).toString()
    val todayLabel = stringResource(R.string.today)
    val tomorrowLabel = stringResource(R.string.tomorrow)
    val inThreeLabel = stringResource(R.string.in_three_days)
    val nextWeekLabel = stringResource(R.string.next_week)
    val noDueLabel = stringResource(R.string.no_due_date)
    val dueOptions = listOf(
        "$todayLabel ($todayIso)" to (todayIso to "today"),
        "$tomorrowLabel ($tomorrowIso)" to (tomorrowIso to "tomorrow"),
        "$inThreeLabel ($inThreeDaysIso)" to (inThreeDaysIso to "week"),
        "$nextWeekLabel ($nextWeekIso)" to (nextWeekIso to "week"),
        noDueLabel to ("" to "none"),
    )
    val defaultListLabel = stringResource(R.string.todo_list_general)
    val listOptions = remember(availableLists, item.listName, defaultListLabel) {
        todoListMenuOptions(availableLists, item.listName, defaultListLabel)
    }
    val dueDisplay = item.due.ifBlank { noDueLabel }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        PropertyChipMenu(
            icon = Icons.Outlined.CalendarToday,
            label = "${stringResource(R.string.due)}: $dueDisplay",
            options = dueOptions.map { it.first },
            onSelect = { selected ->
                val target = dueOptions.firstOrNull { it.first == selected }?.second ?: return@PropertyChipMenu
                onPatch(TodoFieldPatch(due = target.first, bucket = target.second))
            },
        )
        PropertyChipMenu(
            icon = Icons.Outlined.Folder,
            label = displayTodoListName(item.listName, defaultListLabel),
            options = listOptions.map { it.first },
            onSelect = { selected ->
                val canonical = listOptions.firstOrNull { it.first == selected }?.second ?: return@PropertyChipMenu
                onPatch(TodoFieldPatch(listName = canonical))
            },
        )
    }
}

internal fun reconcileTodoTitleDraft(
    draft: String,
    lastSyncedTitle: String,
    incomingTitle: String,
    titleFocused: Boolean,
): String {
    val hadLocalDraft = draft.trim() != lastSyncedTitle.trim()
    return if (!titleFocused || !hadLocalDraft) incomingTitle else draft
}

internal fun displayTodoListName(raw: String, generalLabel: String): String =
    if (raw.isBlank() || raw == WorkspaceCoordinator.CANONICAL_DEFAULT_LIST) generalLabel else raw

internal fun todoListMenuOptions(
    availableLists: List<String>,
    currentList: String,
    generalLabel: String,
): List<Pair<String, String>> =
    (listOf(WorkspaceCoordinator.CANONICAL_DEFAULT_LIST, currentList) + availableLists)
        .map { it.ifBlank { WorkspaceCoordinator.CANONICAL_DEFAULT_LIST } }
        .distinct()
        .map { canonical -> displayTodoListName(canonical, generalLabel) to canonical }

@Composable
private fun PropertyChipMenu(
    icon: ImageVector,
    label: String,
    options: List<String>,
    onSelect: (String) -> Unit,
) {
    val colors = TonaTheme.colors
    var expanded by remember { mutableStateOf(false) }
    Box {
        Row(
            modifier = Modifier
                .clip(RoundedCornerShape(8.dp))
                .background(colors.surface)
                .clickable { expanded = true }
                .padding(horizontal = 10.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Icon(icon, null, tint = colors.inkSoft, modifier = Modifier.size(14.dp))
            Text(label, color = colors.inkSoft, fontSize = 13.sp, fontWeight = FontWeight.Medium)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }, containerColor = colors.sheet) {
            options.forEach { opt ->
                DropdownMenuItem(
                    text = { Text(opt, color = colors.ink) },
                    onClick = { expanded = false; onSelect(opt) },
                )
            }
        }
    }
}

@Composable
private fun TodoSourceCard(item: TodoItem, onJumpSource: (String, String) -> Unit) {
    val label = item.sourceLabel ?: return
    val type = item.sourceType ?: return
    val id = item.sourceId ?: return
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(colors.subpane).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(stringResource(R.string.source_label), color = colors.muted, fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold)
        Row(
            modifier = Modifier.clickable { onJumpSource(type, id) },
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Icon(Icons.Outlined.Description, null, tint = colors.accent, modifier = Modifier.size(15.dp))
            Text(label, color = colors.accent, fontSize = 13.5.sp, fontWeight = FontWeight.Medium)
        }
    }
}

@Composable
private fun TodoStepsSection(item: TodoItem, onPatch: (TodoFieldPatch) -> Unit) {
    val colors = TonaTheme.colors
    var newStep by rememberSaveable(item.id) { mutableStateOf("") }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(stringResource(R.string.steps_label), color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
            Text(item.steps.size.toString(), color = colors.muted, fontSize = 12.sp)
        }
        item.steps.forEachIndexed { idx, step ->
            TodoStepRow(step) { onPatch(TodoFieldPatch(toggleStepIndex = idx)) }
            HorizontalDivider(color = colors.lineSubtle)
        }
        AddStepField(value = newStep, onValueChange = { newStep = TodoLimits.capInput(it, SyncMutations.MAX_TODO_SUBTASK_TEXT) }) {
            val clean = newStep.trim()
            if (clean.isNotEmpty()) {
                onPatch(TodoFieldPatch(appendStepText = clean))
                // At the step cap the patch is refused with a message; keep the typed text.
                if (item.steps.size < SyncMutations.MAX_TODO_SUBTASKS) newStep = ""
            }
        }
    }
}

@Composable
private fun TodoStepRow(step: TodoStep, onToggle: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().clickable(onClick = onToggle).padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(
            modifier = Modifier
                .size(18.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(if (step.done) colors.inkSoft else colors.sheet)
                .border(1.5.dp, if (step.done) colors.inkSoft else colors.lineStrong, RoundedCornerShape(4.dp)),
            contentAlignment = Alignment.Center,
        ) {
            if (step.done) Icon(Icons.Outlined.Check, null, tint = colors.sheet, modifier = Modifier.size(12.dp))
        }
        Text(
            text = step.text,
            color = if (step.done) colors.muted else colors.inkBody,
            fontSize = 14.sp,
            textDecoration = if (step.done) TextDecoration.LineThrough else TextDecoration.None,
        )
    }
}

@Composable
private fun AddStepField(value: String, onValueChange: (String) -> Unit, onSubmit: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(42.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.subpane)
            .border(1.dp, colors.line, RoundedCornerShape(8.dp))
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(Icons.Outlined.Add, null, tint = colors.muted, modifier = Modifier.size(16.dp))
        Box(modifier = Modifier.weight(1f)) {
            if (value.isEmpty()) Text(stringResource(R.string.add_step_placeholder), color = colors.faint, fontSize = 14.sp)
            BasicTextField(
                value = value,
                onValueChange = onValueChange,
                singleLine = true,
                textStyle = TextStyle(color = colors.ink, fontSize = 14.sp),
                cursorBrush = SolidColor(colors.accent),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                keyboardActions = KeyboardActions(onDone = { onSubmit() }),
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

@Composable
internal fun StickyAskBar(
    value: String,
    placeholder: String,
    enabled: Boolean = true,
    onValueChange: (String) -> Unit,
    onSend: () -> Unit,
) {
    val colors = TonaTheme.colors
    Box(modifier = Modifier.fillMaxWidth().background(colors.sheet).padding(horizontal = 12.dp, vertical = 10.dp)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .alpha(if (enabled) 1f else 0.55f)
                .clip(RoundedCornerShape(16.dp))
                .background(colors.sheet)
                .border(1.dp, colors.lineStrong, RoundedCornerShape(16.dp))
                .padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Box(modifier = Modifier.weight(1f)) {
                if (value.isEmpty()) Text(placeholder, color = colors.faint, fontSize = 15.sp)
                BasicTextField(
                    value = value,
                    onValueChange = onValueChange,
                    enabled = enabled,
                    singleLine = true,
                    textStyle = TextStyle(color = colors.ink, fontSize = 15.sp),
                    cursorBrush = SolidColor(colors.accent),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = { if (enabled) onSend() }),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            val canSend = enabled && value.isNotBlank()
            Box(
                modifier = Modifier
                    .size(34.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(if (canSend) colors.cta else colors.surface)
                    .clickable(enabled = canSend, onClick = onSend),
                contentAlignment = Alignment.Center,
            ) {
                Icon(Icons.Outlined.ArrowUpward, stringResource(R.string.send), tint = if (canSend) colors.ctaInk else colors.muted, modifier = Modifier.size(18.dp))
            }
        }
    }
}
