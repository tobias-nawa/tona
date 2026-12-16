// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.todos

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowDownward
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.DeleteOutline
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
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
import dev.tona.mobile.data.WorkspaceCoordinator
import dev.tona.mobile.sync.SyncMutations
import dev.tona.mobile.sync.TodoLimits
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.TonaSegmentedControl
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun TodosScreen(
    state: TonaUiState,
    viewModel: TonaAppViewModel,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val openCount = state.todos.count { !it.done }
    Column(modifier = modifier.fillMaxSize().background(colors.sheet)) {
        TodosHeader(openCount)
        HorizontalDivider(color = colors.lineSubtle)
        TodosFilterAndQuickAdd(
            viewFilter = state.todoView,
            onSelectFilter = viewModel::setTodoView,
            onQuickAdd = viewModel::addTodo,
        )
        TodosGroupedList(
            state = state,
            onToggle = viewModel::toggleTodo,
            onOpen = viewModel::openTodo,
            onMove = { id, moveUp, siblingIds -> viewModel.moveTodo(id, moveUp, siblingIds) },
            onDelete = viewModel::deleteTodo,
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun TodosHeader(openCount: Int) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().height(52.dp).padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(stringResource(R.string.tab_todos), color = colors.ink, fontSize = 20.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.4).sp)
        Text(openCount.toString(), color = colors.muted, fontSize = 13.sp, fontFamily = FontFamily.Monospace)
    }
}

@Composable
private fun TodosFilterAndQuickAdd(
    viewFilter: TodoViewFilter,
    onSelectFilter: (TodoViewFilter) -> Unit,
    onQuickAdd: (String) -> Unit,
) {
    val colors = TonaTheme.colors
    val focusManager = LocalFocusManager.current
    var quickAddText by rememberSaveable { mutableStateOf("") }
    val submit: () -> Unit = {
        if (quickAddText.isNotBlank()) {
            onQuickAdd(quickAddText)
            quickAddText = ""
            focusManager.clearFocus()
        }
    }
    Column(
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        TonaSegmentedControl(
            options = listOf(
                TodoViewFilter.TODAY to stringResource(R.string.today),
                TodoViewFilter.UPCOMING to stringResource(R.string.upcoming),
                TodoViewFilter.LISTS to stringResource(R.string.lists),
            ),
            selected = viewFilter,
            onSelect = onSelectFilter,
            fillWidth = true,
            modifier = Modifier.fillMaxWidth(),
        )
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp)
                .clip(RoundedCornerShape(8.dp))
                .background(colors.subpane)
                .border(1.dp, colors.line, RoundedCornerShape(8.dp))
                .padding(start = 12.dp, end = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Box(modifier = Modifier.weight(1f)) {
                if (quickAddText.isEmpty()) {
                    Text(stringResource(R.string.add_task_placeholder), color = colors.faint, fontSize = 15.sp)
                }
                BasicTextField(
                    value = quickAddText,
                    onValueChange = { quickAddText = TodoLimits.capInput(it, SyncMutations.MAX_TODO_TITLE) },
                    singleLine = true,
                    textStyle = TextStyle(color = colors.ink, fontSize = 15.sp),
                    cursorBrush = SolidColor(colors.accent),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { submit() }),
                    modifier = Modifier.fillMaxWidth().testTag(TestTags.TODO_QUICK_ADD_FIELD),
                )
            }
            IconButton(
                onClick = submit,
                modifier = Modifier.size(36.dp).testTag(TestTags.TODO_QUICK_ADD_BUTTON),
            ) {
                Icon(Icons.Outlined.Add, stringResource(R.string.add_task_action), tint = colors.accent, modifier = Modifier.size(18.dp))
            }
        }
    }
}

@Composable
private fun TodosGroupedList(
    state: TonaUiState,
    onToggle: (String) -> Unit,
    onOpen: (String) -> Unit,
    onMove: (String, Boolean, List<String>) -> Unit,
    onDelete: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val todayLabel = stringResource(R.string.today)
    val upcomingLabel = stringResource(R.string.upcoming)
    val generalLabel = stringResource(R.string.todo_list_general)
    val groups = remember(state.todos, state.todoView, todayLabel, upcomingLabel, generalLabel) {
        groupTodos(state.todos, state.todoView, todayLabel, upcomingLabel, generalLabel)
    }
    LazyColumn(
        modifier = modifier,
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 4.dp),
    ) {
        groups.forEachIndexed { groupIdx, (header, items) ->
            val siblingIds = items.map { it.id }
            if (header != null) {
                item(key = "hdr-$groupIdx-$header") {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(top = 12.dp, bottom = 6.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(header, color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        Text(items.count { !it.done }.toString(), color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                    }
                }
            }
            itemsIndexed(items, key = { _, it -> it.id }) { idx, item ->
                TodoListRow(
                    item = item,
                    selected = item.id == state.activeTodoId,
                    viewFilter = state.todoView,
                    canMoveUp = idx > 0,
                    canMoveDown = idx < items.lastIndex,
                    onToggle = { onToggle(item.id) },
                    onOpen = { onOpen(item.id) },
                    onMoveUp = { onMove(item.id, true, siblingIds) },
                    onMoveDown = { onMove(item.id, false, siblingIds) },
                    onDelete = { onDelete(item.id) },
                )
                HorizontalDivider(color = colors.lineSubtle)
            }
        }
        item { Spacer(Modifier.height(24.dp)) }
    }
}

internal fun isTodayOrOverdueBucket(bucket: String): Boolean =
    bucket == "today" || bucket == "overdue"

internal fun groupTodos(
    todos: List<TodoItem>,
    filter: TodoViewFilter,
    todayLabel: String,
    upcomingLabel: String,
    generalLabel: String = WorkspaceCoordinator.CANONICAL_DEFAULT_LIST,
): List<Pair<String?, List<TodoItem>>> =
    when (filter) {
        TodoViewFilter.TODAY -> listOf(null to todos.filter { isTodayOrOverdueBucket(it.bucket) })
        TodoViewFilter.UPCOMING -> {
            val open = todos.filter { !it.done }
            listOf(
                todayLabel to open.filter { isTodayOrOverdueBucket(it.bucket) },
                upcomingLabel to open.filter { !isTodayOrOverdueBucket(it.bucket) },
            )
        }
        TodoViewFilter.LISTS -> todos
            .groupBy { it.listName.ifBlank { WorkspaceCoordinator.CANONICAL_DEFAULT_LIST } }
            .entries
            .map { (listKey, items) -> displayTodoListName(listKey, generalLabel) to items }
    }

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun TodoListRow(
    item: TodoItem,
    selected: Boolean,
    viewFilter: TodoViewFilter,
    canMoveUp: Boolean,
    canMoveDown: Boolean,
    onToggle: () -> Unit,
    onOpen: () -> Unit,
    onMoveUp: () -> Unit,
    onMoveDown: () -> Unit,
    onDelete: () -> Unit,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.todoRow(item.id))
            .background(if (selected) colors.activeSoft else colors.sheet)
            .clickable(onClick = onOpen)
            .padding(vertical = 10.dp),
        verticalAlignment = Alignment.Top,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        TodoCheckbox(item = item, onToggle = onToggle)
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Text(
                text = item.title,
                color = if (item.done) colors.muted else colors.ink,
                fontSize = 14.5.sp,
                fontWeight = FontWeight.Medium,
                textDecoration = if (item.done) TextDecoration.LineThrough else TextDecoration.None,
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                val todayLabel = stringResource(R.string.today)
                val todayIso = remember { java.time.LocalDate.now().toString() }
                val isTodayDue = item.due.equals("Today", ignoreCase = true) ||
                    item.due == todayLabel ||
                    item.due == todayIso
                if (item.due.isNotBlank() && !(viewFilter == TodoViewFilter.TODAY && isTodayDue)) {
                    Text(item.due, color = colors.muted, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                if (viewFilter != TodoViewFilter.LISTS && item.listName.isNotBlank()) {
                    val listDisplay = displayTodoListName(item.listName, stringResource(R.string.todo_list_general))
                    Text(listDisplay, color = colors.muted, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                if (item.pendingSync) {
                    Text(stringResource(R.string.pending_sync_badge), color = colors.accent, fontSize = 11.5.sp, fontWeight = FontWeight.Medium, maxLines = 1)
                }
                item.sourceLabel?.let {
                    Text(it, color = colors.accent, fontSize = 12.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (canMoveUp) {
                IconButton(onClick = onMoveUp, modifier = Modifier.size(28.dp).testTag(TestTags.todoMoveUp(item.id))) {
                    Icon(Icons.Outlined.ArrowUpward, stringResource(R.string.todo_move_up), tint = colors.muted, modifier = Modifier.size(15.dp))
                }
            }
            if (canMoveDown) {
                IconButton(onClick = onMoveDown, modifier = Modifier.size(28.dp).testTag(TestTags.todoMoveDown(item.id))) {
                    Icon(Icons.Outlined.ArrowDownward, stringResource(R.string.todo_move_down), tint = colors.muted, modifier = Modifier.size(15.dp))
                }
            }
            IconButton(onClick = onDelete, modifier = Modifier.size(28.dp).testTag(TestTags.todoDelete(item.id))) {
                Icon(Icons.Outlined.DeleteOutline, stringResource(R.string.todo_delete), tint = colors.muted, modifier = Modifier.size(15.dp))
            }
        }
    }
}

@Composable
private fun TodoCheckbox(item: TodoItem, onToggle: () -> Unit) {
    val colors = TonaTheme.colors
    val toggleDescription = stringResource(
        if (item.done) R.string.todo_mark_incomplete else R.string.todo_mark_complete,
        item.title,
    )
    Box(
        modifier = Modifier
            .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
            .testTag(TestTags.todoCheckbox(item.id))
            .clip(RoundedCornerShape(8.dp))
            .semantics { contentDescription = toggleDescription }
            .toggleable(
                value = item.done,
                role = Role.Checkbox,
                onValueChange = { onToggle() },
            ),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier = Modifier
                .size(20.dp)
                .clip(RoundedCornerShape(5.dp))
                .background(if (item.done) colors.inkSoft else colors.sheet)
                .border(1.5.dp, if (item.done) colors.inkSoft else colors.lineStrong, RoundedCornerShape(5.dp)),
            contentAlignment = Alignment.Center,
        ) {
            if (item.done) Icon(Icons.Outlined.Check, null, tint = colors.sheet, modifier = Modifier.size(14.dp))
        }
    }
}
