// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.todos

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.TodoItem
import dev.tona.mobile.data.TodoViewFilter
import dev.tona.mobile.data.TonaAppViewModel
import dev.tona.mobile.data.TonaUiState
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
    var quickAddText by remember { mutableStateOf("") }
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
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(Icons.Outlined.Add, null, tint = colors.muted, modifier = Modifier.size(18.dp))
            Box(modifier = Modifier.weight(1f)) {
                if (quickAddText.isEmpty()) {
                    Text(stringResource(R.string.add_task_placeholder), color = colors.faint, fontSize = 15.sp)
                }
                BasicTextField(
                    value = quickAddText,
                    onValueChange = { quickAddText = it },
                    singleLine = true,
                    textStyle = TextStyle(color = colors.ink, fontSize = 15.sp),
                    cursorBrush = SolidColor(colors.accent),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(
                        onDone = {
                            if (quickAddText.isNotBlank()) {
                                onQuickAdd(quickAddText)
                                quickAddText = ""
                            }
                        },
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}

@Composable
private fun TodosGroupedList(
    state: TonaUiState,
    onToggle: (String) -> Unit,
    onOpen: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val groups = remember(state.todos, state.todoView) { groupTodos(state.todos, state.todoView) }
    LazyColumn(
        modifier = modifier,
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 4.dp),
    ) {
        groups.forEach { (header, items) ->
            if (header != null) {
                item(key = "hdr-$header") {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(top = 12.dp, bottom = 6.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(header, color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        Text(items.count { !it.done }.toString(), color = colors.muted, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                    }
                }
            }
            items(items, key = { it.id }) { item ->
                TodoListRow(
                    item = item,
                    selected = item.id == state.activeTodoId,
                    viewFilter = state.todoView,
                    onToggle = { onToggle(item.id) },
                    onOpen = { onOpen(item.id) },
                )
                HorizontalDivider(color = colors.lineSubtle)
            }
        }
        item { Spacer(Modifier.height(24.dp)) }
    }
}

private fun groupTodos(todos: List<TodoItem>, filter: TodoViewFilter): List<Pair<String?, List<TodoItem>>> =
    when (filter) {
        TodoViewFilter.TODAY -> listOf(null to todos.filter { it.bucket == "today" })
        TodoViewFilter.UPCOMING -> {
            val open = todos.filter { !it.done }
            listOf(
                "Today" to open.filter { it.bucket == "today" },
                "Upcoming" to open.filter { it.bucket != "today" },
            )
        }
        TodoViewFilter.LISTS -> todos.groupBy { it.listName }.entries.map { it.key to it.value }
    }

@Composable
private fun TodoListRow(
    item: TodoItem,
    selected: Boolean,
    viewFilter: TodoViewFilter,
    onToggle: () -> Unit,
    onOpen: () -> Unit,
) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(if (selected) colors.activeSoft else colors.sheet)
            .clickable(onClick = onOpen)
            .padding(vertical = 10.dp),
        verticalAlignment = Alignment.Top,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(
            modifier = Modifier.size(28.dp).clip(RoundedCornerShape(6.dp)).clickable(onClick = onToggle),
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
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Text(
                text = item.title,
                color = if (item.done) colors.muted else colors.ink,
                fontSize = 14.5.sp,
                fontWeight = FontWeight.Medium,
                textDecoration = if (item.done) TextDecoration.LineThrough else TextDecoration.None,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (item.due.isNotBlank() && !(viewFilter == TodoViewFilter.TODAY && item.due == "Today")) {
                    Text(item.due, color = colors.muted, fontSize = 12.sp)
                }
                if (viewFilter != TodoViewFilter.LISTS && item.listName.isNotBlank()) {
                    Text(item.listName, color = colors.muted, fontSize = 12.sp)
                }
                item.sourceLabel?.let { Text(it, color = colors.accent, fontSize = 12.sp, fontWeight = FontWeight.Medium) }
            }
        }
    }
}
