// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalDrawerSheet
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
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.R
import dev.tona.mobile.data.ChatThread
import dev.tona.mobile.ui.TestTags
import dev.tona.mobile.ui.components.localizedTimestampLabel
import dev.tona.mobile.ui.theme.TonaTheme

@Composable
fun ChatsDrawerContent(
    chats: List<ChatThread>,
    activeChatId: String?,
    onSelectChat: (String) -> Unit,
    onNewChat: () -> Unit,
    onClose: () -> Unit,
) {
    val colors = TonaTheme.colors
    var query by rememberSaveable { mutableStateOf("") }
    val filtered = remember(chats, query) {
        val q = query.trim().lowercase()
        if (q.isEmpty()) chats else chats.filter { it.title.lowercase().contains(q) }
    }

    ModalDrawerSheet(
        drawerContainerColor = colors.sheet,
        modifier = Modifier.widthIn(max = 320.dp),
    ) {
        Column(modifier = Modifier.fillMaxHeight().statusBarsPadding().padding(horizontal = 12.dp)) {
            DrawerHeader(onClose = onClose)
            DrawerSearchField(query = query, onQueryChange = { query = it })
            Spacer(Modifier.height(10.dp))
            NewChatButton(onClick = onNewChat)
            Spacer(Modifier.height(8.dp))
            DrawerThreadList(
                chats = filtered,
                activeChatId = activeChatId,
                onSelectChat = onSelectChat,
                modifier = Modifier.weight(1f),
            )
        }
    }
}

@Composable
private fun DrawerHeader(onClose: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier.fillMaxWidth().height(48.dp).padding(start = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.chats_title), color = colors.ink, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
        IconButton(onClick = onClose) {
            Icon(Icons.Outlined.Close, stringResource(R.string.close), tint = colors.inkSoft, modifier = Modifier.size(20.dp))
        }
    }
}

@Composable
private fun DrawerSearchField(query: String, onQueryChange: (String) -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(42.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.surface)
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(Icons.Outlined.Search, null, tint = colors.muted, modifier = Modifier.size(16.dp))
        Box(modifier = Modifier.weight(1f)) {
            if (query.isEmpty()) {
                Text(stringResource(R.string.search_chats_placeholder), color = colors.faint, fontSize = 14.5.sp)
            }
            BasicTextField(
                value = query,
                onValueChange = onQueryChange,
                singleLine = true,
                textStyle = TextStyle(color = colors.ink, fontSize = 14.5.sp),
                cursorBrush = SolidColor(colors.accent),
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

@Composable
private fun NewChatButton(onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.DRAWER_NEW_CHAT)
            .height(44.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(colors.subpane)
            .border(1.dp, colors.line, RoundedCornerShape(8.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Icon(Icons.Outlined.Add, null, tint = colors.accent, modifier = Modifier.size(18.dp))
        Text(stringResource(R.string.new_chat), color = colors.ink, fontSize = 14.sp, fontWeight = FontWeight.Medium)
    }
}

@Composable
private fun DrawerThreadList(
    chats: List<ChatThread>,
    activeChatId: String?,
    onSelectChat: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val todayChats = chats.filter { it.group == "today" }
    val earlierChats = chats.filter { it.group != "today" }
    LazyColumn(modifier = modifier, verticalArrangement = Arrangement.spacedBy(2.dp)) {
        if (todayChats.isNotEmpty()) {
            item { DrawerGroupHeader(stringResource(R.string.today)) }
            items(todayChats, key = { it.id }) { ChatThreadRow(it, it.id == activeChatId) { onSelectChat(it.id) } }
        }
        if (earlierChats.isNotEmpty()) {
            item { DrawerGroupHeader(stringResource(R.string.earlier)) }
            items(earlierChats, key = { it.id }) { ChatThreadRow(it, it.id == activeChatId) { onSelectChat(it.id) } }
        }
        if (todayChats.isEmpty() && earlierChats.isEmpty()) {
            item {
                Text(stringResource(R.string.no_matches), color = colors.muted, fontSize = 13.sp, modifier = Modifier.padding(16.dp))
            }
        }
    }
}

@Composable
private fun DrawerGroupHeader(label: String) {
    Text(
        text = label,
        color = TonaTheme.colors.muted,
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp),
    )
}

@Composable
private fun ChatThreadRow(thread: ChatThread, selected: Boolean, onClick: () -> Unit) {
    val colors = TonaTheme.colors
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(TestTags.chatThreadRow(thread.id))
            .clip(RoundedCornerShape(8.dp))
            .background(if (selected) colors.activeSoft else colors.sheet)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 9.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text(
            text = thread.title,
            color = if (selected) colors.accent else colors.ink,
            fontSize = 14.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Text(
            text = stringResource(R.string.chat_messages_count, localizedTimestampLabel(thread.updated), thread.messages.size),
            color = colors.muted,
            fontSize = 12.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
