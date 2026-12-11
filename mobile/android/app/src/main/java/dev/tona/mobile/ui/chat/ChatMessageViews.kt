// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.chat

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowForward
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.GridView
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.tona.mobile.R
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.MessageSegment
import dev.tona.mobile.data.MessageSource
import dev.tona.mobile.ui.components.MarkdownBody
import dev.tona.mobile.ui.components.TonaAppIconTile
import dev.tona.mobile.ui.components.appendInlineMarkdown
import dev.tona.mobile.ui.theme.TonaTheme
import kotlinx.coroutines.flow.StateFlow

@Composable
internal fun EmptyChatView(
    onSelectStarter: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val starters = listOf(
        stringResource(R.string.starter_1),
        stringResource(R.string.starter_2),
        stringResource(R.string.starter_3),
    )
    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        TonaAppIconTile(tileSize = 48.dp)
        Spacer(Modifier.height(14.dp))
        Text(
            text = stringResource(R.string.empty_chat_title),
            color = colors.ink,
            fontSize = 18.sp,
            fontWeight = FontWeight.SemiBold,
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = stringResource(R.string.empty_chat_subtitle),
            color = colors.muted,
            fontSize = 13.5.sp,
            textAlign = TextAlign.Center,
            modifier = Modifier.widthIn(max = 280.dp),
        )
        Spacer(Modifier.height(18.dp))
        Column(
            modifier = Modifier.widthIn(max = 420.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            starters.forEach { prompt -> StarterPromptRow(prompt, onSelectStarter) }
        }
    }
}

@Composable
private fun StarterPromptRow(prompt: String, onSelect: (String) -> Unit) {
    val colors = TonaTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(colors.subpane)
            .border(1.dp, colors.line, RoundedCornerShape(12.dp))
            .clickable { onSelect(prompt) }
            .padding(horizontal = 14.dp, vertical = 12.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(text = prompt, color = colors.inkBody, fontSize = 13.5.sp, modifier = Modifier.weight(1f))
        Icon(
            imageVector = Icons.AutoMirrored.Outlined.ArrowForward,
            contentDescription = null,
            tint = colors.muted,
            modifier = Modifier.size(16.dp),
        )
    }
}

@Composable
internal fun UserMessageBubble(text: String) {
    val colors = TonaTheme.colors
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        Box(
            modifier = Modifier
                .widthIn(max = 320.dp)
                .clip(RoundedCornerShape(16.dp))
                .background(colors.surface)
                .padding(horizontal = 14.dp, vertical = 10.dp),
        ) {
            Text(text = text, color = colors.ink, fontSize = 14.5.sp, lineHeight = 21.sp)
        }
    }
}

internal fun ChatMessage.hasInlineCitations(): Boolean =
    paragraphs.any { segs -> segs.any { it is MessageSegment.Citation } }

internal fun ChatMessage.shouldRenderMarkdownBody(): Boolean =
    !streaming && text.isNotBlank() && !hasInlineCitations()

internal fun routeMessageSource(
    src: MessageSource,
    onOpenDocument: (String) -> Unit,
    onOpenNote: (String) -> Unit,
) {
    if (src.kind == "note") {
        onOpenNote(src.docId.substringBefore("#"))
    } else {
        onOpenDocument(src.docId)
    }
}

@Composable
internal fun AssistantMessageBlock(
    message: ChatMessage,
    widgetCount: Int,
    onOpenDocument: (String) -> Unit,
    onOpenCanvas: () -> Unit,
    streamingText: StateFlow<String>? = null,
    onOpenNote: (String) -> Unit = {},
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (message.streaming && streamingText != null) {
            StreamingAssistantText(streamingText = streamingText, fallbackText = message.text)
        } else if (message.shouldRenderMarkdownBody()) {
            MarkdownBody(markdown = message.text)
        } else {
            val blocks = message.paragraphs.ifEmpty {
                if (message.text.isNotBlank()) listOf(listOf(MessageSegment.Plain(message.text))) else emptyList()
            }
            blocks.forEach { segments -> CitedParagraph(segments, onOpenDocument) }
        }
        if (message.sources.isNotEmpty()) {
            SourcesStrip(message.sources, onOpenDocument, onOpenNote)
        }
        if (widgetCount > 0) {
            CanvasInlineCue(widgetCount, onOpenCanvas)
        }
    }
}

@Composable
private fun StreamingAssistantText(
    streamingText: StateFlow<String>,
    fallbackText: String,
) {
    val colors = TonaTheme.colors
    val liveText by streamingText.collectAsStateWithLifecycle()
    val shown = liveText.ifEmpty { fallbackText }
    if (shown.isNotEmpty()) {
        Text(text = shown, color = colors.inkBody, fontSize = 15.sp, lineHeight = 24.sp)
    }
}

@Composable
private fun CitedParagraph(
    segments: List<MessageSegment>,
    onOpenDocument: (String) -> Unit,
) {
    val colors = TonaTheme.colors
    val annotated = buildAnnotatedString {
        segments.forEach { seg ->
            when (seg) {
                is MessageSegment.Plain -> appendInlineMarkdown(seg.text, colors)
                is MessageSegment.Strong -> withStyle(
                    SpanStyle(fontWeight = FontWeight.SemiBold, color = colors.ink),
                ) { append(seg.text) }
                is MessageSegment.Citation -> {
                    val link = LinkAnnotation.Clickable(
                        tag = seg.docId,
                        styles = TextLinkStyles(
                            style = SpanStyle(
                                color = colors.inkSoft,
                                fontWeight = FontWeight.Normal,
                                textDecoration = TextDecoration.Underline,
                            ),
                        ),
                        linkInteractionListener = { onOpenDocument(seg.docId) },
                    )
                    withLink(link) {
                        append(seg.label)
                        withStyle(
                            SpanStyle(
                                color = colors.muted,
                                fontSize = 12.sp,
                                textDecoration = TextDecoration.None,
                            ),
                        ) { append(" [${seg.index}]") }
                    }
                }
            }
        }
    }
    Text(text = annotated, color = colors.inkBody, fontSize = 15.sp, lineHeight = 24.sp)
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SourcesStrip(
    sources: List<MessageSource>,
    onOpenDocument: (String) -> Unit,
    onOpenNote: (String) -> Unit,
) {
    val colors = TonaTheme.colors
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            text = stringResource(R.string.sources_label),
            color = colors.muted,
            fontSize = 12.sp,
            fontWeight = FontWeight.Normal,
            modifier = Modifier.padding(top = 4.dp, end = 2.dp),
        )
        sources.forEach { src ->
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .border(1.dp, colors.lineSubtle, RoundedCornerShape(6.dp))
                    .clickable { routeMessageSource(src, onOpenDocument, onOpenNote) }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Icon(
                    imageVector = Icons.Outlined.Description,
                    contentDescription = null,
                    tint = colors.muted,
                    modifier = Modifier.size(12.dp),
                )
                Text(text = src.label, color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.Normal)
            }
        }
    }
}

@Composable
private fun CanvasInlineCue(widgetCount: Int, onOpenCanvas: () -> Unit) {
    val colors = TonaTheme.colors
    val cueText = if (widgetCount == 1) {
        stringResource(R.string.canvas_added_one)
    } else {
        stringResource(R.string.canvas_added_many, widgetCount)
    }
    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .clickable(onClick = onOpenCanvas)
            .padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Icon(
            imageVector = Icons.Outlined.GridView,
            contentDescription = null,
            tint = colors.muted,
            modifier = Modifier.size(13.dp),
        )
        Text(text = cueText, color = colors.muted, fontSize = 12.sp, fontWeight = FontWeight.Medium)
        Icon(
            imageVector = Icons.AutoMirrored.Outlined.KeyboardArrowRight,
            contentDescription = null,
            tint = colors.muted,
            modifier = Modifier.size(15.dp),
        )
    }
}
