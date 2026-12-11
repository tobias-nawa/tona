// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import dev.tona.mobile.data.ChatMessage
import dev.tona.mobile.data.MessageSegment
import dev.tona.mobile.ui.chat.hasInlineCitations
import dev.tona.mobile.ui.chat.shouldRenderMarkdownBody
import dev.tona.mobile.ui.components.MdBlock
import dev.tona.mobile.ui.components.parseInlineMarkdown
import dev.tona.mobile.ui.components.parseMarkdownBlocks
import dev.tona.mobile.ui.theme.LightTonaColors
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatMarkdownTest {

    @Test
    fun assistantMessageRoutingUsesMarkdownBodyForLiveMessagesWithoutCitations() {
        val live = ChatMessage(
            id = "a-1",
            role = "assistant",
            text = "**Summary**\n- First item\n- Second item",
        )
        assertFalse(live.hasInlineCitations())
        assertTrue(live.shouldRenderMarkdownBody())

        val streaming = live.copy(streaming = true)
        assertFalse(streaming.shouldRenderMarkdownBody())

        val cited = ChatMessage(
            id = "a-2",
            role = "assistant",
            text = "See invoice",
            paragraphs = listOf(
                listOf(
                    MessageSegment.Plain("See **invoice** "),
                    MessageSegment.Citation(label = "Acme", index = "1", docId = "doc-1"),
                ),
            ),
        )
        assertTrue(cited.hasInlineCitations())
        assertFalse(cited.shouldRenderMarkdownBody())

        val demoOnlyParagraphs = ChatMessage(
            id = "a-3",
            role = "assistant",
            paragraphs = listOf(listOf(MessageSegment.Strong("Helios-9"))),
        )
        assertFalse(demoOnlyParagraphs.shouldRenderMarkdownBody())
    }

    @Test
    fun parseMarkdownBlocksHandlesHeadingsListsAndFencedCode() {
        val md = """
            ## Checklist
            Intro line
            - **Bold** bullet
            * *Italic* bullet
            1. First `code` step
            ```kotlin
            val x = 42
            ```
        """.trimIndent()

        val blocks = parseMarkdownBlocks(md)
        assertEquals(
            listOf(
                MdBlock.Heading(2, "Checklist"),
                MdBlock.Paragraph("Intro line"),
                MdBlock.Bullet("**Bold** bullet"),
                MdBlock.Bullet("*Italic* bullet"),
                MdBlock.Numbered("1.", "First `code` step"),
                MdBlock.Code("kotlin", "val x = 42"),
            ),
            blocks,
        )
    }

    @Test
    fun parseInlineMarkdownFormatsEmphasisAndCodeWhilePreservingInfixPunctuation() {
        val formatted = parseInlineMarkdown(
            "Use **bold**, __strong__, *italic*, and `INV-42` (keep A*B, 2 * 3 * 4, foo_bar).",
            LightTonaColors,
        )
        assertEquals(
            "Use bold, strong, italic, and INV-42 (keep A*B, 2 * 3 * 4, foo_bar).",
            formatted.text,
        )
        assertTrue(formatted.spanStyles.any { it.item.fontWeight == FontWeight.SemiBold })
        assertTrue(formatted.spanStyles.any { it.item.fontStyle == FontStyle.Italic })
        assertTrue(formatted.spanStyles.any { it.item.fontFamily == FontFamily.Monospace })
    }
}
