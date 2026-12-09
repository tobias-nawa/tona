// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CheckBox
import androidx.compose.material.icons.outlined.CheckBoxOutlineBlank
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.tona.mobile.ui.theme.TonaTheme

private sealed interface MdBlock {
    data class Heading(val level: Int, val text: String) : MdBlock
    data class Paragraph(val text: String) : MdBlock
    data class Bullet(val text: String) : MdBlock
    data class Numbered(val prefix: String, val text: String) : MdBlock
    data class Checklist(val checked: Boolean, val text: String) : MdBlock
    data class Quote(val text: String) : MdBlock
    data class Code(val language: String, val content: String) : MdBlock
    data object Divider : MdBlock
}

@Composable
fun MarkdownBody(
    markdown: String,
    modifier: Modifier = Modifier,
) {
    val colors = TonaTheme.colors
    val blocks = remember(markdown) { parseMarkdownBlocks(markdown) }
    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        blocks.forEach { block ->
            when (block) {
                is MdBlock.Heading -> {
                    val size = when (block.level) {
                        1 -> 19.sp
                        2 -> 16.5.sp
                        3 -> 15.sp
                        else -> 14.5.sp
                    }
                    Text(
                        text = inlineMarkdown(block.text),
                        color = colors.ink,
                        fontSize = size,
                        fontWeight = FontWeight.SemiBold,
                        lineHeight = (size.value + 6f).sp,
                        modifier = Modifier.padding(top = if (block.level == 1) 4.dp else 6.dp),
                    )
                }

                is MdBlock.Paragraph -> {
                    Text(
                        text = inlineMarkdown(block.text),
                        color = colors.inkBody,
                        fontSize = 14.5.sp,
                        lineHeight = 23.sp,
                    )
                }

                is MdBlock.Bullet -> {
                    Row(
                        modifier = Modifier.padding(start = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Text("\u2022", color = colors.muted, fontSize = 14.5.sp, fontWeight = FontWeight.SemiBold)
                        Text(inlineMarkdown(block.text), color = colors.inkBody, fontSize = 14.5.sp, lineHeight = 22.sp)
                    }
                }

                is MdBlock.Numbered -> {
                    Row(
                        modifier = Modifier.padding(start = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Text(
                            block.prefix,
                            color = colors.muted,
                            fontSize = 13.5.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(inlineMarkdown(block.text), color = colors.inkBody, fontSize = 14.5.sp, lineHeight = 22.sp)
                    }
                }

                is MdBlock.Checklist -> {
                    Row(
                        modifier = Modifier.padding(start = 2.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Icon(
                            imageVector = if (block.checked) Icons.Outlined.CheckBox else Icons.Outlined.CheckBoxOutlineBlank,
                            contentDescription = null,
                            tint = if (block.checked) colors.accent else colors.muted,
                            modifier = Modifier.size(16.dp),
                        )
                        Text(
                            text = inlineMarkdown(block.text),
                            color = if (block.checked) colors.muted else colors.inkBody,
                            fontSize = 14.5.sp,
                            lineHeight = 22.sp,
                            textDecoration = if (block.checked) TextDecoration.LineThrough else TextDecoration.None,
                        )
                    }
                }

                is MdBlock.Quote -> {
                    Row(
                        modifier = Modifier.fillMaxWidth().height(IntrinsicSize.Min).padding(vertical = 2.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .width(2.5.dp)
                                .fillMaxHeight()
                                .clip(RoundedCornerShape(2.dp))
                                .background(colors.lineStrong),
                        )
                        Text(
                            text = inlineMarkdown(block.text),
                            color = colors.inkSoft,
                            fontSize = 14.sp,
                            fontStyle = FontStyle.Italic,
                            lineHeight = 21.sp,
                        )
                    }
                }

                is MdBlock.Code -> {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(colors.subpane)
                            .border(1.dp, colors.line, RoundedCornerShape(8.dp))
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        if (block.language.isNotEmpty()) {
                            Text(
                                text = block.language,
                                color = colors.muted,
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Medium,
                            )
                        }
                        Text(
                            text = block.content,
                            color = colors.ink,
                            fontSize = 12.5.sp,
                            fontFamily = FontFamily.Monospace,
                            lineHeight = 19.sp,
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                        )
                    }
                }

                MdBlock.Divider -> {
                    HorizontalDivider(color = colors.line, modifier = Modifier.padding(vertical = 4.dp))
                }
            }
        }
    }
}

@Composable
private fun inlineMarkdown(raw: String): AnnotatedString {
    val colors = TonaTheme.colors
    return buildAnnotatedString {
        var i = 0
        while (i < raw.length) {
            when {
                raw.startsWith("**", i) -> {
                    val end = raw.indexOf("**", i + 2)
                    if (end > i + 2) {
                        withStyle(SpanStyle(fontWeight = FontWeight.SemiBold, color = colors.ink)) {
                            append(raw.substring(i + 2, end))
                        }
                        i = end + 2
                    } else {
                        append(raw[i++])
                    }
                }
                raw[i] == '`' -> {
                    val end = raw.indexOf('`', i + 1)
                    if (end > i + 1) {
                        withStyle(
                            SpanStyle(
                                fontFamily = FontFamily.Monospace,
                                background = colors.subpane,
                                color = colors.ink,
                            ),
                        ) {
                            append(raw.substring(i + 1, end))
                        }
                        i = end + 1
                    } else {
                        append(raw[i++])
                    }
                }
                raw[i] == '*' && !raw.startsWith("**", i) -> {
                    val end = raw.indexOf('*', i + 1)
                    if (end > i + 1) {
                        withStyle(SpanStyle(fontStyle = FontStyle.Italic)) {
                            append(raw.substring(i + 1, end))
                        }
                        i = end + 1
                    } else {
                        append(raw[i++])
                    }
                }
                else -> append(raw[i++])
            }
        }
    }
}

private fun parseMarkdownBlocks(source: String): List<MdBlock> {
    val lines = source.replace("\r\n", "\n").split("\n")
    val blocks = mutableListOf<MdBlock>()
    val para = mutableListOf<String>()
    var inCode = false
    var codeLang = ""
    val codeLines = mutableListOf<String>()

    fun flushPara() {
        if (para.isNotEmpty()) {
            blocks.add(MdBlock.Paragraph(para.joinToString("\n")))
            para.clear()
        }
    }

    for (line in lines) {
        val trimmed = line.trim()
        if (inCode) {
            if (trimmed.startsWith("```")) {
                blocks.add(MdBlock.Code(codeLang, codeLines.joinToString("\n")))
                codeLines.clear()
                codeLang = ""
                inCode = false
            } else {
                codeLines.add(line)
            }
            continue
        }
        if (trimmed.startsWith("```")) {
            flushPara()
            inCode = true
            codeLang = trimmed.removePrefix("```").trim()
            continue
        }
        if (trimmed.isEmpty()) {
            flushPara()
            continue
        }
        if (trimmed == "---" || trimmed == "***" || trimmed == "___") {
            flushPara()
            blocks.add(MdBlock.Divider)
            continue
        }
        val heading = parseHeadingLine(trimmed)
        if (heading != null) {
            flushPara()
            blocks.add(heading)
            continue
        }
        val check = parseChecklistLine(trimmed)
        if (check != null) {
            flushPara()
            blocks.add(check)
            continue
        }
        if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
            flushPara()
            blocks.add(MdBlock.Bullet(trimmed.drop(2)))
            continue
        }
        val numbered = parseNumberedLine(trimmed)
        if (numbered != null) {
            flushPara()
            blocks.add(numbered)
            continue
        }
        if (trimmed.startsWith("> ")) {
            flushPara()
            blocks.add(MdBlock.Quote(trimmed.drop(2)))
            continue
        }
        para.add(line)
    }
    if (inCode) blocks.add(MdBlock.Code(codeLang, codeLines.joinToString("\n")))
    flushPara()
    return blocks
}

private fun parseHeadingLine(line: String): MdBlock.Heading? {
    val hashes = line.takeWhile { it == '#' }.length
    if (hashes in 1..6 && line.length > hashes && line[hashes] == ' ') {
        return MdBlock.Heading(hashes, line.substring(hashes + 1).trim())
    }
    return null
}

private fun parseChecklistLine(line: String): MdBlock.Checklist? {
    for (p in listOf("- [ ] ", "* [ ] ")) {
        if (line.startsWith(p)) return MdBlock.Checklist(false, line.removePrefix(p))
    }
    for (p in listOf("- [x] ", "- [X] ", "* [x] ", "* [X] ")) {
        if (line.startsWith(p)) return MdBlock.Checklist(true, line.removePrefix(p))
    }
    return null
}

private fun parseNumberedLine(line: String): MdBlock.Numbered? {
    val dot = line.indexOf('.')
    if (dot <= 0 || dot + 1 >= line.length || line[dot + 1] != ' ') return null
    val num = line.substring(0, dot)
    if (!num.all { it.isDigit() }) return null
    return MdBlock.Numbered("$num.", line.substring(dot + 2))
}
