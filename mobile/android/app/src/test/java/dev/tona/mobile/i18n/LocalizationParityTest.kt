// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.i18n

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class LocalizationParityTest {
    private val formatSpecRegex = Regex("%(?:\\d+\\$)?[-#+ 0,(]*\\d*(?:\\.\\d+)?[bBhHsScCdoxXeEfgGaAtT%]")

    private val allowedIdenticalLoanwords = setOf(
        "tona",
        "Tona",
        "Chat",
        "Chats",
        "Canvas",
        "OK",
        "LAN",
        "VPN",
        "QR",
        "PDF",
        "URL",
        "Server",
        "System",
        "Widget",
    )

    private val allowedIdenticalKeys = setOf(
        "server_url_placeholder",
        "share_single_file_summary",
    )

    @Test
    fun englishAndGermanStringsHaveFullKeyAndFormatParity() {
        val resDir = locateResDir()
        val enStrings = parseStringsXml(File(resDir, "values/strings.xml"))
        val deStrings = parseStringsXml(File(resDir, "values-de/strings.xml"))

        assertTrue("Expected non-empty English strings.xml", enStrings.isNotEmpty())
        assertEquals("Missing German keys", emptySet<String>(), enStrings.keys - deStrings.keys)
        assertEquals("Extra German keys not in English", emptySet<String>(), deStrings.keys - enStrings.keys)

        val emptyEn = enStrings.filterValues { it.isBlank() }.keys
        val emptyDe = deStrings.filterValues { it.isBlank() }.keys
        assertEquals("Empty English string values", emptySet<String>(), emptyEn)
        assertEquals("Empty German string values", emptySet<String>(), emptyDe)

        val formatMismatches = mutableListOf<String>()
        val untranslated = mutableListOf<String>()
        for ((key, enVal) in enStrings) {
            val deVal = deStrings.getValue(key)
            val enSpecs = extractFormatSpecs(enVal)
            val deSpecs = extractFormatSpecs(deVal)
            if (enSpecs != deSpecs) {
                formatMismatches.add("$key: EN=$enSpecs vs DE=$deSpecs")
            }
            if (enVal == deVal && key !in allowedIdenticalKeys && enVal !in allowedIdenticalLoanwords) {
                untranslated.add("$key='$enVal'")
            }
        }
        assertTrue("Format specifier mismatches: $formatMismatches", formatMismatches.isEmpty())
        assertTrue("Untranslated identical strings in DE: $untranslated", untranslated.isEmpty())
        assertFalse("Expected at least 100 localized keys", enStrings.size < 100)
    }

    private fun extractFormatSpecs(value: String): List<String> =
        formatSpecRegex.findAll(value).map { it.value }.sorted().toList()

    private fun parseStringsXml(file: File): LinkedHashMap<String, String> {
        assertTrue("Missing strings resource file: ${file.absolutePath}", file.isFile)
        val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(file)
        val nodes = doc.getElementsByTagName("string")
        val map = LinkedHashMap<String, String>()
        for (i in 0 until nodes.length) {
            val el = nodes.item(i) as? Element ?: continue
            val name = el.getAttribute("name")
            assertFalse("Duplicate string key '$name' in ${file.name}", name in map)
            map[name] = el.textContent.trim()
        }
        return map
    }

    private fun locateResDir(): File {
        val candidates = listOf(
            File("src/main/res"),
            File("app/src/main/res"),
            File("mobile/android/app/src/main/res"),
        )
        return candidates.firstOrNull { it.isDirectory }
            ?: error("Unable to locate Android res/ directory from ${File(".").absolutePath}")
    }
}
