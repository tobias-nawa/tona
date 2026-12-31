// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

object DemoRepository {
    val demoModels: List<ModelOption> = listOf(
        ModelOption(id = "ornith-1.5-35b", name = "Ornith 1.5 35B", loaded = true),
        ModelOption(id = "qwen-4-35b-a3b", name = "Qwen 4 35B A3B", loaded = false),
        ModelOption(id = "ministral-3-14b", name = "Ministral 3 14B", loaded = false),
    )

    val demoDiscoveredServers: List<DiscoveredServer> = listOf(
        DiscoveredServer(name = "Studio Workstation", host = "192.168.1.50", port = 8667, transport = "LAN"),
        DiscoveredServer(name = "Home Server", host = "tona.ts.net", port = 443, transport = "HTTPS"),
    )

    fun initialChats(): List<ChatThread> = listOf(
        chatHeliosAndSonnenberg(),
        chatCloudCosts(),
        chatTaxChecklist(),
        chatMaterialSpecs(),
    )

    fun initialTodos(): List<TodoItem> = DemoWorkspaceData.initialTodos()

    fun initialDocuments(): List<DocumentItem> = DemoWorkspaceData.initialDocuments()

    fun initialNotes(): List<NoteItem> = DemoWorkspaceData.initialNotes()

    private fun chatHeliosAndSonnenberg(): ChatThread = ChatThread(
        id = "c1",
        title = "Helios-9 flange & Sonnenberg",
        group = "today",
        updated = "09:38",
        widgets = listOf(
            CanvasWidget.Chart(
                id = "w-helios-chart",
                title = "Helios-9 Operating Curve",
                meta = "24 Nm · 6.5 bar",
                isBar = false,
                points = listOf(
                    ChartPoint("Step 1", 10.0, "10 Nm"),
                    ChartPoint("Step 2", 16.0, "16 Nm"),
                    ChartPoint("Step 3", 20.0, "20 Nm"),
                    ChartPoint("Step 4", 24.0, "24 Nm"),
                    ChartPoint("Hold", 24.0, "24 Nm"),
                ),
                maxValue = 28.0,
            ),
            CanvasWidget.Calculator(
                id = "w-calc-c1",
                title = "Calculator",
                expression = "2450 * 1.19",
                history = listOf(
                    CalcHistoryEntry("1193.28 * 1.19", "1420"),
                    CalcHistoryEntry("4 * 270", "1080"),
                ),
            ),
        ),
        messages = listOf(
            ChatMessage(
                id = "c1-m1",
                role = "user",
                text = "What torque spec does the Helios-9 flange require, and is the Sonnenberg replacement bracket invoice due this week?",
            ),
            ChatMessage(
                id = "c1-m2",
                role = "assistant",
                paragraphs = listOf(
                    listOf(
                        MessageSegment.Plain("Tighten the M8 flange bolts in a cross pattern to "),
                        MessageSegment.Strong("24 Nm"),
                        MessageSegment.Plain(" after checking the Viton O-ring seat, as specified in "),
                        MessageSegment.Citation("Helios-9 Manual (p. 4)", "1", "doc-helios"),
                        MessageSegment.Plain("."),
                    ),
                    listOf(
                        MessageSegment.Plain("For the bracket order, "),
                        MessageSegment.Citation("Sonnenberg Metalworks", "2", "doc-sonnenberg"),
                        MessageSegment.Plain(" lists "),
                        MessageSegment.Strong("EUR 1,420.00"),
                        MessageSegment.Plain(" net-14 due on "),
                        MessageSegment.Strong("Apr 14"),
                        MessageSegment.Plain(" (this Friday). A matching task is already tracked in your Today list."),
                    ),
                ),
                sources = listOf(
                    MessageSource("doc-helios", "Helios-9 Manual"),
                    MessageSource("doc-sonnenberg", "Sonnenberg Metalworks"),
                ),
            ),
        ),
    )

    private fun chatCloudCosts(): ChatThread = ChatThread(
        id = "c2",
        title = "Review Q1 cloud costs",
        group = "today",
        updated = "08:14",
        widgets = listOf(
            CanvasWidget.Chart(
                id = "w-cloud-chart",
                title = "Q1 Cloud Costs (EUR)",
                meta = "EUR 518.40 total",
                isBar = true,
                points = listOf(
                    ChartPoint("Jan", 162.4, "162.40"),
                    ChartPoint("Feb", 171.8, "171.80"),
                    ChartPoint("Mar", 184.2, "184.20"),
                ),
                maxValue = 210.0,
            ),
            CanvasWidget.KeyPoints(
                id = "w-cloud-kp",
                title = "Q1 Cloud Summary",
                meta = "eu-central-1",
                rows = listOf(
                    KeyPointRow("Q1 total", "EUR 518.40"),
                    KeyPointRow("Primary share", "S3 Glacier (77.5%)"),
                    KeyPointRow("March delta", "+7.2% vs Feb"),
                    KeyPointRow("Tax status", "Reverse charge verified"),
                ),
            ),
            CanvasWidget.Calculator(
                id = "w-calc-c2",
                title = "Calculator",
                expression = "162.40 + 171.80 + 184.20",
                history = listOf(CalcHistoryEntry("142.80 / 184.20 * 100", "77.52")),
            ),
        ),
        messages = listOf(
            ChatMessage(
                id = "c2-m1",
                role = "user",
                text = "What were our March AWS costs and is the reverse-charge note present?",
            ),
            ChatMessage(
                id = "c2-m2",
                role = "assistant",
                paragraphs = listOf(
                    listOf(
                        MessageSegment.Plain("According to "),
                        MessageSegment.Citation("AWS Europe SARL (March)", "1", "doc-aws-mar"),
                        MessageSegment.Plain(", total charges were "),
                        MessageSegment.Strong("EUR 184.20"),
                        MessageSegment.Plain(" across S3 Glacier Deep Archive (142.80), Route 53 (18.40), and CloudFront (23.00)."),
                    ),
                    listOf(
                        MessageSegment.Plain("The reverse-charge notice is included and matches "),
                        MessageSegment.Citation("VAT Pre-Filing Q1 2026", "2", "doc-elster"),
                        MessageSegment.Plain("."),
                    ),
                ),
                sources = listOf(
                    MessageSource("doc-aws-mar", "AWS Europe SARL"),
                    MessageSource("doc-elster", "VAT Q1 2026"),
                ),
            ),
        ),
    )

    private fun chatTaxChecklist(): ChatThread = ChatThread(
        id = "c3",
        title = "Tax 2026 checklist",
        group = "earlier",
        updated = "Apr 05",
        widgets = listOf(
            CanvasWidget.Calculator(
                id = "w-calc-c3",
                title = "VAT Balance",
                expression = "612.40 - 226.72",
                history = listOf(CalcHistoryEntry("1180.00 - 567.60", "612.4")),
            ),
        ),
        messages = listOf(
            ChatMessage(
                id = "c3-m1",
                role = "user",
                text = "Which items remain open for Q1 VAT filing?",
            ),
            ChatMessage(
                id = "c3-m2",
                role = "assistant",
                paragraphs = listOf(
                    listOf(
                        MessageSegment.Plain("In "),
                        MessageSegment.Citation("VAT Pre-Filing Q1 2026", "1", "doc-elster"),
                        MessageSegment.Plain(", the current payable balance is "),
                        MessageSegment.Strong("EUR 612.40"),
                        MessageSegment.Plain(". Booking "),
                        MessageSegment.Citation("Sonnenberg Metalworks", "2", "doc-sonnenberg"),
                        MessageSegment.Plain(" deducts EUR 226.72 input VAT for a net balance of "),
                        MessageSegment.Strong("EUR 385.68"),
                        MessageSegment.Plain("."),
                    ),
                ),
                sources = listOf(
                    MessageSource("doc-elster", "VAT Q1 2026"),
                    MessageSource("doc-sonnenberg", "Sonnenberg Metalworks"),
                ),
            ),
        ),
    )

    private fun chatMaterialSpecs(): ChatThread = ChatThread(
        id = "c4",
        title = "Local material PDFs",
        group = "earlier",
        updated = "Mar 29",
        widgets = listOf(
            CanvasWidget.KeyPoints(
                id = "w-mat-kp",
                title = "Helios-9 Material & Seal Spec",
                meta = "Rev. 3.2",
                rows = listOf(
                    KeyPointRow("Flange bolts", "M8 A4 · 24 Nm"),
                    KeyPointRow("O-ring compound", "Viton · 0.12 mm"),
                    KeyPointRow("Bracket alloy", "CNC Al-6061 (4x)"),
                    KeyPointRow("Pressure limit", "6.5 bar · 500 h"),
                ),
            ),
        ),
        messages = listOf(
            ChatMessage(
                id = "c4-m1",
                role = "user",
                text = "What seal material and pressure limit are approved in the Helios-9 manual?",
            ),
            ChatMessage(
                id = "c4-m2",
                role = "assistant",
                paragraphs = listOf(
                    listOf(
                        MessageSegment.Plain("Sections 2.4 and 4.2 in "),
                        MessageSegment.Citation("Helios-9 Manual (Rev. 3.2)", "1", "doc-helios"),
                        MessageSegment.Plain(" approve Viton O-rings up to "),
                        MessageSegment.Strong("6.5 bar"),
                        MessageSegment.Plain(" with a "),
                        MessageSegment.Strong("500-hour"),
                        MessageSegment.Plain(" inspection interval."),
                    ),
                ),
                sources = listOf(MessageSource("doc-helios", "Helios-9 Manual")),
            ),
        ),
    )

    fun demoReplyFor(prompt: String, idSuffix: String): ChatMessage = ChatMessage(
        id = "demo-asst-$idSuffix",
        role = "assistant",
        paragraphs = listOf(
            listOf(
                MessageSegment.Plain("Checked your local archive for \""),
                MessageSegment.Plain(prompt.take(64)),
                MessageSegment.Plain("\": "),
                MessageSegment.Citation("Sonnenberg Metalworks", "1", "doc-sonnenberg"),
                MessageSegment.Plain(" totals "),
                MessageSegment.Strong("EUR 1,420.00"),
                MessageSegment.Plain(" due Apr 14, and your Today list is up to date."),
            ),
        ),
        sources = listOf(MessageSource("doc-sonnenberg", "Sonnenberg Metalworks")),
    )

    fun demoScannedDocument(idSuffix: String): DocumentItem = DocumentItem(
        id = "doc-scan-$idSuffix",
        title = "AWS Europe SARL - Receipt #0411",
        filename = "2026-04-11-aws-receipt.pdf",
        folder = "Cloud / AWS",
        date = "Today",
        amount = "EUR 42.80",
        pages = 1,
        summary = "Scanned receipt auto-classified into Cloud / AWS. S3 backup storage and Route 53 queries including 19% VAT.",
        lineItems = listOf(
            DocumentLineItem("S3 Backup Storage", "EUR 31.40"),
            DocumentLineItem("Route 53 Queries", "EUR 4.57"),
            DocumentLineItem("VAT (19%)", "EUR 6.83"),
        ),
    )

    fun demoSearch(
        query: String,
        chats: List<ChatThread>,
        docs: List<DocumentItem>,
        notes: List<NoteItem>,
        todos: List<TodoItem> = emptyList(),
    ): List<SearchHitItem> {
        val q = query.trim().lowercase()
        if (q.isEmpty()) return emptyList()
        val hits = mutableListOf<SearchHitItem>()
        notes.filter {
            it.title.lowercase().contains(q) ||
                it.versions.lastOrNull()?.body?.lowercase()?.contains(q) == true
        }.forEach {
            hits.add(SearchHitItem("note", it.id, it.title, it.updated))
        }
        docs.filter {
            it.title.lowercase().contains(q) ||
                it.folder.lowercase().contains(q) ||
                it.summary.lowercase().contains(q)
        }.forEach {
            hits.add(SearchHitItem("document", it.id, it.title, "${it.folder} · ${it.amount}"))
        }
        chats.filter {
            it.title.lowercase().contains(q) ||
                it.messages.any { m -> m.text.lowercase().contains(q) }
        }.forEach {
            hits.add(SearchHitItem("chat", it.id, it.title, it.updated))
        }
        todos.filter {
            it.title.lowercase().contains(q) ||
                it.listName.lowercase().contains(q) ||
                it.steps.any { s -> s.text.lowercase().contains(q) }
        }.forEach {
            val snippet = listOf(it.listName, it.due).filter(String::isNotBlank).joinToString(" · ")
            hits.add(SearchHitItem("todo", it.id, it.title, snippet))
        }
        return hits
    }
}
