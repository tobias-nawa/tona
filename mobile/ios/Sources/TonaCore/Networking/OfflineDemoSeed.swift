// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum OfflineDemoSeed {
    public static func makeModels() -> [ModelInfo] {
        [
            ModelInfo(id: "ornith-1.5-35b", name: "Ornith 1.5 35B", state: "loaded"),
            ModelInfo(id: "qwen3-30b-a3b", name: "Qwen 3 30B A3B", state: "installed"),
            ModelInfo(id: "gemma3-27b", name: "Gemma 3 27B", state: "installed"),
        ]
    }

    public static func makeChats() -> [ChatDetail] {
        let now = Date()
        let earlier = now.addingTimeInterval(-3 * 86_400)
        return [
            ChatDetail(
                id: "c1",
                title: "Helios-9 flange & Sonnenberg",
                created: now.addingTimeInterval(-3600),
                updated: now.addingTimeInterval(-600),
                messages: [
                    ChatMessage(
                        id: "m1",
                        role: "user",
                        content: "What torque spec does the Helios-9 flange require, and is the Sonnenberg replacement bracket invoice due this week?",
                        time: now.addingTimeInterval(-700)
                    ),
                    ChatMessage(
                        id: "m2",
                        role: "assistant",
                        content: "Tighten the M8 flange bolts in a cross pattern to **24 Nm** after checking the Viton O-ring seat, as specified in Helios-9 Manual (p. 4).\n\nFor the bracket order, Sonnenberg Metalworks lists **\u{20AC}1,420.00** net-14 due on **Apr 14** (this Friday). A matching task is already tracked in your Today list.",
                        citations: [
                            Citation(kind: "document", id: "doc-helios", title: "Helios-9 Manual", page: 4),
                            Citation(kind: "document", id: "doc-sonnenberg", title: "Sonnenberg Metalworks", page: 1),
                        ],
                        time: now.addingTimeInterval(-600)
                    ),
                ]
            ),
            ChatDetail(
                id: "c2",
                title: "Q1 cloud costs review",
                created: now.addingTimeInterval(-7200),
                updated: now.addingTimeInterval(-5400),
                messages: [
                    ChatMessage(
                        id: "m3",
                        role: "user",
                        content: "What were our AWS Europe costs in March, and is reverse charge listed properly?",
                        time: now.addingTimeInterval(-5600)
                    ),
                    ChatMessage(
                        id: "m4",
                        role: "assistant",
                        content: "According to AWS Europe SARL (March), total charges were **\u{20AC}184.20**: \u{20AC}142.80 for S3 Glacier Deep Archive in eu-central-1, \u{20AC}18.40 for Route 53, and \u{20AC}23.00 for CloudFront.\n\nThe reverse-charge notice is included and matches the Q1 2026 VAT Return draft.",
                        citations: [
                            Citation(kind: "document", id: "doc-aws-mar", title: "AWS Europe SARL (March)", page: 1),
                            Citation(kind: "document", id: "doc-elster", title: "Q1 2026 VAT Return", page: 1),
                        ],
                        time: now.addingTimeInterval(-5400)
                    ),
                ]
            ),
            ChatDetail(
                id: "c3",
                title: "2026 tax checklist",
                created: earlier,
                updated: earlier,
                messages: [
                    ChatMessage(
                        id: "m5",
                        role: "user",
                        content: "Which items are still open before sending the Q1 VAT bundle?",
                        time: earlier
                    ),
                    ChatMessage(
                        id: "m6",
                        role: "assistant",
                        content: "The Q1 2026 VAT Return shows a payable balance of **\u{20AC}612.40** before booking Sonnenberg Metalworks (#2026-418) with \u{20AC}226.72 deductible input VAT. After booking, the balance drops to **\u{20AC}385.68**.",
                        citations: [
                            Citation(kind: "document", id: "doc-elster", title: "Q1 2026 VAT Return", page: 1),
                            Citation(kind: "document", id: "doc-sonnenberg", title: "Sonnenberg Metalworks", page: 1),
                        ],
                        time: earlier
                    ),
                ]
            ),
        ]
    }

    public static func makeCanvasWidgets() -> [String: [CanvasWidget]] {
        [
            "c1": makeHeliosWidgets(),
            "c2": makeCloudWidgets(),
            "c3": makeTaxWidgets(),
        ]
    }

    private static func makeHeliosWidgets() -> [CanvasWidget] {
        [
            CanvasWidget(
                id: "w-helios-chart",
                type: "chart",
                title: "Helios-9 Torque Curve",
                content: .chart(
                    ComputedChart(
                        spec: ChartSpec(kind: "line", title: "Helios-9 Torque Curve", unit: "24 Nm \u{00B7} 6.5 bar"),
                        categories: ["Step 1", "Step 2", "Step 3", "Step 4", "Hold"],
                        series: [ChartSeries(name: "Torque (Nm)", values: [10, 16, 20, 24, 24])]
                    )
                )
            ),
            CanvasWidget(
                id: "w-calc-c1",
                type: "calculator",
                title: "Calculator",
                content: .calculator(
                    expression: "2450 * 1.19",
                    result: "2915.5",
                    history: [
                        CalcEntry(expression: "1193.28 * 1.19", result: "1420"),
                        CalcEntry(expression: "4 * 270", result: "1080"),
                    ]
                )
            ),
        ]
    }

    private static func makeCloudWidgets() -> [CanvasWidget] {
        [
            CanvasWidget(
                id: "w-cloud-chart",
                type: "chart",
                title: "Q1 Cloud Costs (\u{20AC})",
                content: .chart(
                    ComputedChart(
                        spec: ChartSpec(kind: "bar", title: "Q1 Cloud Costs (\u{20AC})", unit: "\u{20AC}518.40 total"),
                        categories: ["Jan", "Feb", "Mar"],
                        series: [ChartSeries(name: "AWS Europe", values: [162.4, 171.8, 184.2])]
                    )
                )
            ),
            CanvasWidget(
                id: "w-cloud-kp",
                type: "keypoints",
                title: "Q1 Cloud Summary",
                content: .keyPoints(
                    [
                        KeyPointItem(text: "Q1 total: \u{20AC}518.40", label: "Q1 total", value: "\u{20AC}518.40"),
                        KeyPointItem(text: "Primary share: S3 Glacier (77.5%)", label: "Primary share", value: "S3 Glacier (77.5%)"),
                        KeyPointItem(text: "March delta: +7.2% vs Feb", label: "March delta", value: "+7.2% vs Feb"),
                        KeyPointItem(text: "Tax status: Reverse charge verified", label: "Tax status", value: "Reverse charge verified"),
                    ],
                    caption: "eu-central-1"
                )
            ),
            CanvasWidget(
                id: "w-calc-c2",
                type: "calculator",
                title: "Calculator",
                content: .calculator(
                    expression: "162.40 + 171.80 + 184.20",
                    result: "518.4",
                    history: [CalcEntry(expression: "142.80 / 184.20 * 100", result: "77.5244")]
                )
            ),
        ]
    }

    private static func makeTaxWidgets() -> [CanvasWidget] {
        [
            CanvasWidget(
                id: "w-calc-c3",
                type: "calculator",
                title: "VAT Payable",
                content: .calculator(
                    expression: "612.40 - 226.72",
                    result: "385.68",
                    history: [CalcEntry(expression: "1180.00 - 567.60", result: "612.4")]
                )
            ),
        ]
    }

    public static func makeTodos() -> [TodoItem] {
        [
            TodoItem(
                id: "t1",
                title: "Approve Sonnenberg Metalworks invoice (\u{20AC}1,420.00)",
                dueBucket: "today",
                dueLabel: "Apr 14",
                listName: "Finance / Tax",
                subtasks: [
                    TodoSubtask(text: "Verify flange bracket quantity (4 units)", done: true),
                    TodoSubtask(text: "Release SEPA transfer before Friday 16:00", done: false),
                ]
            ).withSource(
                TodoSource(kind: "doc", ref: "doc-sonnenberg", label: "2026-04-sonnenberg-metalworks.pdf"),
                dueDate: "2026-04-14"
            ),
            TodoItem(
                id: "t2",
                title: "Torque-check Helios-9 flange bolts (24 Nm)",
                dueBucket: "today",
                dueLabel: "Today",
                listName: "Workshop",
                subtasks: [
                    TodoSubtask(text: "Inspect Viton O-ring groove clearance (0.12 mm)", done: true),
                    TodoSubtask(text: "Cross-pattern torque to 24 Nm", done: false),
                ]
            ).withSource(
                TodoSource(kind: "doc", ref: "doc-helios", label: "helios-9-manual.pdf"),
                dueDate: "2026-04-11"
            ),
            TodoItem(
                id: "t3",
                title: "Mark March AWS Europe receipt for Q1 tax",
                dueBucket: "week",
                dueLabel: "Apr 16",
                listName: "Cloud / AWS",
                subtasks: [
                    TodoSubtask(text: "Confirm reverse-charge VAT ID on page 1", done: false),
                ]
            ).withSource(
                TodoSource(kind: "doc", ref: "doc-aws-mar", label: "2026-03-aws-eu-central.pdf"),
                dueDate: "2026-04-16"
            ),
            TodoItem(
                id: "t4",
                title: "Review Q2 local server snapshot policy",
                dueBucket: "week",
                dueLabel: "Apr 21",
                listName: "Cloud / Ops"
            ).withSource(
                TodoSource(kind: "note", ref: "Server Migration Plan", label: "Server Migration Plan"),
                dueDate: "2026-04-21"
            ),
        ]
    }

    public static func makeDocuments() -> [TonaDocument] {
        [
            TonaDocument(
                id: "doc-sonnenberg",
                origName: "2026-04-sonnenberg-metalworks.pdf",
                title: "Sonnenberg Metalworks - Invoice #2026-418",
                folder: "Finance / Tax",
                docDate: "Apr 01, 2026",
                amount: "\u{20AC}1,420.00"
            ).withDetails(
                summary: "4x CNC-machined Al-6061 flange brackets plus M8 A4 stainless bolt kit. Net-14 payment terms due Apr 14, 2026.",
                pageCount: 2,
                lineItems: [
                    DocumentLineItem(lineNo: 1, service: "Flange bracket Al-6061 (4x)", amount: 1080.00, displayAmount: "\u{20AC}1,080.00"),
                    DocumentLineItem(lineNo: 2, service: "M8 A4 stainless bolt kit", amount: 113.28, displayAmount: "\u{20AC}113.28"),
                    DocumentLineItem(lineNo: 3, service: "VAT (19%)", amount: 226.72, displayAmount: "\u{20AC}226.72"),
                ]
            ),
            TonaDocument(
                id: "doc-helios",
                origName: "helios-9-manual.pdf",
                title: "Helios-9 Service Manual (Rev. 3.2)",
                folder: "Workshop",
                docDate: "Mar 18, 2026",
                amount: "12 pp"
            ).withDetails(
                summary: "Assembly and maintenance reference for Helios-9 pump units. Page 4 defines 24 Nm cross-pattern bolt torque and 0.12 mm Viton O-ring clearance.",
                pageCount: 12,
                lineItems: [
                    DocumentLineItem(lineNo: 1, service: "Flange bolt spec (M8 A4)", amount: 24, displayAmount: "24 Nm"),
                    DocumentLineItem(lineNo: 2, service: "Test pressure limit", amount: 6.5, displayAmount: "6.5 bar"),
                    DocumentLineItem(lineNo: 3, service: "Seal inspection interval", amount: 500, displayAmount: "500 h"),
                ]
            ),
            TonaDocument(
                id: "doc-aws-mar",
                origName: "2026-03-aws-eu-central.pdf",
                title: "AWS Europe SARL - March 2026",
                folder: "Cloud / AWS",
                docDate: "Apr 03, 2026",
                amount: "\u{20AC}184.20"
            ).withDetails(
                summary: "Monthly cloud infrastructure statement for eu-central-1 with reverse-charge VAT notice. Primary cost is S3 Glacier Deep Archive.",
                pageCount: 3,
                lineItems: [
                    DocumentLineItem(lineNo: 1, service: "S3 Glacier Deep Archive", amount: 142.80, displayAmount: "\u{20AC}142.80"),
                    DocumentLineItem(lineNo: 2, service: "CloudFront distribution", amount: 23.00, displayAmount: "\u{20AC}23.00"),
                    DocumentLineItem(lineNo: 3, service: "Route 53 hosted zones", amount: 18.40, displayAmount: "\u{20AC}18.40"),
                ]
            ),
            TonaDocument(
                id: "doc-elster",
                origName: "2026-q1-vat-return.pdf",
                title: "Q1 2026 VAT Return Draft",
                folder: "Finance / Tax",
                docDate: "Apr 06, 2026",
                amount: "\u{20AC}612.40"
            ).withDetails(
                summary: "Quarterly VAT draft covering Jan to Mar 2026. Includes reverse-charge cloud invoices; Sonnenberg invoice #2026-418 still pending.",
                pageCount: 2,
                lineItems: [
                    DocumentLineItem(lineNo: 1, service: "Output VAT (19%)", amount: 1180.00, displayAmount: "\u{20AC}1,180.00"),
                    DocumentLineItem(lineNo: 2, service: "Deductible input VAT", amount: -567.60, displayAmount: "-\u{20AC}567.60"),
                    DocumentLineItem(lineNo: 3, service: "Payable balance", amount: 612.40, displayAmount: "\u{20AC}612.40"),
                ]
            ),
        ]
    }

    public static func makeNotes() -> [(NotePage, [(NoteVersion, String)])] {
        let now = Date()
        let v1Time = now.addingTimeInterval(-9 * 86_400)
        let v2Time = now.addingTimeInterval(-4 * 86_400)

        let n1v1 = "# Helios-9 Maintenance\n\n- Initial inspection scheduled.\n- Ordered 4x Sonnenberg flange brackets."
        let n1v2 = "# Helios-9 Maintenance\n\n- Brackets arrived from Sonnenberg Metalworks.\n- Checked Viton O-ring groove clearance (0.12 mm)."
        let n1v3 = "# Helios-9 Maintenance\n\n- Brackets installed using cross-pattern sequence.\n- Spec from Helios-9 Manual (p. 4): 24 Nm on all M8 bolts.\n- Next seal inspection due at 500 operating hours."

        let n2v1 = "# Q1 2026 Tax Checklist\n\n- Export bank statements\n- Collect AWS Europe invoices"
        let n2v2 = "# Q1 2026 Tax Checklist\n\n- Export bank statements (done)\n- Collect AWS Europe invoices (done)\n- Verify reverse-charge entries"
        let n2v3 = "# Q1 2026 Tax Checklist\n\n- Export bank statements (done)\n- Collect AWS Europe invoices (done)\n- Add Sonnenberg Metalworks #2026-418 (\u{20AC}1,420.00)\n- Hand off Q1 bundle to advisor"

        let n3v1 = "# Local tona Server\n\n- Keep model weights on NVMe.\n- Expose over Tailscale HTTPS."
        let n3v2 = "# Local tona Server\n\n- Bonjour `_tona._tcp.local.` enabled on LAN.\n- Mobile pairing via short-lived QR token."
        let n3v3 = "# Local tona Server\n\n- Bonjour `_tona._tcp.local.` active at `192.168.1.50`.\n- Remote fallback at `tona.ts.net` (HTTPS).\n- Review Q2 snapshot retention policy on Apr 21."

        return [
            (
                NotePage(path: "Helios-9 Maintenance Log", name: "Helios-9 Maintenance Log", text: n1v3, rev: "3"),
                [
                    (NoteVersion(id: "v1", time: v1Time, size: Int64(n1v1.count), label: "v1 \u{00B7} Apr 02"), n1v1),
                    (NoteVersion(id: "v2", time: v2Time, size: Int64(n1v2.count), label: "v2 \u{00B7} Apr 07"), n1v2),
                    (NoteVersion(id: "v3", time: now, size: Int64(n1v3.count), label: "v3 \u{00B7} Today 09:12"), n1v3),
                ]
            ),
            (
                NotePage(path: "Tax 2026 Checklist", name: "Tax 2026 Checklist", text: n2v3, rev: "3"),
                [
                    (NoteVersion(id: "v1", time: v1Time, size: Int64(n2v1.count), label: "v1 \u{00B7} Mar 28"), n2v1),
                    (NoteVersion(id: "v2", time: v2Time, size: Int64(n2v2.count), label: "v2 \u{00B7} Apr 04"), n2v2),
                    (NoteVersion(id: "v3", time: now, size: Int64(n2v3.count), label: "v3 \u{00B7} Yesterday"), n2v3),
                ]
            ),
            (
                NotePage(path: "Server Migration Plan", name: "Server Migration Plan", text: n3v3, rev: "3"),
                [
                    (NoteVersion(id: "v1", time: v1Time, size: Int64(n3v1.count), label: "v1 \u{00B7} Mar 15"), n3v1),
                    (NoteVersion(id: "v2", time: v2Time, size: Int64(n3v2.count), label: "v2 \u{00B7} Apr 01"), n3v2),
                    (NoteVersion(id: "v3", time: now, size: Int64(n3v3.count), label: "v3 \u{00B7} Apr 04"), n3v3),
                ]
            ),
        ]
    }
}
