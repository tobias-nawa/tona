// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

internal object DemoWorkspaceData {
    fun initialTodos(): List<TodoItem> = listOf(
        TodoItem(
            id = "t1",
            title = "Approve Sonnenberg Metalworks invoice (EUR 1,420.00)",
            done = false,
            bucket = "today",
            due = "Apr 14",
            listName = "Finance / Tax",
            sourceType = "doc",
            sourceId = "doc-sonnenberg",
            sourceLabel = "2026-04-sonnenberg-metalworks.pdf",
            steps = listOf(
                TodoStep("Verify flange bracket quantity (4 units)", done = true),
                TodoStep("Release SEPA transfer before Friday 16:00", done = false),
            ),
        ),
        TodoItem(
            id = "t2",
            title = "Torque-check Helios-9 flange bolts (24 Nm)",
            done = false,
            bucket = "today",
            due = "Today",
            listName = "Workshop",
            sourceType = "doc",
            sourceId = "doc-helios",
            sourceLabel = "Helios-9 Manual (p. 4)",
            steps = listOf(
                TodoStep("Inspect Viton O-ring seating", done = true),
                TodoStep("Log measurement in maintenance note", done = false),
            ),
        ),
        TodoItem(
            id = "t3",
            title = "Archive March AWS Europe invoice for Q1 tax",
            done = false,
            bucket = "today",
            due = "Apr 16",
            listName = "Cloud / AWS",
            sourceType = "doc",
            sourceId = "doc-aws-mar",
            sourceLabel = "2026-03-aws-eu-central.pdf",
            steps = listOf(TodoStep("Confirm VAT reverse-charge line item", done = false)),
        ),
        TodoItem(
            id = "t4",
            title = "Update Q2 backup retention policy in note",
            done = false,
            bucket = "upcoming",
            due = "Apr 21",
            listName = "Cloud / Ops",
            sourceType = "note",
            sourceId = "n3",
            sourceLabel = "Server Migration Plan",
        ),
        TodoItem(
            id = "t5",
            title = "Send Q1 receipts folder to tax advisor",
            done = true,
            bucket = "today",
            due = "Apr 10",
            listName = "Finance / Tax",
            sourceType = "note",
            sourceId = "n2",
            sourceLabel = "Tax 2026 Checklist",
        ),
    )

    fun initialDocuments(): List<DocumentItem> = listOf(
        DocumentItem(
            id = "doc-sonnenberg",
            title = "Sonnenberg Metalworks - Invoice #2026-418",
            filename = "2026-04-sonnenberg-metalworks.pdf",
            folder = "Finance / Tax",
            date = "Due Apr 14",
            amount = "EUR 1,420.00",
            pages = 2,
            summary = "Replacement anodized flange brackets (4x) and M8 stainless fasteners for the Helios-9 assembly. Payment term: 14 days net.",
            lineItems = listOf(
                DocumentLineItem("Flange bracket CNC Al-6061 (4x)", "EUR 1,080.00"),
                DocumentLineItem("M8 A4 stainless fastener kit", "EUR 113.28"),
                DocumentLineItem("VAT 19%", "EUR 226.72"),
            ),
        ),
        DocumentItem(
            id = "doc-helios",
            title = "Helios-9 Manual (Rev. 3.2)",
            filename = "helios-9-manual-rev32.pdf",
            folder = "Manuals / Workshop",
            date = "Mar 18",
            amount = "36 pp",
            pages = 36,
            summary = "Service and calibration manual for Helios-9 manifold units. Page 4 defines cross-pattern M8 bolt torque at 24 Nm and Viton seal clearance.",
            lineItems = listOf(
                DocumentLineItem("Section 2.1 - Flange torque spec", "24 Nm"),
                DocumentLineItem("Section 2.4 - Seal inspection interval", "500 h"),
                DocumentLineItem("Section 4.2 - Pressure test limit", "6.5 bar"),
            ),
        ),
        DocumentItem(
            id = "doc-aws-mar",
            title = "AWS Europe SARL - March Statement",
            filename = "2026-03-aws-eu-central.pdf",
            folder = "Cloud / AWS",
            date = "Apr 02",
            amount = "EUR 184.20",
            pages = 3,
            summary = "Monthly cloud infrastructure statement for eu-central-1 S3 archival buckets and Route 53 hosted zones. Reverse-charge VAT applies.",
            lineItems = listOf(
                DocumentLineItem("S3 Glacier Deep Archive (eu-central-1)", "EUR 142.80"),
                DocumentLineItem("Route 53 Hosted Zones & DNS", "EUR 18.40"),
                DocumentLineItem("CloudFront egress", "EUR 23.00"),
            ),
        ),
        DocumentItem(
            id = "doc-elster",
            title = "VAT Pre-Filing Q1 2026 Draft",
            filename = "2026-q1-vat-draft.pdf",
            folder = "Finance / Tax",
            date = "Apr 05",
            amount = "EUR 612.40",
            pages = 4,
            summary = "Quarterly VAT pre-filing summary reconciled against local invoice archive. Pending Sonnenberg Metalworks booking.",
            lineItems = listOf(
                DocumentLineItem("Output VAT (19%)", "EUR 1,180.00"),
                DocumentLineItem("Deductible input VAT", "-EUR 567.60"),
                DocumentLineItem("Payable balance", "EUR 612.40"),
            ),
        ),
    )

    fun initialNotes(): List<NoteItem> = listOf(
        NoteItem(
            id = "n1",
            path = "workshop/helios-9-maintenance",
            title = "Helios-9 Maintenance Log",
            updated = "Today 09:12",
            versions = listOf(
                NoteVersion(
                    id = "v1",
                    label = "v1 · Apr 02",
                    body = "# Helios-9 Maintenance\n\n- Initial inspection scheduled.\n- Ordered 4x Sonnenberg flange brackets.",
                ),
                NoteVersion(
                    id = "v2",
                    label = "v2 · Apr 07",
                    body = "# Helios-9 Maintenance\n\n- Brackets arrived from Sonnenberg Metalworks.\n- Checked Viton O-ring groove clearance (0.12 mm).",
                ),
                NoteVersion(
                    id = "v3",
                    label = "v3 · Today 09:12",
                    body = "# Helios-9 Maintenance\n\n- Brackets installed using cross-pattern sequence.\n- Spec from Helios-9 Manual (p. 4): 24 Nm on all M8 bolts.\n- Next seal inspection due at 500 operating hours.",
                ),
            ),
        ),
        NoteItem(
            id = "n2",
            path = "finance/tax-2026-checklist",
            title = "Tax 2026 Checklist",
            updated = "Yesterday",
            versions = listOf(
                NoteVersion(
                    id = "v1",
                    label = "v1 · Mar 28",
                    body = "# Q1 2026 Tax Checklist\n\n- Export bank statements\n- Collect AWS Europe invoices",
                ),
                NoteVersion(
                    id = "v2",
                    label = "v2 · Apr 04",
                    body = "# Q1 2026 Tax Checklist\n\n- Export bank statements (done)\n- Collect AWS Europe invoices (done)\n- Verify reverse-charge entries",
                ),
                NoteVersion(
                    id = "v3",
                    label = "v3 · Yesterday",
                    body = "# Q1 2026 Tax Checklist\n\n- Export bank statements (done)\n- Collect AWS Europe invoices (done)\n- Add Sonnenberg Metalworks #2026-418 (EUR 1,420.00)\n- Hand off Q1 bundle to advisor",
                ),
            ),
        ),
        NoteItem(
            id = "n3",
            path = "ops/server-migration-plan",
            title = "Server Migration Plan",
            updated = "Apr 04",
            versions = listOf(
                NoteVersion(
                    id = "v1",
                    label = "v1 · Mar 15",
                    body = "# Local tona Server\n\n- Keep model weights on NVMe.\n- Expose over Tailscale HTTPS.",
                ),
                NoteVersion(
                    id = "v2",
                    label = "v2 · Apr 01",
                    body = "# Local tona Server\n\n- mDNS `_tona._tcp.local.` enabled on LAN.\n- Mobile pairing via short-lived QR token.",
                ),
                NoteVersion(
                    id = "v3",
                    label = "v3 · Apr 04",
                    body = "# Local tona Server\n\n- mDNS `_tona._tcp.local.` active at `192.168.1.50`.\n- Remote fallback at `tona.ts.net` (HTTPS).\n- Review Q2 snapshot retention policy on Apr 21.",
                ),
            ),
        ),
    )
}
