date: 2026-12-23
question: Does the second request of an agent with the same 8.4K-token system part reuse it from the SSD when no whole copy fits in RAM (#1644)?
setup: RX 9060 XT (`gfx1200`), Inkling 2 Mini IQ3_S int4 KV, context 12,288; request 1 and 2 on one server with the free RAM forced, then a cold start with an empty cache; one SSD run (`proofa.CJjopv`), two RAM-reuse runs, three cold runs; head `c5da67ed` as stated, not in the logs
result: server prompt time of request 2 with 8,413 of 8,424 tokens reused 0.3 s (from the SSD: 95 ms RAM plus 105 ms SSD for the copy) against 4.1 to 4.2 s cold; client first-token times were not kept; no spread (one SSD run)
file: research/measurements/2026-12-23-hip-agent-system-part.md
