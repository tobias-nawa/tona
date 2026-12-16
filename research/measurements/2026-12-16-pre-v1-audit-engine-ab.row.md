date: 2026-12-16
question: Do the pre-v1 audit engine fixes (#1289) change decode or prefill speed on the production model?
setup: RX 9060 XT 16 GB (`gfx1200`), Ryzen 9 9950X, 64 GB RAM; Coder IQ1_M with DFlash and MTP drafters, service defaults; `scripts/ab.py` main (`7c5f04ad`) against `f755d7a8`, workloads short, mid, set (6 rounds), short again with round warm-up (10 rounds), and an A/A of main (10 rounds)
result: no measured cost: decode@2000 +0.86% (equal), prefill@2000:write +0.02% (equal), prefill@30000 +0.24%, decode@30000 +1.65%, bench-set code decode +0.05%, text +0.44% (all inside the noise); prefill of the cold first request dips in arm B, and the A/A shows the same dip (-6.22%)
file: research/measurements/2026-12-16-pre-v1-audit-engine-ab.md
