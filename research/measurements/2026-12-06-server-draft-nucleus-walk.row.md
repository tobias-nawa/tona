date: 2026-12-06
question: Do MTP unwatermarked mode-mass chain confidence and DFlash2 nucleus-sampled drafting speed up sampled decode?
setup: RX 9060 XT + Ryzen 9 9950X, Coder + MTP (T=1.0/0.7), Qwen4-35B + MTP (T=0.7), Coder + DFlash2 (T=1.0/0.7), Bolt 74B counter-check, 10 paired runs/prompt
result: Coder+MTP +5.63% (T=1.0) / +3.04% (T=0.7); Qwen4+MTP +2.16% (T=0.7); Coder+DFlash2 +5.10% (T=1.0) / +0.70% (T=0.7, prose +7.97%); Bolt 0% regression; 12/12 deterministic SHA match
file: 2026-12-06-server-draft-nucleus-walk.md
