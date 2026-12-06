date: 2026-12-05
question: Does a 100%-active BQ=16 BK=16 H=4 (14.5 KB TG) kernel plus 4-lane parallel fast::exp2 softmax speed up Metal prefill attention?
setup: Apple M1 Max 32 GiB, Ministral 3 14B Q4_K_M (p=4096/8192), Ornith 1.5 Q4_K_M (p=4096), Inkling 2 Mini IQ3_S (p=2048), 3 interleaved rounds
result: Ministral 3 prefill 126.89->142.05 tok/s (+11.95% at p=4096) and 108.73->132.83 tok/s (+22.16% at p=8192); Ornith 1.5 p=4096 491.81->519.66 tok/s (+5.66%); Inkling 2 Mini -0.01%
file: 2026-12-05-metal-attend-prefill-fa2.md
