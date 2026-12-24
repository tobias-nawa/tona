date: 2026-12-23
question: Mac (M1 Max 32 GB): does Inkling 2 Mini with the packed 4-bit KV cache (K4V4) write the reference bytes on Metal, keep its quality, and decode as fast as int8?
setup: Apple M1 Max, 32 GiB, macOS 27; Inkling 2 Mini IQ3_S without a drafter; test_ink_kv_row against the golden rows; deterministic tona-check widths and prefill cuts; tona-width-nll 4,096 tokens on code and prose, int4 against int8; server 4K and 16K prompts, 3 alternating pairs, 128 tokens; quiet check warning (load 7.8 to 9.1)
result: written bytes equal kRowK8V8 and kRowK4V4; 0 of 85 and 0 of 161 rows not bit-identical; quality code -0.0013 [-0.0072, +0.0044], prose -0.0050 [-0.0100, -0.0002] nats; decode 4K +0.8%, 16K -1.4% (22.2 against 21.9 tok/s), prefill 0.0% and -0.3%; nothing above 16K measured with int4, and no drafter in these runs
file: research/measurements/2026-12-23-mac-inkling-kv-int4.md
