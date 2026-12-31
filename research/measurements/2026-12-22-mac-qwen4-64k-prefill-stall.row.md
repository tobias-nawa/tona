date: 2026-12-22
question: Mac (M1 Max 32 GB): why does macOS cancel a Qwen4 64K prefill, and do command-buffer cuts with a retry by chunk end it?
setup: Apple M1 Max, 32 GiB, macOS 27; Qwen4-35B-A3B Q4_K_M, prefill chunk 2048, TONA_METAL_CB_LOG; tona-bench -p 65536 and the server with a 68,301-token prompt, attend_t against attend_g interleaved; test switch TONA_METAL_TEST_CANCEL on the mini Coder; diagnostic runs without quiet check, expert seconds per chunk as the control value
result: cancels came from every kind of prefill buffer near 0.5 to 1.3 s; with the cuts and the retry no buffer was cancelled in two full 64K prefills (longest buffer 105 to 276 ms in the server); attend_g first token 203.5 and 244.1 s against 327.5 and 343.2 s with attend_t; injected cancels give the same answer, 6 in a row fall back to the request retry, 12 give an HTTP 500 that names the buffer
file: research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md
