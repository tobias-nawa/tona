date: 2026-10-31
question: Barrier aborts in the megakernel (#75): where do they come from, and does shifting the wait limits by the time a wave did not run remove them?
setup: server, MTP, 2 x 64K system prompts, short questions alternating (restore from RAM), `evicted_ms` of the KFD process sampled every 10 ms; bench-set 3 balanced rounds against main; 1,000-request soak
result: KFD evictions of all queues (0.05 to 1.35 s, 3.9 % of the wall time in r4) stop the whole grid; stall time equals eviction time in every window. Before: 1 abort in 750 requests; after: 0 in 1,000 (stalls up to 889 ms survived), simulated 1.1 s eviction: abort without, none with. bit-exact, golden identical; decode (bench-set, 3 rounds alternating against main f72c8de, first pair warm-up) code 88.9 vs 88.3 (-0.7 %), text 64.8 vs 64.0 tok/s (-1.2 %); decode at 30K / 130K 75.6 / 64.6 vs 75.5 / 64.4 tok/s; accepted for the stability fix
file: 2026-10-31-barrier-aborts
