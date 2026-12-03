date: 2026-11-02
question: Does the pass deadline survive an eviction while no block waits, when the time the queues were evicted is credited from the KFD counter `evicted_ms` (#85)?
setup: server MTP ctx 140000; `IE_PIN_OVERFLOW=cap` under page-cache pressure, 40 requests (20 pressured) on main and on the credit build; diag build with a simulated freeze (budget 300 ms, freeze 650 ms, 5 starts per arm); ab.py `short,mid` and R4 against main 98dc089
result: Natural abort not reproducible: 0 of 40 requests on both builds. Simulated freeze: with credit 0 of 5 aborts (pass 691 ms), real counter (credit refused) 5 of 5 aborts at 665 ms. Decode +0.9 % (2K) and +0.7 % (30K), prefill -0.15 % and +0.03 %; SHAs equal
file: research/measurements/2026-11-02-evict-deadline.md
