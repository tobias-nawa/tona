date: 2026-12-23
question: Does the CUDA Inkling plan match the positions given after loading (idle and 8 GiB held), does the setup match the engine, and what do the ring parts by formula cost in context and prefill time (#1636, #1642)?
setup: RTX 5060 Ti 15.9 GiB on a rented machine, `9a18fa30` CUDA, Inkling 2 Mini IQ3_S int8 KV, pass 1,024, 4,130-token prompt, one start per cell, taken beside other load
result: idle with the drafter 138,625 of 139,851 planned (99.1%); 8 GiB held without the drafter, ring off 65,536 of 65,536 and 24.5 s for the prompt, ring on with 8 parts 63,436 of 65,536 (the graphs of the ring's nodes, 28 MiB, were not counted) and 5.1 s; setup 139,840 and 65,536 against the engine's 139,851 and 65,536; `cudaGraphExecUpdate` refuses every width pair, so graphs cannot be shared
file: research/measurements/2026-12-23-cuda-inkling-memory-plan.md
