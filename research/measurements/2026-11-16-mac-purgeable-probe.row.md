date: 2026-11-16
question: Mac (M1 Max, #108): do volatile (purgeable) Metal buffers go before other programs' memory is compressed?
setup: `tools/metal_purge_probe.mm`, 256 volatile blocks of 32 MB (half in a residency set) next to `tools/mem_balloon.py` 6 and 10 GB at 1 GB/s, one run
result: 10 GB balloon: **1.5 GB purged within 1 s, 0.00 GB compressed**, pressure normal; residency set does not protect (purge order = order of the volatile marks); state change 0.3 us, residency commit 1.0 us; 211 blocks kept intact, 45 empty and zero
file: research/measurements/2026-11-16-mac-purgeable-probe.md
