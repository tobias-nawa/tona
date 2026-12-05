date: 2026-12-05
question: Kolibri-1.1-IQ2_XS Metal bring-up (`IQ1_M`) and kernel optimization (radix top-k, TG-cached indexer, FA2 sliding prefill, MMA sparse attention, split-K decode, vectorized norm/router) on Apple M1 Max
setup: Apple M1 Max 24-core / 32 GiB (`metal-apple-m1-max`), `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf`, 3 rounds `tona-bench` at `p=512` (`--ctx 4096`) and `p=4096` (`--ctx 8192`) + `TONA_DETERMINISTIC=1 tona-check` + `test_kolibri1_metal`
result: `tona-check` 17/17 top-1 (`step 0 rel 6.89e-05`), `kolibri1_metal` 0 width bit-diffs & byte-equal cuts; decode 16.78 -> **32.44 tok/s** (+93.3%) @ 512p and 6.06 -> **31.50 tok/s** (+419.8%, 5.20x) @ 4096p; 4K prefill 135.83 -> **261.37 tok/s** (+92.4%)
file: 2026-12-05-metal-kolibri1-iq2xs-m1max.md
