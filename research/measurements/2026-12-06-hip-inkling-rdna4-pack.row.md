date: 2026-12-06
question: Does loop-core-first VRAM expert placement for Inkling-2-Mini (#368, ik_llama.cpp #3077) speed up 8-12 GB HIP offload decode without regressing 16 GB resident speed?
setup: ab.py server 512:200, ctx 8192, RX 9060 XT (gfx1200), Inkling-2-Mini IQ3_S + DSpark Q8_0, TONA_DETERMINISTIC=1, A origin/main (uniform) vs B loop-core-first at TONA_VRAM_GB=8, 12, and 16 GB; GPU_MAX_HW_QUEUES=2 probe on Inkling and Coder
result: **8 GB offload**: decode 47.8 to 56.3 tok/s (**+17.75 %**), prefill 721.3 to 825.5 (**+14.45 %**); **12 GB offload**: decode 66.4 to 73.6 tok/s (**+10.74 %**, recovers 58 % of offload gap), prefill 923.3 to 1,020.6 (**+10.73 %**); **16 GB resident**: equal (78.9 vs 78.9 tok/s); 100 % bit-exact SHA (`e627ad9bd6a9191d` / `610a591f052811bd`); dropped neutral RDNA4 n=1 matvec (-0.08 %) and GPU_MAX_HW_QUEUES=2 (+0.12 % Inkling, -3.02 % Coder prefill); quiet check warning (1.3 GiB VRAM baseline)
file: 2026-12-06-hip-inkling-rdna4-pack.md
