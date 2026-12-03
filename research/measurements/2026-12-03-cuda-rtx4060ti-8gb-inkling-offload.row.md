date: 2026-12-03
question: How fast does Inkling-2-Mini IQ3_S run Plain vs `+ DSpark` on a real 8 GB RTX 4060 Ti (`sm_89`, i7-7700K / PCIe 3.0, CUDA 12.8) with zero-copy MoE host-RAM expert offload (`0fa05f8`, #363)?
setup: `tona-server --backend cuda --ctx 8192`, `TONA_DETERMINISTIC=1`, default VRAM reserve, `697:200` and `5179:200`, 3 rounds each (Plain vs `--dflash dspark-Inkling-2-Mini-Q8_0.gguf`); `quiet_check.py` `ok -> ok`
result: Both arms fit out-of-the-box with zero OOM and identical deterministic outputs (`Plain == DSpark`). **Plain** (`70/128` experts/layer in VRAM, `6.95 GB` VRAM, `4.32 GB` pinned RAM, `21.9 s` load): decode **8.83 / 8.93 tok/s**, prefill **39.3 / 50.0 tok/s**. **+ DSpark** (`61/128` experts/layer in VRAM, `6.95 GB` VRAM, `4.98 GB` pinned RAM, `14.3 s` load): decode **6.79 / 6.91 tok/s** (Plain is 1.30× faster on 8 GB PCIe 3.0), prefill **34.9 / 44.1 tok/s**
file: 2026-12-03-cuda-rtx4060ti-8gb-inkling-offload.md
