date: 2026-11-14
question: Does the Linux load log (`ab.py --load-log on`, e76184f) change decode, and are its columns sane on the reference PC (#108)?
setup: `scripts/ab.py` A/A of `engine`, workload set, 4 rounds fixed, first run after a reboot
result: A/A **decode** code +0.14 % [-0.32, +0.60], text -0.15 % (within +-1 %); absolute **decode** code **91.5 tok/s** (above the expected 87.0 to 90.0, cause unchecked), text 65.7; "GPU ours" always 0 (ROCm compute is not in DRM fdinfo), so `auto` stays macOS only
file: research/measurements/2026-11-14-pc-load-log-aa.md
