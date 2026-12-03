date: 2026-11-17
question: Does the CPU expert path gain from more OpenMP threads on the Ryzen 9 9950X (all launchers set 6 for the 9600X) (#164)?
setup: `scripts/ab.py` same build (main 5afe069), A `OMP_NUM_THREADS=6` against B 16, workloads short, mid, set, 2 rounds alternating, early stopping, `--load-log on`; second run A 16 against B 12, 4 rounds (first rounds disturbed by other CPU load)
result: **decode** 16 against 6: code 76.7 -> 78.0 tok/s (**+1.78 % [+1.16, +2.40]**), write 126.4 -> 131.7 (**+4.25 % [+2.77, +5.73]**), after 30K 70.0 -> 70.9 (**+1.27 %**), bench-set code 94.8 -> 97.0 (**+2.38 %**), text 68.6 -> 69.5 (**+1.31 %**); **prefill** 2K and 30K equal (-0.08 to +0.00 %); tokens identical; 12 against 16 equal within noise (undisturbed rounds within +-0.5 %)
file: research/measurements/2026-11-17-omp-threads.md
