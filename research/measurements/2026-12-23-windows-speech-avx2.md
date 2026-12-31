# Windows: the speech models on the AVX2 path (#1638)

## Plan

- **Question**: The speech kernels guarded their AVX2 code with `__FMA__` or only `__AVX2__`, which the MSVC option
  `/arch:AVX2` never defines, so Windows ran the speech models on the plain scalar path. Does the shared ISA header
  (`cpu/x86_isa.h`) plus `/arch:AVX2` make transcription faster, with the same text?
- **Expectation**: clearly faster (the matrix products dominate), identical text.
- **Workload**: `parakeet-ultra` (Q8_0) through `tona-server` on the CPU, one WAV of 5.5 s of speech, 3 runs before and
  3 after; wall time of the request.
- **Active tooling**: MSVC build, `/arch:AVX2` on the three translation units that hold the kernels.

## Results

| Build | Run 1 | Run 2 | Run 3 | Text |
|---|---|---|---|---|
| Before (scalar) | 5.48 s | 5.45 s | 5.47 s | reference |
| After (AVX2) | 2.61 s | 2.69 s | 2.64 s | same as before |

The request takes 2.1 times less time (5.47 s median to 2.64 s median); the spread inside each arm is under 2%. Linux and
macOS object code of the four changed files is identical, so only Windows changes.

### Test conditions

- Windows virtual machine with 6 cores, MSVC build of the engine; one job at a time on the machine.
- Quiet check: `tools/hw_report.py` and `tools/quiet_check.py` are Linux tools and were not run.
- Measured by the Windows worker of the maintainers; the commit is the one that adds `cpu/x86_isa.h`.
