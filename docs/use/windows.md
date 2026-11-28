# Building on Windows

The core engine (`tona-server.exe`, `tona-check.exe`, `tona-bench.exe`, CPU reference, and measurement tools) builds natively on Windows 11 with MSVC and passes its unit tests. No GPU backend exists on Windows yet; see [cuda.md](../backends/cuda.md) and [blueprint.md](../backends/blueprint.md) to start one. The client, updater, and guided setup (`tona.exe`) are tracked in issue #8.

## Build from source

Requirements (native Windows, no WSL):

- Windows 10/11 x64 with Visual Studio 2022 Build Tools (`Desktop development with C++`, MSVC 19.44+)
- CMake 3.28+, Ninja, Git, Python 3.11+
- For a CUDA backend: NVIDIA CUDA Toolkit (`nvcc`) and current display driver

Open a **x64 Native Tools Command Prompt** (or run `vcvars64.bat`) and build:

```bat
cmake -S engine -B work\build\engine -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL
cmake --build work\build\engine
ctest --test-dir work\build\engine -L unit --output-on-failure
```

Test conditions and quiet check:

```bat
python tools\hw_report.py
python tools\quiet_check.py
```

Pre-commit gates without ROCm (`scripts/setup.sh` is Linux-only):

```bat
python -m venv work\venv-tools
work\venv-tools\Scripts\pip install -r tools\gates\requirements.txt
work\venv-tools\Scripts\pre-commit install
work\venv-tools\Scripts\pre-commit run --all-files
```

## GPU safety (TDR)

**Windows terminates any GPU task that holds a display adapter for more than 2 seconds (TDR), and bug-checks after five resets in a minute** ([cuda.md](../backends/cuda.md#watchdog-and-timeouts)). Keep kernels short, use CUDA graphs, or pause voluntarily well below 2 s when the display runs on the same card.

## WSL2

WSL2 runs through the Windows WDDM driver (`/dev/dxg`) and Hyper-V memory/I/O virtualization. TDR still applies, and RAM/disk numbers differ from native Linux. Treat WSL2 as a separate target, not a stand-in for native Linux or native Windows measurements.

## What differs from Linux

| Part | Linux (reference) | Windows (MSVC) |
|---|---|---|
| Compiler flags | `-march=${TONA_MARCH} -Wall -Wextra -Werror` | `/W4 /utf-8 /EHsc /bigobj /Zc:preprocessor` |
| Row reads (`DirectRows`, PLE table) | io_uring, `io/uring.cpp` | `ReadFile` with `OVERLAPPED` and `FILE_FLAG_NO_BUFFERING`, `io/uring_win32.cpp` |
| Model mapping (`model/gguf.cpp`) | `mmap` | `CreateFileMappingA` and `MapViewOfFile` |
| CPU experts | AVX-512 (`cpu/experts.cpp`) | not built; `cpu/experts_unsupported.cpp` throws |
| RAM accounting (`backend/budget.h`) | `/proc`, cgroups | `GlobalMemoryStatusEx` and `GetProcessMemoryInfo` (`backend/mem_win32.h`) |
| Page prefetch (`backend/ple_prefetch.h`) | `madvise` | `PrefetchVirtualMemory` |
| Hardware and quiet probes | `/proc`, `/sys`, `kfd` | `tools/hw_win32.py` (`winreg`, `GlobalMemoryStatusEx`, `GetSystemTimes`, `nvidia-smi`) |
| Background runs (20+ min) | `nohup`, `systemd-run --user` | PowerShell `Start-Process` redirecting output into `work\` |
