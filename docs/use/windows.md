# Building on Windows

The core engine (`tona-server.exe`, `tona-check.exe`, `tona-bench.exe`, CPU reference), updater (`tona_update`), guided setup (`tona setup`), and control centre (`tona.exe`) build natively on Windows 11 with MSVC and pass their unit tests (CI job `engine-windows` in `.github/workflows/tests.yml`). No GPU backend exists on Windows yet; see [cuda.md](../backends/cuda.md) and [blueprint.md](../backends/blueprint.md) to start one.

## Build from source

Requirements (native Windows, no WSL):

- Windows 10/11 x64 with Visual Studio 2022 Build Tools (`Desktop development with C++`, MSVC 19.44+)
- CMake 3.28+, Ninja, Git, Python 3.11+
- OpenSSL 3.x development files (headers and MSVC import libraries; pass `-DOPENSSL_ROOT_DIR=...` if CMake does not find them, and put its `bin` folder on `PATH` for tests)
- For the CUDA backend: NVIDIA CUDA Toolkit 13.0 or newer (`nvcc`; Visual Studio 2026 (MSVC 19.5x) needs 13.2 or newer, Visual Studio 2019 to 2022 works with 13.0; the CI job uses the pinned redistributable archives of 13.2.2) and a current display driver; the backend itself builds with MSVC as the nvcc host compiler

Open an **x64 Native Tools Command Prompt** (or run `vcvars64.bat`) and build the engine and `tona.exe`:

```bat
cmake -S engine -B work\build\engine -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL
cmake --build work\build\engine
ctest --test-dir work\build\engine -L unit --output-on-failure
```

Build and test the standalone installer project:

```bat
cmake -S installer -B work\build\installer -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build work\build\installer
ctest --test-dir work\build\installer --output-on-failure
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

## CUDA backend

```bat
cmake -S engine -B work\build\cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL ^
    -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS="89;120"
cmake --build work\build\cuda
```

The CI job `engine-windows-cuda` does this on `windows-latest` without a GPU (compile and link of `tona_backend_cuda`,
`tona-server`, `tona-check`, `tona-bolt-bench` and the device tests for sm_89 and sm_120; `ctest -L unit` runs the host planning
tests). Whether the backend runs on a Windows GPU is a separate check on a machine with one (WDDM and TDR below).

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
| Install root and config | `~/.local/share/tona`, `~/.config/tona` | `%LOCALAPPDATA%\tona` |
| Updater `current` link (`update/fsutil_win32.cpp`) | symlink | unprivileged NTFS directory junction (`IO_REPARSE_TAG_MOUNT_POINT`) |
| Control centre and process launch (`tona.exe`) | POSIX termios, `fork`/`exec` | Win32 console VT mode, `CreateProcess` (`client/term.cpp`, `client/agent_launch.cpp`, `update/proc_win32.cpp`) |
| Installer hardware probe (`installer/core/hw_win32.cpp`) | `/proc`, `/sys`, `kfd` | CPUID, `GlobalMemoryStatusEx`, registry, `nvidia-smi` |
| Hardware and quiet probes | `/proc`, `/sys`, `kfd` | `tools/hw_win32.py` (`winreg`, `GlobalMemoryStatusEx`, `GetSystemTimes`, `nvidia-smi`) |
| Background runs (20+ min) | `nohup`, `systemd-run --user` | PowerShell `Start-Process` redirecting output into `work\` |
