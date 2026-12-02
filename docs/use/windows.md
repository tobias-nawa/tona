# Building on Windows

The core engine (`tona-server.exe`, `tona-check.exe`, `tona-bench.exe`, CPU reference), updater (`tona_update`), guided setup (`tona setup`), and control centre (`tona.exe`) build natively on Windows 11 with MSVC and pass their unit tests (CI job `engine-windows` in `.github/workflows/tests.yml`). No GPU backend exists on Windows yet; see [cuda.md](../backends/cuda.md) and [blueprint.md](../backends/blueprint.md) to start one.

## Build from source

Requirements (native Windows, no WSL):

- Visual Studio Build Tools 2022 or newer (MSVC 19.44+, workload `Desktop development with C++`) on Windows 10/11 x64
- CMake 3.28+, Ninja, Git, Python 3.11+
- OpenSSL 3.x development files (headers and MSVC import libraries), for example from vcpkg; put its `bin` folder on `PATH` for tests
- For the CUDA backend: NVIDIA CUDA Toolkit (`nvcc`) and a current display driver; the toolkit must match the Visual Studio version, see [CUDA and Visual Studio](#cuda-and-visual-studio)

OpenSSL from source (vcpkg):

```bat
git clone https://github.com/microsoft/vcpkg work\vcpkg
work\vcpkg\bootstrap-vcpkg.bat
work\vcpkg\vcpkg install openssl:x64-windows
```

Add `-DOPENSSL_ROOT_DIR=%CD%\work\vcpkg\installed\x64-windows` to the first `cmake` command below, and `work\vcpkg\installed\x64-windows\bin` to `PATH`.

Open an **x64 Native Tools Command Prompt** (or run `vcvars64.bat`) and build the engine and `tona.exe`. Under PowerShell `vcvars64.bat` prints `'vswhere.exe' is not recognized`; this is harmless. Configure takes about 30 s, the build about 10 min (580 targets, fast desktop).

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

Pre-commit gates without ROCm (`scripts/setup.sh` is Linux-only). The Go gates run `scripts/go.sh` through the `bash.exe` of Git for Windows:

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

The CI job `engine-windows-cuda` does this on `windows-latest` (CUDA 13.5.0) without a GPU (compile and link of `tona_backend_cuda`,
`tona-server`, `tona-check`, `tona-bolt-bench` and the device tests for sm_89 and sm_120; `ctest -L unit` runs the host planning
tests). Whether the backend runs on a Windows GPU is a separate check on a machine with one (WDDM and TDR below).

### CUDA and Visual Studio

nvcc uses MSVC as host compiler and accepts only the MSVC versions its `crt/host_config.h` lists. Combinations (CI job
`engine-windows-cuda`, built without a GPU for sm_89 and sm_120):

| Visual Studio | MSVC | CUDA Toolkit | State |
|---|---|---|---|
| 2026 (18.x) | 14.5x (`_MSC_VER` 195x) | 13.5.0 | full build in CI (the job's pin) |
| 2026 (18.x) | 14.52 | 13.4.3 | compiles a kernel in CI; the full backend was not built with it |
| 2026 (18.x) | 14.52 | 13.2 and 13.3 | `cudafe++` dies with an access violation (0xC0000005) on the compiler test; do not use |
| 2022 (17.x) | 14.44 | 13.2.2 | full build in CI once (`windows-2022` image) |
| 2019 to 2022 | 14.2x to 14.4x | 13.0 | accepted by `host_config.h`; not built here |

Sources: the crash with 13.2 and Visual Studio 2026 is also reported on the NVIDIA forum
([thread](https://forums.developer.nvidia.com/t/nvcc-fails-with-cudafe-died-with-status-0xc0000005-access-violation-on-windows/370421));
the [installation guide of the 13.4 developer preview](https://docs.nvidia.com/cuda/developer-preview/13.4/cuda-installation-guide-microsoft-windows/index.html)
lists MSVC 195x and Visual Studio 2026 as supported hosts. One forum report says 13.4.1 refuses a Build Tools 2026 install
("Host compiler targets unsupported OS", [thread](https://forums.developer.nvidia.com/t/cuda-13-4-1-nvcc-13-4-59-rejects-complete-visual-studio-build-tools-2026-with-host-compiler-targets-unsupported-os/383253)); 13.4.3 and 13.5.0 did not show it on the CI image.

## GPU safety (TDR)

**Windows terminates any GPU task that holds a display adapter for more than 2 seconds (TDR), and bug-checks after five resets in a minute** ([cuda.md](../backends/cuda.md#watchdog-and-timeouts)). Keep kernels short, use CUDA graphs, or pause voluntarily well below 2 s when the display runs on the same card.

## WSL2

WSL2 runs through the Windows WDDM driver (`/dev/dxg`) and Hyper-V memory/I/O virtualization. TDR still applies, and RAM/disk numbers differ from native Linux. Treat WSL2 as a separate target, not a stand-in for native Linux or native Windows measurements.

## What differs from Linux

| Part | Linux (reference) | Windows (MSVC) |
|---|---|---|
| Compiler flags | `-march=${TONA_MARCH} -Wall -Wextra -Werror` | `/W4 /utf-8 /EHsc /bigobj /Zc:preprocessor` |
| Row reads (`DirectRows`, PLE table) | io_uring, `engine/base/io/uring.cpp` | `ReadFile` with `OVERLAPPED` and `FILE_FLAG_NO_BUFFERING`, `engine/base/io/uring_win32.cpp` |
| Model mapping (`engine/gguf/gguf.cpp`) | `mmap` | `CreateFileMappingA` and `MapViewOfFile` |
| CPU experts | AVX-512 (`engine/cpu/experts/experts.cpp`) | not built; `engine/cpu/experts/experts_unsupported.cpp` throws |
| RAM accounting (`engine/core/memory/budget.h`) | `/proc`, cgroups | `GlobalMemoryStatusEx` and `GetProcessMemoryInfo` (`engine/base/mem_win32.h`) |
| Page prefetch (`engine/models/qwen4exp/ple_prefetch.h`) | `madvise` | `PrefetchVirtualMemory` |
| Install root and config | `~/.local/share/tona`, `~/.config/tona` | `%LOCALAPPDATA%\tona` |
| Updater `current` link (`engine/update/fsutil_win32.cpp`) | symlink | unprivileged NTFS directory junction (`IO_REPARSE_TAG_MOUNT_POINT`) |
| Control centre and process launch (`tona.exe`) | POSIX termios, `fork`/`exec` | Win32 console VT mode, `CreateProcess` (`engine/client/views/term.cpp`, `engine/client/agents/agent_launch.cpp`, `engine/update/proc_win32.cpp`) |
| Installer hardware probe (`installer/core/hw_win32.cpp`) | `/proc`, `/sys`, `kfd` | CPUID, `GlobalMemoryStatusEx`, registry, `nvidia-smi` |
| Hardware and quiet probes | `/proc`, `/sys`, `kfd` | `tools/hw_win32.py` (`winreg`, `GlobalMemoryStatusEx`, `GetSystemTimes`, `nvidia-smi`) |
| Background runs (20+ min) | `nohup`, `systemd-run --user` | PowerShell `Start-Process` redirecting output into `work\` |
