# Windows

Tona runs natively on Windows 11 x64 with an NVIDIA RTX 30, 40, or 50 series GPU or an AMD Radeon RDNA3 (`RX 7700/7800 XT`, `Radeon PRO W7700/V710`) or RDNA4 (`RX 9060/9070`, `Radeon AI PRO R9700`) GPU, with no Git, Visual Studio, CUDA Toolkit, or AMD ROCm SDK required.

## Install

Requires a current NVIDIA display driver or AMD Radeon Windows display driver (which includes `amdhip64_7.dll` in `System32`; no separate ROCm SDK installation is required).

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

To pass options to the setup (such as `--yes`, [installer.md](installer.md)), use the script block form. A version goes in `TONA_VERSION`:

```powershell
$env:TONA_VERSION = 'v1.0.0'   # optional; the default is the latest release
& ([scriptblock]::Create((irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1))) --yes
```

If the setup ends with an error, the one-line form stops with `tona: setup exited with code N` (the codes are in the [exit codes](installer.md#exit-codes) of the setup). Saved as a file (`.\install.ps1 --yes`), the script returns that code as its own exit code.

Or download `windows-x86_64-tona.exe` directly from [GitHub Releases](https://github.com/tobias-nawa/tona/releases/latest) without a script and run it.

`tona.exe` is the installer and the program in one (`tona setup`; [installer.md](installer.md)). Official Windows
releases are Authenticode-signed via Microsoft Azure Artifact Signing ([CODE_SIGNING_POLICY.md](../../CODE_SIGNING_POLICY.md))
and can also be verified by hand with Tona's minisign signature and GitHub build attestation
([release.md](../maintain/release.md#check-a-release-by-hand-users), [update.md](update.md#checking-a-release-by-hand)). What it does:

1. Detects the GPU (`nvidia-smi` for NVIDIA, DXGI for AMD), recommends models, shows the plan, and asks.
2. Fetches the signed release, checks the minisign signature of `manifest.json` and the SHA-256 of every file, installs
   `tona.exe`, `tona-server.exe` and `tona-app.exe` into `%LOCALAPPDATA%\tona\versions\<version>\bin` and activates the new version.
   Nothing is installed as administrator.
3. Downloads and verifies the models, writes the settings and the API key.
4. With "At login": registers `tona start` in the `Run` key of your user and starts the server in the background now
   (`tona start` otherwise).
5. Installs a per-user `tona` Start Menu shortcut (`%APPDATA%\Microsoft\Windows\Start Menu\Programs\tona.lnk`) and icon (`%LOCALAPPDATA%\tona\tona.ico`), both removed by `tona uninstall`.

Then `tona app`, `tona status`, `tona start`, `tona stop`, `tona update`, `tona uninstall` ([commands below](#install-and-run-user-path)).
Open a new terminal afterward: `tona` is then on your `PATH`.

## Build from source

The core engine (`tona-server.exe`, `tona-check.exe`, `tona-bench.exe`, CPU reference), updater, guided setup, and control center (`tona.exe`) build natively with MSVC and pass their unit tests (CI jobs `engine-windows` and `engine-windows-cuda` in `.github/workflows/tests.yml`).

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

## Setup from a checkout

`tona setup` in a checkout checks for `cl` (MSVC, from an x64 Native Tools prompt), `python` (or `py`), `cmake`, `ninja`, `git`, `just` and the `bash.exe` of Git for Windows. It needs no `g++`, `jq` or `curl`. The setup steps are shell and run through that `bash.exe`; without Git for Windows the step fails with the download link. `just build` configures the engine with CUDA on (as CI) and needs `cl` in the environment; `just start` and `just stop` run `tona-server` as a background process. `tona doctor` checks the ROCm toolchain only on the HIP backend.

## CUDA backend

```bat
cmake -S engine -B work\build\cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL ^
    -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS="89;120"
cmake --build work\build\cuda
```

The CI job `engine-windows-cuda` does this on `windows-latest` (CUDA 13.5.0) without a GPU (compile and link of `tona_backend_cuda`,
`tona-server`, `tona-check`, `tona-bench` and the device tests for sm_89 and sm_120; `ctest -L unit` runs the host planning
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

WSL2 runs through the Windows WDDM driver (`/dev/dxg`) and Hyper-V memory/I/O virtualization. TDR still applies, and RAM/disk numbers differ from native Linux. Treat WSL2 as a separate target, not a stand-in for native Linux or native Windows measurements. For experimental WSL2 setup instructions, see [wsl.md](wsl.md).

## What differs from Linux

| Part | Linux | Windows (MSVC) |
|---|---|---|
| Compiler flags | `-march=${TONA_MARCH} -Wall -Wextra -Werror` | `/W4 /utf-8 /EHsc /bigobj /Zc:preprocessor` |
| Row reads (`DirectRows`, PLE table) | io_uring, `engine/base/io/uring.cpp` | `ReadFile` with `OVERLAPPED` and `FILE_FLAG_NO_BUFFERING`, `engine/base/io/uring_win32.cpp` |
| Model mapping (`engine/gguf/gguf.cpp`) | `mmap` | `CreateFileMappingA` and `MapViewOfFile` |
| CPU experts and document GEMM | AVX-512 + AVX2 runtime dispatch (`engine/cpu/experts/experts.cpp`, `experts_avx2.cpp`, `engine/cpu/ops/gemm_dot_avx512.cpp`) | the same dispatch (`engine/cpu/x86_features.h` reads CPUID and XCR0, since MSVC has no `__builtin_cpu_supports`); AVX2 + FMA + BMI2 + F16C elsewhere |
| RAM accounting (`engine/core/memory/budget.h`) | `/proc`, cgroups | `GlobalMemoryStatusEx` and `GetProcessMemoryInfo` (`engine/base/mem_win32.h`) |
| Page prefetch (`engine/models/qwen4exp/ple_prefetch.h`) | `madvise` | `PrefetchVirtualMemory` |
| Install root and config | `~/.local/share/tona`, `~/.config/tona` | `%LOCALAPPDATA%\tona` |
| Updater `current` link (`engine/update/fsutil_win32.cpp`) | symlink | unprivileged NTFS directory junction (`IO_REPARSE_TAG_MOUNT_POINT`) |
| Control center and process launch (`tona.exe`) | POSIX termios, `fork`/`exec` | Win32 console VT mode, `CreateProcess` (`engine/client/views/term.cpp`, `engine/client/agents/agent_launch.cpp`, `engine/update/proc_win32.cpp`) |
| Installer hardware probe (`installer/core/hw/hw_win32.cpp`) | `/proc`, `/sys`, `kfd` | CPUID, `GlobalMemoryStatusEx`, registry, DXGI (AMD), `nvidia-smi` |
| Hardware and quiet probes | `/proc`, `/sys`, `kfd` | `tools/hw_win32.py` (`winreg`, `GlobalMemoryStatusEx`, `GetSystemTimes`, `nvidia-smi`) |
| Background runs (20+ min) | `nohup`, `systemd-run --user` | PowerShell `Start-Process` redirecting output into `work\` |

## Install and run (user path)

A Windows release ships three platforms per version (built by `scripts/release-build-windows.sh`): `windows-x86_64-cuda`
(one build for NVIDIA RTX 30 series or newer GPUs), `windows-x86_64-hip` (one build for AMD RDNA3 `gfx1101` and RDNA4
`gfx1200`/`gfx1201` GPUs), and `windows-x86_64` (CPU backend, built for tests and for `tona setup --backend cpu`; a PC
without a supported GPU is not supported, see [install.md](../install.md#use-tona)). `tona setup` picks by the
detected GPU and installs under `%LOCALAPPDATA%\tona`, the same layout as on Linux:

| Path | Content |
|---|---|
| `versions\<v>\bin\` | `tona.exe`, `tona-server.exe`, `tona-app.exe`, `tona-agent.exe`, `tona-parse.exe`, `pdfium.dll`, `libomp.dll` (HIP), the license texts |
| `current` | directory junction to the active version (no administrator needed); `current\bin` is the folder of the command |
| `models\`, `prompt-cache\`, `profiles\` | models, checkpoints, expert profiles |
| `config\` | `tona.conf` and `api-key` |
| `state\` | `server.pid`, `server.log`, launch history |

`tona setup` adds `%LOCALAPPDATA%\tona\current\bin` to your user `PATH` (value `Path` of `HKCU\Environment`, once, if you
keep "command tona" ticked on the last page); `tona uninstall` removes the entry. `TONA_INSTALL_DIR` moves the root.

| Command | What it does on Windows |
|---|---|
| `tona app` | opens the local chat and notes app (`tona-app.exe`) in a native desktop window (or from the Start Menu `tona` shortcut) |
| `tona setup` | detects the GPU (`nvidia-smi` for NVIDIA, DXGI for AMD RDNA3/RDNA4), picks the matching backend, installs the release and models |
| `tona start` | runs `tona start --foreground` as a detached background process of your user, output in `state\server.log`; that process stays as the supervisor and the server is its child in a job object, so ending the supervisor ends the server |
| `tona stop` | asks the supervisor named by `state\server.pid` (if it is still a `tona` or `tona-server`) to stop the server, waits up to 25 s, then ends the process; says "not running" when there is none |
| `tona autostart on` | a value `Tona` in `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` starts `tona start` at login |
| `tona update --check` | looks for a new release (signed manifest), installs nothing |
| `tona uninstall --yes` | stops the server, removes the Run value, settings and the install folder except `models\`; the program files of the running `tona.exe` go a few seconds after it ends |

A crashed server is started again 30 s later, at most 3 starts in 10 minutes (the rule of the systemd unit on Linux); after that `tona status` names the reason and `state\server.log` has it. `tona stop`, `tona restart`, the control center, the updater and `tona uninstall` never restart it. The stop is graceful: the server finishes its teardown, so queued prompt checkpoints reach the SSD. Details: [server-restart.md](../architecture/server-restart.md).

### Runtime files

All Windows releases ship pinned `pdfium.dll` (Authenticode-signed) next to `tona-parse.exe`, and the HIP release additionally ships upstream LLVM `libomp.dll` (Authenticode-signed, built with the static C runtime) next to `tona-server.exe`. The C runtime (`/MT`), the CUDA runtime (`cudart_static`), and OpenSSL are linked in, with no Visual C++ Redistributable required. The programs import only Windows system DLLs, `pdfium.dll`, `nvcuda.dll` (NVIDIA display driver), `amdhip64_7.dll` (AMD Radeon display driver), and `libomp.dll` (shipped with HIP); the release build checks this with `dumpbin /dependents` ([release.md](../maintain/release.md#windows-runtime-files)).

`tona-server.exe` computes every matrix in its own CUDA or HIP GEMM kernels and has no `cuBLASLt` or `rocBLAS` dependency.
