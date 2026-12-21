# Install

Two paths: **Use Tona** installs a signed release, **Build from source** builds a checkout.

| I want to ... | Go to |
|---|---|
| run Tona on Linux (AMD or NVIDIA GPU) | [Linux (AMD and NVIDIA)](#linux-amd-and-nvidia) |
| run Tona on a Mac with Apple silicon | [macOS](#macos-apple-silicon) |
| run Tona on Windows with an NVIDIA or AMD GPU | [Windows (NVIDIA and AMD)](#windows-nvidia-and-amd) |
| run Tona in WSL2 on Windows 11 (experimental) | [WSL2 (experimental)](use/wsl.md) |
| build and test on Linux without a GPU | [Linux, no GPU](#linux-without-a-gpu) |
| build for AMD Linux (ROCm) | [Linux, AMD](#linux-amd-rocm) |
| build the CUDA backend on Linux | [Linux, NVIDIA](#linux-nvidia-cuda) |
| build on Windows (CPU or CUDA) | [Windows](#windows) |
| build the Metal backend | [macOS](#macos-metal) |
| fix a build error | [Common errors](#common-errors) |

Support levels: [backends/README.md](backends/README.md#tiers). Platform status: [README](../README.md#hardware).

## Use Tona

| Platform | Release | Status |
|---|---|---|
| Linux x86-64, AMD Radeon RX 7700 XT / 9060 XT / 9070 / 9070 XT | yes | supported |
| Linux x86-64, NVIDIA RTX 30 / 40 / 50 series | yes | supported |
| macOS 15+, Apple silicon (M1–M5, 16 GB+) | yes | supported |
| Windows 11 x64, NVIDIA RTX 30 / 40 / 50 series | yes | supported |
| Windows 11 x64, AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700 | yes | supported |
| Windows 11 WSL2, NVIDIA CUDA (`/dev/dxg`) | yes (`install.sh --wsl`) | experimental ([wsl.md](use/wsl.md)) |
| Android 8.0+ (companion app) | yes (`tona-<version>-android-universal.apk` on `mobile-v*`) | supported ([mobile/README.md](../mobile/README.md)) |
| CPU only, other GPUs | no | not supported (`tona setup` exits 3; `--backend cpu` is for tests) |

Every release program checks the maintainer's signature and the SHA-256 of every file before it installs
([update.md](use/update.md#checking-a-release-by-hand)). Nothing is installed as root.

### Linux (AMD and NVIDIA)

One command works for both AMD and NVIDIA GPUs: `install.sh` downloads the signed `tona` binary into a temporary directory, starts the guided setup (which detects your GPU and fetches the matching signed server and runtime automatically, with no CUDA Toolkit or ROCm install needed), and cleans up on exit.

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Prefer a direct binary download without a script? Download `linux-x86_64-tona` from [GitHub Releases](https://github.com/tobias-nawa/tona/releases/latest) (it links neither ROCm nor CUDA and auto-detects AMD or NVIDIA during setup), run `chmod +x linux-x86_64-tona && ./linux-x86_64-tona`, then delete the downloaded file afterward.

The guided setup has two pre-filled steps (Languages & Coding and Recommended, with optional Options via `o`), so pressing Enter twice gives a working setup. Nothing large downloads unasked.
Details: [installer.md](use/installer.md).

#### Linux, AMD

| Need | Value |
|---|---|
| GPU | AMD Radeon RX 7700 XT / 9060 XT / 9070 / 9070 XT (8 GB VRAM or more, 16 GB+ recommended), amdgpu driver, access to `/dev/kfd` (group `render`) |
| RAM | 16 GB or more (32–64 GB recommended for larger MoE models) |
| Disk | 8 GB to 58 GB depending on the models chosen; setup shows the total and checks free space before downloading |
| System | x86-64 Linux with systemd (user unit); glibc, libstdc++, and libgcc_s from the distribution (OpenSSL 3 is linked statically; OpenMP is bundled in `runtime/`) |

#### Linux, NVIDIA

Uses the same single Linux download command above ([cuda.md](backends/cuda.md)).

| Need | Value |
|---|---|
| GPU | NVIDIA RTX 30 / 40 / 50 series, 8 GB VRAM or more (12–16 GB+ recommended), current NVIDIA driver (`nvidia-smi`) |
| RAM | 16 GB or more (32–64 GB recommended for larger MoE models) |
| Disk | 8 GB to 58 GB depending on the models chosen; setup shows the total and checks free space before downloading |
| System | x86-64 Linux with systemd (user unit); glibc, libstdc++, and libgcc_s from the distribution (OpenSSL 3 is linked statically); no CUDA Toolkit needed |

| Step | Command |
|---|---|
| Desktop app | `tona app` or the `tona` app launcher in your desktop menu ([app/README.md](../app/README.md)) |
| Check | `tona doctor`, then `tona status` |
| Start, stop | `tona start`, `tona stop` |
| Start at login | `tona autostart on` |
| Update | `tona update` ([update.md](use/update.md)) |
| Roll back | `tona update --rollback` |
| Uninstall | `tona uninstall` (asks; the models stay unless you say so, or pass `--models`) |

Setup again: `tona setup` starts from your last choices (an interrupted setup says so on the first page and goes on
with them); models on disk show `on disk`, and a model you no longer choose keeps its files (setup names
it; remove it in `tona`, key `2`, then `x`). Without a screen: `tona setup --models coder --yes`. The server listens on
`http://127.0.0.1:8662`.

### macOS, Apple silicon

Runs natively on Apple silicon via Metal ([macos.md](use/macos.md)).

| Need | Value |
|---|---|
| Mac | Apple silicon (M1–M5), macOS 15 or newer |
| RAM | 16 GB or more (32 GB+ for Ornith/Bolt/Bienenelfe, 64 GB+ for Coder) |
| Disk | 8 GB to 58 GB depending on the models chosen |
| Software | none: no Homebrew, no Xcode |

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Prefer a direct binary download without a script? Download `macos-arm64-tona` from [GitHub Releases](https://github.com/tobias-nawa/tona/releases/latest) and run `chmod +x macos-arm64-tona && ./macos-arm64-tona`. Official macOS releases are Developer ID signed and notarized.

The setup is the same as on Linux ([installer.md](use/installer.md)). The server runs as a background process (log
`~/.local/state/tona/server.log`); start at login is a LaunchAgent and off unless you choose it.

| Step | Command |
|---|---|
| Desktop app | `tona app` or the `tona` app launcher in your desktop menu ([app/README.md](../app/README.md)) |
| Check | `tona doctor`, then `tona status` |
| Update | `tona update` |
| Uninstall | `tona uninstall` |

### Windows (NVIDIA and AMD)

Runs natively on Windows 11 x64 via CUDA or AMD HIP ([windows.md](use/windows.md)).

| Need | Value |
|---|---|
| GPU | NVIDIA RTX 30 / 40 / 50 series or AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700 (8 GB VRAM or more, 12–16 GB+ recommended), current display driver |
| System | Windows 11 x64; requires no Git, Visual Studio, CUDA Toolkit, or AMD ROCm SDK |
| Disk | 8 GB to 58 GB depending on the models chosen |

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

To pass options to the setup (such as `--yes`, [installer.md](use/installer.md)), use the script block form. A version goes in `TONA_VERSION`:

```powershell
$env:TONA_VERSION = 'v1.0.0'   # optional; the default is the latest release
& ([scriptblock]::Create((irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1))) --yes
```

If the setup ends with an error, the one-line form stops with `tona: setup exited with code N` (the codes are in the [exit codes](use/installer.md#exit-codes) of the setup). Saved as a file (`.\install.ps1 --yes`), the script returns that code as its own exit code.

Prefer a direct binary download without a script? Download `windows-x86_64-tona.exe` from [GitHub Releases](https://github.com/tobias-nawa/tona/releases/latest) and run it directly.

`tona.exe` runs the guided setup ([installer.md](use/installer.md)): it checks the signed release, installs it into
`%LOCALAPPDATA%\tona` with no administrator rights or external runtime installers required,
downloads the model and, with "At login" in the Options step, starts the server as a background process of your user now and at every login (else `tona start`). Official Windows releases are Authenticode-signed via Microsoft Azure Artifact Signing ([CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)). Details: [windows.md](use/windows.md#install).

### Windows Subsystem for Linux (WSL2, experimental)

Requires Windows 11 with updated WSL2 (`wsl --update`), `/dev/dxg`, and a current Windows NVIDIA GPU driver ([wsl.md](use/wsl.md)).

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh -s -- --wsl
```

## Build from source

Rules for changes: [AGENTS.md](../AGENTS.md). Recipes and layout: [development.md](contribute/development.md). Every
build runs the gates with `just lint` and the tests with `just test`; neither needs a GPU or a model.

To install unsigned binaries from your local checkout into `~/.local/share/tona` and `~/.local/bin` (developers only, not a verified release):

```sh
just install
```

`just install` warns that the build is unverified, asks `Agree? [Y/n]`, builds the engine and apps, stages them into `~/.local/share/tona/versions/dev` (mode `0700`), switches `current`, and links `tona`, `tona-app`, and `tona-agent` in `~/.local/bin`. Pass `--no-build` to install already-built outputs from `work/build/`.

| Platform | Needs | Backend | CI job |
|---|---|---|---|
| Linux, AMD | ROCm toolchain from `scripts/setup.sh` | `hip` (supported) | `engine-cpu-tests`, `ubuntu-no-gpu` |
| Linux, no GPU | the same, `--no-gpu` | `cpu` (tests only) | `ubuntu-no-gpu`, `e2e-cpu` |
| Linux, NVIDIA | CUDA Toolkit 12.6 or newer (12.8+ for Blackwell `sm_120`) | CUDA (supported) | `build-linux-cuda` (release) |
| Windows | Visual Studio, CMake, Ninja, OpenSSL | `cpu` (tests), CUDA or AMD HIP (supported) | `engine-windows`, `engine-windows-cuda` |
| macOS | Xcode tools, Homebrew packages | Metal (supported) | `engine-macos` |

### Linux, AMD (ROCm)

Prerequisites:

| Tool | Version |
|---|---|
| Python with `venv`, git, cmake, ninja | Python 3.11 or newer |
| GCC | 14 or newer (`-march=znver5`); Ubuntu 24.04 needs `g++-14`, Fedora 44 has 16 |
| OpenSSL development files | `libssl-dev` (Debian, Ubuntu), `openssl-devel` (Fedora) |
| `just` | 1.40 or newer; Ubuntu 24.04 packages 1.21, take the [release binary](https://github.com/casey/just/releases) |
| Free disk | 12 GB for the toolchain |
| GPU | RX 9060 XT, access to `/dev/kfd` (group `render`) |

```sh
git clone https://github.com/tobias-nawa/tona && cd tona
scripts/setup.sh            # ROCm 10.1 and gate tools into work/, self-test, WMMA smoke test; no sudo
source toolchain/env.sh     # activate the toolchain (once per shell)
just build                  # engine into work/build/engine
```

Optional model and guided setup of the checkout ([development.md](contribute/development.md#first-build)):

```sh
tools/get_model.py coder-iq1_m      # pinned revision and SHA-256
work/build/engine/tona setup        # builds, trial run, writes work/tona.conf
```

Tests:

| Command | Needs | Runs |
|---|---|---|
| `just test` | compiler and cmake | unit tests, mini-model token check, pytest, installer tests |
| `just lint` | the toolchain from `setup.sh` (clang-tidy), `origin/main` as base | all gates on your changes |
| `just test-gpu` | GPU and model | tests with the model, API test |
| `just ready` | all of the above that fit this machine | the set before review |

### Linux, without a GPU

For any other GPU, a laptop or a container. Same prerequisites as above, except GPU access.

```sh
git clone https://github.com/tobias-nawa/tona && cd tona
scripts/setup.sh --no-gpu   # same toolchain and gate tools, skips the steps that need /dev/kfd
just lint
just test
```

CI runs exactly these steps on Ubuntu 24.04 with `g++-14`, `cmake`, `ninja-build`, `libssl-dev`, `pkg-config`,
`python3-venv`, `python3-pip`, `jq`, `curl` and the `just` release binary (job `ubuntu-no-gpu`). The engine builds and
its tests run; the server cannot load a model without a backend.

### Linux, NVIDIA (CUDA)

Backend rules: [engine/backends/cuda/AGENTS.md](../engine/backends/cuda/AGENTS.md). CUDA 12.6 is the minimum (`12.8+` when building Blackwell `sm_120`); tested with CUDA 12.6, 12.8, 13.0, 13.2, 13.4, and 13.5.

| Tool | Version |
|---|---|
| CUDA Toolkit (`nvcc`) and NVIDIA driver | 12.6 or newer (`12.8+` for Blackwell `sm_120`) |
| GCC, cmake, ninja, OpenSSL development files, Python | as in [Linux, AMD](#linux-amd-rocm) |

```sh
cmake -S engine -B work/build/cuda -G Ninja -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DCMAKE_BUILD_TYPE=Release
ninja -C work/build/cuda tona-check tona-server tona-cuda-bench
ctest --test-dir work/build/cuda -L unit --output-on-failure
```

`TONA_CUDA_ARCHS` is `sm_120` here (Blackwell); the default `"80;86;89;120"` builds one fatbinary for Ampere, Ada and
Blackwell. `just lint` and `just test` need `scripts/setup.sh --no-gpu` as above.

### Windows

Native Windows 11, no WSL. CI builds and tests the engine, `tona.exe` and the installer without a GPU (job
`engine-windows`, including `e2e_cpu.py`); the CUDA backend compiles and links in CI without a device (job
`engine-windows-cuda`; the HIP variant compiles in `engine-windows-hip`), and the release build runs as a dry run (job `release-build-windows`). Windows supports both
NVIDIA CUDA and AMD HIP (RX 7700/7800 XT, RX 9060 XT, RX 9070 / R9700 on Linux and Windows; [windows.md](use/windows.md)).

Prerequisites:

| Tool | Version |
|---|---|
| Visual Studio Build Tools, workload "Desktop development with C++" | 2022 (MSVC 14.44 or newer) or 2026; with CUDA see the table below |
| CMake, Ninja, Git | CMake 3.28 or newer |
| Python | 3.11 or newer |
| OpenSSL 3.x development files (headers and MSVC import libraries) | `vcpkg install openssl:x64-windows`, or Chocolatey `openssl` |
| CUDA Toolkit (CUDA build only) | 12.6 or newer (`12.8+` for Blackwell `sm_120`), matched to Visual Studio |

OpenSSL, two routes; both give a root folder to pass as `OPENSSL_ROOT_DIR`:

| Route | Command | Root |
|---|---|---|
| vcpkg | `vcpkg install openssl:x64-windows` | `<vcpkg>\installed\x64-windows` |
| Chocolatey (the route CI uses when no OpenSSL is found) | `choco install openssl -y` | `C:\Program Files\OpenSSL` or `C:\Program Files\OpenSSL-Win64` |

CI first looks in `OPENSSL_ROOT_DIR`, `C:\Program Files\OpenSSL`, `C:\Program Files\OpenSSL-Win64` and
`C:\vcpkg\installed\x64-windows`, and runs `choco install openssl` only when none has the headers and import libraries.
Put the root's `bin` folder on `PATH` for the tests.

Open an **x64 Native Tools Command Prompt** (or run `vcvars64.bat`), then:

```bat
cmake -S engine -B work\build\engine -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL -DOPENSSL_ROOT_DIR=C:\vcpkg\installed\x64-windows
cmake --build work\build\engine
ctest --test-dir work\build\engine -L unit --output-on-failure

cmake -S installer -B work\build\installer -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPENSSL_ROOT_DIR=C:\vcpkg\installed\x64-windows
cmake --build work\build\installer
ctest --test-dir work\build\installer --output-on-failure
```

CUDA build (CI uses sm_89 and sm_120):

```bat
cmake -S engine -B work\build\cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL ^
    -DOPENSSL_ROOT_DIR=C:\vcpkg\installed\x64-windows -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS="89;120"
cmake --build work\build\cuda
ctest --test-dir work\build\cuda -L unit --output-on-failure
```

Visual Studio with CUDA (`nvcc` accepts only the MSVC versions its `host_config.h` lists;
sources: [windows.md](use/windows.md)):

| Visual Studio | CUDA Toolkit | State |
|---|---|---|
| 2026 | 13.5.0 | full build in CI |
| 2026 | 13.4.3 | compiles a kernel in CI |
| 2026 | 13.2, 13.3 | `cudafe++` crashes (0xC0000005); do not use |
| 2022 | 13.2.2 | full build in CI once |

Gates and tests: `scripts/setup.sh` and `just` are Linux and macOS tools. On Windows set up the hooks by hand:

```bat
python -m venv work\venv-tools
work\venv-tools\Scripts\pip install -r tools\gates\requirements.txt
work\venv-tools\Scripts\pre-commit install
work\venv-tools\Scripts\pre-commit run --all-files
```

clang-tidy needs the Linux toolchain, so `just lint` is not available; CI runs the Windows jobs. Test conditions for a
measurement: `python tools\hw_report.py` and `python tools\quiet_check.py`.

**Windows installer and CLI** (NVIDIA RTX PRO 6000 machine, staged release layout, not a signed release):

| Command | Result |
|---|---|
| `tona --version`, `tona setup --print` | works; CUDA backend, GPU line and nearest class shown |
| `tona setup --yes --model-from <dir>` | installs the Coder |
| `tona start` | model loaded in 15.4 s |
| OpenAI and Anthropic chat | HTTP 200 with the key, 401 without |
| `tona stop`, `restart`, `autostart on` / `off`, `doctor`, `status` | work |

### macOS (Metal)

CI job `engine-macos` runs these steps on `macos-15` without a model.

| Tool | Version |
|---|---|
| macOS, Apple silicon | 15 or newer (Metal Shading Language 3.2) |
| Xcode or Command Line Tools | with the Metal toolchain: `xcodebuild -downloadComponent MetalToolchain` when `xcrun metal --version` fails |
| CMake, Ninja, just | CMake 3.28 or newer, just 1.40 or newer |
| Homebrew packages | `brew install openssl@3 ninja` |

```sh
cmake -S engine -B work/build/mtl -G Ninja -DTONA_BACKEND_METAL=ON -DCMAKE_BUILD_TYPE=Release \
    -DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3)
cmake --build work/build/mtl
ctest --test-dir work/build/mtl -L unit --output-on-failure
cmake -S installer -B work/build/installer -G Ninja -DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3)
cmake --build work/build/installer && ctest --test-dir work/build/installer --output-on-failure
```

`just test` runs the unit tests, the token check, pytest and the installer tests; `just lint` needs the clang-tidy
environment `work/venv-tidy` (`tools/gates/requirements-tidy-macos.txt`). Run the Metal build against the CPU reference
with a model: `work/build/mtl/tona-check MODEL.gguf "PROMPT" -n 200`. More: [macos.md](use/macos.md#build-from-source).

### tona app (browser chat)

Bundled in releases on Linux, macOS, and Windows. Launch it with `tona app` ([app/README.md](../app/README.md)). Building from source uses the pinned Go
(`toolchain/go.toml`, fetched and SHA-256 checked into `work/go/` by `scripts/go.sh`).

| Platform | Needs | Commands |
|---|---|---|
| Linux, macOS | the Linux or macOS prerequisites above | `just app` (then `tona app` or `just app-run`), tests: `just test` |
| Windows | Git for Windows (Git Bash) | in Git Bash, from `app/`: `bash ../scripts/go.sh build -o ../work/build/app/tona-app.exe ./cmd/tona-app`, tests `bash ../scripts/go.sh test ./...` |

The engine must run on `http://127.0.0.1:8662`; the app listens on `http://127.0.0.1:8667`. On Windows, the app
packages pass `go test` and run against `tona-server --backend cuda` in Edge at 1280 and 400 px.

#### Connect a phone or run headless

By default `tona app` listens only on `127.0.0.1:8667` so nothing is exposed on your network. Opt in when you want to
open the app from a phone or tablet on the same LAN, or run it headless on a workstation:

```sh
tona app --lan                                                  # desktop window + phone access on your LAN IP
tona app --server-only --lan                                    # headless server; prints pairing URL and QR code
tona app url --lan --qr                                         # print the LAN sign-in link and QR code anytime
tona app url --verbose                                          # the link, then a note on what the link opens (the reusable token)
```

`tona-app` prints its sign-in link only when it starts in a terminal, so a link never lands in a service log. Started
by the desktop launcher or a service, it prints nothing: run `tona app url` for the link, or start with `--print-url`.

Voice dictation in mobile browsers requires HTTPS. Two options provide TLS cleanly:

- **Reverse proxy (Tailscale Serve, Caddy, or Traefik):** Keep `tona-app` on `127.0.0.1:8667`, point your HTTPS proxy
  at `http://127.0.0.1:8667`, and pass `--public-url` so host/origin checks, `Secure` session cookies, and QR codes use
  the HTTPS address:
  ```sh
  tona app --server-only --public-url https://workstation.example.ts.net
  ```
- **Direct HTTPS on LAN (`mkcert` or own PEM certificate):** Pass `--tls-cert` and `--tls-key` (TLS 1.2 minimum, TLS
  1.3 preferred):
  ```sh
  tona app --server-only --lan --tls-cert cert.pem --tls-key key.pem
  ```

You can also generate a single-use 5-minute pairing QR code or sign out all devices at once under **Settings -> Devices**. Use `--host 192.168.1.50` to bind one specific interface address instead of `0.0.0.0`.

### Common errors

| Error | Fix |
|---|---|
| `just` rejects the `justfile` | `just` older than 1.40 (Ubuntu 24.04 has 1.21): use the [release binary](https://github.com/casey/just/releases) |
| `-march=znver5` not accepted | GCC older than 14: install `g++-14` and set `CC=gcc-14 CXX=g++-14` |
| `OpenSSL development files missing` | install `libssl-dev` or `openssl-devel` |
| `/dev/kfd missing` or `no access to /dev/kfd` | no AMD GPU: `scripts/setup.sh --no-gpu`; else add your user to the `render` group |
| `only N GB free` in `setup.sh` | free 12 GB |
| `pip` refuses a system-wide install (PEP 668) | use the venvs `scripts/setup.sh` creates in `work/`; `just` finds them |
| `toolchain/env.sh: ... is missing` | run `scripts/setup.sh` first |
| build fails in `httplib.h` on macOS | pass `-DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3)` (OpenSSL 4 is tested on Linux in CI job `engine-openssl4`) |
| Metal compiler missing | `xcodebuild -downloadComponent MetalToolchain` |
| `cudafe++` dies with 0xC0000005 | CUDA 13.2 or 13.3 with Visual Studio 2026: use 13.4.3 or 13.5.0 ([table](#windows)) |
| `tona setup` exits 3 | no backend for this hardware |
| `tona setup` exits 4 | not enough free space; free it and run again, the download resumes |
| `tona setup` exits 5 | a download failed; run again |
| gated model answers 401 or 403 | accept the terms on the model page, set `HF_TOKEN`, start again ([installer.md](use/installer.md#license-and-gated-models)) |
| `signature check failed` | do not install; [update.md](use/update.md#when-something-fails) |
