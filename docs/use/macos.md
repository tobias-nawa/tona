# macOS

Tona runs natively on Apple silicon Macs (M1–M5, 16 GB+ unified memory, macOS 15 or newer) using Apple Metal, with no Homebrew or Xcode required.

## Install from a release

Overview of all platforms: [install.md](../install.md).

Official releases are Developer ID signed and notarized.

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Or download `macos-arm64-tona` directly from [GitHub Releases](https://github.com/tobias-nawa/tona/releases/latest) without a script (`chmod +x macos-arm64-tona && ./macos-arm64-tona`).

Local unsigned dry-run builds (built without `TONA_REQUIRE_SIGNING=1`) use ad-hoc signing; if Gatekeeper quarantines a
locally built binary, clear the attribute once with `xattr -d com.apple.quarantine ./tona`. To verify an official
release's Minisign signature and GitHub build attestation by hand, see
[release.md](../maintain/release.md#check-a-release-by-hand-users).

Setup sizes all seven supported models (**Inkling 2 Mini**, **Ornith 1.5 35B-A3B**, **Qwen4 35B-A3B**, **Coder**, **Ministral 3 14B Instruct**, **Nemotron 3.5 Bolt 74B**, and **Bienenelfe 1.1**) continuously to your Mac's unified memory; see [hardware fit](installer.md#hardware-fit).

The setup verifies the maintainer's signature and every SHA-256 first, then:

- installs `tona-server`, `tona.metallib`, `libpdfium.dylib`, `tona`, `tona-app`, `tona-agent`, `tona-parse`, `Assets.car` (Light and Dark app icons), and the license texts into
  `~/.local/share/tona/versions/<version>/bin/` and activates the new version;
- downloads your chosen models, writes the API key and `~/.config/tona/tona.conf`;
- links `tona` into `~/.local/bin`, offers to add that folder to `PATH` ([Finish](installer.md#finish)), and installs `~/Applications/tona.app` (available in Spotlight, Applications, and the Dock); launch from Spotlight or with `tona app`.

`tona start` runs the server in the background (log `~/.local/state/tona/server.log`), `tona stop` stops it. A crashed server is started again 30 s later, at most 3 starts in 10 minutes; after that `tona status` names the reason ([server-restart.md](../architecture/server-restart.md)). `tona stop` and the updater never restart it. Start at
login is off unless you choose it in the setup or run `tona autostart on` (a LaunchAgent,
`~/Library/LaunchAgents/com.tobiasnawa.tona.plist`; same log). `tona autostart off` removes the LaunchAgent plist without stopping a running server (use `tona stop` to stop it). `tona` updates as on Linux ([update.md](update.md)). `tona uninstall`
removes Tona.

## Build from source

Backend developer rules: `engine/backends/metal/AGENTS.md`.

Requirements:

- macOS 15 or newer on Apple silicon (Metal Shading Language 3.2); Xcode or Command Line Tools, CMake 3.28+, Ninja, just
- `brew install openssl@3` and `-DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3)` (`openssl@4` breaks `httplib.h` under `-Werror`)

```sh
just test       # unit tests, token check, pytest, installer tests
just lint       # gates; clang-tidy in work/venv-tidy (tools/gates/requirements-tidy-macos.txt)
```

Metal backend (needs `xcodebuild -downloadComponent MetalToolchain`):

```sh
cmake -S engine -B work/build/mtl -G Ninja -DTONA_BACKEND_METAL=ON -DCMAKE_BUILD_TYPE=Release \
    -DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3)
ninja -C work/build/mtl tona-check tona-server
work/build/mtl/tona-check MODEL.gguf "PROMPT" -n 200   # against the CPU reference
```

`just build` builds in `work/build/engine`; `tona start` runs the server in the background (log `work/tona-server.log`)
until `tona stop`.

CI: job `engine-macos` in `.github/workflows/tests.yml` (`macos-15`) builds with Metal, runs `ctest -L unit` and the
installer tests, no model ([backends/README.md](../backends/README.md#tiers)). The release assets come from `scripts/release-build-macos.sh`.

## What differs from Linux

| Part | Linux (reference) | macOS |
|---|---|---|
| CPU target | `-march=${TONA_MARCH}` (znver5) | `-mcpu=${TONA_MCPU}` (apple-m1) |
| Row reads (`DirectRows`, PLE table) | io_uring, `engine/base/io/uring.cpp` | one `pread` per row, `engine/base/io/uring_pread.cpp`; `evict()` does nothing (use `direct`, i.e. `F_NOCACHE`) |
| CPU experts | AVX-512 | not built; `engine/cpu/experts/experts_unsupported.cpp` throws |
| RAM accounting (`engine/core/memory/budget.h`) | `/proc`, cgroups | Mach statistics (`engine/base/mem_macos.h`) |
| Page-cache drop of mapped weights | `madvise`, `posix_fadvise` | `madvise` only |
| Updater restart | `systemctl --user restart tona-server` | ends the `tona-server` of `server.pid`, starts `tona start --foreground` (`engine/update/script_service.cpp`) |
| Server start | systemd user unit that runs `tona start --foreground` | `tona start --foreground` in the background; at login only with `tona autostart on` (LaunchAgent runs the same command) |
| Restart after a crash | `Restart=on-failure`, 3 starts in 10 minutes, 30 s apart | the supervisor of `tona start --foreground`, same numbers ([server-restart.md](../architecture/server-restart.md)) |
| `scripts/gpu-status.sh` tests | run | skipped |
