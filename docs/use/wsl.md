# Windows Subsystem for Linux (WSL2, experimental)

Run Tona inside WSL2 on Windows 11 with GPU passthrough over `/dev/dxg`. WSL2 support is experimental; if you do not need a Linux shell for coding agents, use the [native Windows install](windows.md) (`install.ps1`).

## Install

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh -s -- --wsl
```

`install.sh --wsl` verifies `/dev/dxg`, checks for the NVIDIA CUDA or AMD ROCm WSL runtime, downloads the signed `linux-x86_64-tona` binary, and launches `tona setup`. Setup detects your GPU via `nvidia-smi` (or `rocminfo` when installed) and fetches the matching signed Linux release.

## Prerequisites

| Requirement | Details |
|---|---|
| Windows and WSL2 | Windows 11 x64 with WSL2 updated via `wsl --update` in PowerShell |
| GPU driver (Windows host) | Current NVIDIA Game Ready or Studio driver (RTX 30 / 40 / 50 series, 8 GB+ VRAM); do not install a Linux NVIDIA kernel driver inside WSL2 |
| GPU passthrough device | `/dev/dxg` present inside WSL2 (provided automatically by WSL2 and the Windows GPU driver) |
| RAM and disk | 16 GB+ allocated to WSL2 (32-64 GB for larger MoE models; configurable in `%UserProfile%\.wslconfig`) and 8-58 GB free on the Linux filesystem (`~`, not `/mnt/c`) |
| Optional systemd | Add `[boot]` and `systemd=true` to `/etc/wsl.conf` (then `wsl --shutdown`) to use `tona autostart on` and user units |
| Optional mirrored networking | Set `networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig` if you access `tona-server` or `tona app --lan` from Windows or LAN devices |

Store downloaded models on the WSL2 Linux filesystem (the default `~/.local/share/tona/models`), not under `/mnt/c`, because 9P cross-filesystem I/O slows model loading and expert paging.

## Coding agents and `tona app`

Run supported coding agents directly inside your WSL2 repositories against the local server (`http://127.0.0.1:8662`):

```sh
tona claude
tona opencode
tona junie
tona pi
```

Open the local workspace app from WSL2:

```sh
tona app --browser
```

When no Linux display (`DISPLAY` or `WAYLAND_DISPLAY`) or `xdg-open` is available, `tona app` falls back to `wslview` (from `wslu`) or `cmd.exe /c start` to open `http://127.0.0.1:8667` in your default Windows browser. You can also run `tona app --no-open` and copy the printed loopback URL into Windows manually.

## Current limitations

- Experimental target: WSL2 runs through the Windows WDDM driver (`/dev/dxg`) and Hyper-V memory/I/O virtualization. Windows TDR (2-second display timeout) still applies when the GPU drives your desktop.
- NVIDIA CUDA is the primary WSL2 path. AMD ROCm on WSL2 depends on AMD's ROCm for WSL driver and user-space runtime (`rocminfo` / `libhsa-runtime64.so`) and has narrower GPU coverage than native Linux.
- Without systemd enabled in `/etc/wsl.conf`, start and stop the server manually (`tona start`, `tona stop`) instead of `tona autostart on`.
- For non-WSL workflows or native desktop windows, use the [native Windows installer](windows.md).
