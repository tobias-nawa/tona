# Changelog

All notable changes to Tona are written here, newest first, in the form of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The text of a version is what the release page shows and
what `tona` shows in its update dialog, so write for the user, in short lines. To release, run
`scripts/release-next.py` (it computes the version and drafts the section from the pull request titles), edit the
section for users and keep an empty `[Unreleased]` above it; the release script takes the text of the
version from here and fails without it (docs/maintain/release.md).

## Versioning

Tona follows [Semantic Versioning](https://semver.org/). While the major version is 0, the public interface is not
frozen: **a minor version (0.Y.0) may contain breaking changes**, and each one is listed under "Changed" or "Removed"
with what to do. A patch version (0.Y.Z) fixes bugs and does not break the interface.

The version is computed from the titles of the pull requests, which are Conventional Commits
(`scripts/release-next.py`, `tools/gates/pr_title.py`): while the major version is 0, a breaking change (`!` in the
title or a `BREAKING CHANGE:` paragraph) or a `feat` raises the minor version, a `fix` or `perf` the patch version.
From 1.0.0 a breaking change raises the major version, a `feat` the minor, a `fix` or `perf` the patch. `docs`, `test`,
`refactor`, `build`, `ci` and `chore` alone make no release. The first release is 0.1.0.

What counts as the public interface:

- the commands and options of `tona` and `tona-server`,
- the keys of the settings file `~/.config/tona/tona.conf` and the environment variables documented in `docs/`,
- the HTTP API (OpenAI- and Anthropic-compatible endpoints) of `tona-server`.

Not part of it: output texts of the programs, the layout of the user interface, internal file formats, the files
under `research/`, the code of the engine, and measured speeds.

## [Unreleased]

## [1.0.0] - 2026-12-06

### Added

- **Six launch models across AMD HIP, NVIDIA CUDA, and Apple Metal:**
  - **Inkling 2 Mini** (11.9 GB, DSpark speculative drafter) — top coding and agent tool-calling model, running from 8 GB VRAM via zero-copy MoE offload and Metal Split-K attention.
  - **Ornith 1.5 35B-A3B** (21.7 GB, built-in MTP drafter & vision) — fastest coding and quick agent turns, running from 8 GB VRAM.
  - **Coder** (62.5 GB, MTP / DFlash2 drafter & vision) — large coding model for 64 GB RAM PCs.
  - **Ministral 3 14B Instruct** (8.2 GB) — compact multilingual assistant fitting completely inside 12 GB VRAM or a 16 GB Mac.
  - **Nemotron 3.5 Bolt 74B** (23.0 GB, LiLiCorr drafter) — deep knowledge, research, and long documents.
  - **Kolibri 1.1 (`IQ2_XS`)** (21.3 GB) — fast Apache-2.0 German and English assistant with strong web search & RAG, fitting 32 GB RAM PCs and 32 GB Macs.
- **Roofline optimizations across all three GPU backends:**
  - **AMD HIP (`gfx1200`):** Waves A–D prefill and decode kernels (WMMA attention, LDS IQ LUTs, zero-drain async MoE routing, compact Q8_0 routers, GPU-direct bypass, NVFP4 `Raw<40>` matvec, and WMMA FP16 LiLiCorr scorer).
  - **NVIDIA CUDA (`sm_89+`):** FP8 E4M3 prefill, `IQ1_M` support, batched Kolibri 1.1 prefill/GQA-12/CUDA Graph, and Ministral 3 GQA-4/FP8 kernels (up to 47.8x faster Kolibri 1.1 prefill on RTX 4090).
  - **Apple Silicon Metal:** Superblock-coalesced matvec, 4-simdgroup FP16 prefill GEMM, GQA-4 FlashAttention-2, DeltaNet chunked prefill, `IQ1_M` / `IQ*` vectorized matvec, and `MTLDispatchTypeConcurrent` encoding across all architectures.
  - **Qwen4-35B-A3B** architecture support (`Qwen4Format`, HIP and Metal kernels).
- **Symmetric multilingual quality benchmark (`bench/quality/`):** 440 paired DE/EN/FR/ES items across knowledge, math, web-search calibration/hallucination traps, and instruction following.
- **Continuous hardware fit:** `tona setup` sizes models continuously to your actual GPU VRAM and system RAM (from 8 GB / 12 GB desktop GPUs and 16 GB+ Apple silicon Macs up to 24 GB+ GPUs and 64 GB+ workstations) instead of fixed hardware buckets.
- **Streamlined 4-step Setup Wizard (`tona setup`):** Tasks & Languages, Models (unified calm single-list view), Options, and Review — automatically skipping the hardware screen when your GPU and driver checks pass.
- **One-line install per OS:** `install.sh` for Linux (auto-detecting AMD Radeon and NVIDIA GeForce) and Apple silicon macOS, plus `install.ps1` for Windows 11 — shipped inside each signed release, launching the signed `tona` binary from a temporary folder and cleaning up automatically.
- **Shell tab completions & package-manager generators:** `tona completions bash|zsh|fish|powershell` for native CLI tab completion, plus `scripts/release-packaging.py` to generate Homebrew Tap formulas and WinGet manifests from release `SHA256SUMS`.
- **OpenAI & Anthropic APIs, coding agents, and local app:** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) endpoints on `http://127.0.0.1:8662`, `tona api` quick-start, launchers for `tona claude`, `tona opencode`, `tona junie`, and `tona pi`, and the local browser app `tona-app` for chat and Markdown notes.
- **Stepped Dynamic KV & single-pass async caching:** lower idle VRAM footprint and faster cold starts across backends.

### Security

- **Hardware-backed release signing:** Offline minisign release keys (`release/main.pub`, backup `release/backup.pub`) moved to YubiKey 5 PIV Ed25519 hardware tokens (`scripts/release_sign_yubikey.py`).
- **Native OS code signing:** Apple Developer ID + notarization on macOS (`macos-arm64-*`) and Authenticode via Microsoft Azure Artifact Signing on Windows (`windows-x86_64-*`, `windows-x86_64-cuda-*`).
- **Supply-chain & MitM documentation:** Published full defense matrix and 3-command user verification instructions in `SECURITY.md` and `CODE_SIGNING_POLICY.md`.

### Changed

- Switched default Kolibri 1.1 recommendation from `Q4_K_M` (45.5 GB) to `IQ2_XS` (21.3 GB) based on symmetric 440-item multilingual quality evaluation (2.1x less memory, 1.9x faster, within 2.7 pp of `Q4_K_M`).
- Persisted the installed server platform in `state.json` so `tona update` and `tona --version` always follow the active GPU backend.
- Rewrote user-facing documentation in plain English and aligned all model/platform tables to v1.0.0.
- Linux release builds run inside a pinned Ubuntu 24.04 container (`glibc 2.39`, `g++-14`) matching `scripts/release-verify-build.sh` (with rootless Podman SELinux compatibility).

## [0.1.0] - 2026-11-27

### Added

- `tona` asks on its first start (and again with `tona setup`): it detects your hardware, asks what you want to do
  and in which programming languages, recommends one model per task with its measured speed, strengths and limits,
  downloads it and sets up the server (a systemd user unit on Linux, launchd on macOS). Autostart is off unless you
  choose it.
- After the installation the setup asks two things, each an explicit tick: add `~/.local/bin` to your PATH (a marked
  block in your shell profile, removed again by `tona uninstall`) and check for updates once a day.
- `tona`, the control centre: running conversations with decode and prefill rate, memory, last requests, server
  start and stop, and a launcher for coding agents (Claude Code, OpenCode, Junie, Pi) that talk to the local server.
- `tona` is the one program you download: setup, control centre, commands without a screen, the coding agents, the
  background server, `tona update` and `tona uninstall`; it needs neither bash nor `jq`.
- `tona-server`: OpenAI- and Anthropic-compatible API on `127.0.0.1:8662`, optional API key.
- Three models on the PC: Coder (Qwen3.8-Flash-Next, IQ1_M) for coding agents, Ornith 1.5 35B-A3B (Q4_K_M) for
  coding, strong in Rust, and Nemotron 3.5 Bolt 74B-A9B (2-bit) for knowledge and research. Numbers and limits:
  README and `BENCHMARKS.md`.
- Updates you switch on yourself: `tona` checks for a new release (two small files, no identifier) and installs
  it only after you confirm. Every release is signed with minisign and carries build attestations.
- Experimental: macOS 15 or newer on Apple silicon (Metal). The release carries prebuilt `tona-server`,
  `tona` and the Metal kernels as `macos-arm64-*` files; `tona` installs them into `~/.local/share/tona`
  (`tona start`, `tona stop`, `tona update`, optional autostart at login). On the Mac the setup offers the Coder
  with one agent and 32K context. Not part of the Mac release yet: notarization (a browser download needs one
  command, see `docs/use/macos.md`).

### Security

- Releases are installable only with a valid minisign signature of `manifest.json` (published as
  `manifest.json.minisig`); the installer and `tona` check it against keys compiled into the program, then size
  and SHA-256 of every file. Release key ID 8023179EE8B21737 (`release/main.pub`), backup key ID
  DDEC9F11E653337D (`release/backup.pub`). How to check by hand: `docs/maintain/release.md`.
- Model files are checked against pinned SHA-256 values; a wrong file never gets its final name.

### Known limits

- Supported: AMD Radeon RX 9060 XT (16 GB) with 64 GB of DDR5 on Linux. Apple silicon with macOS 15 or newer is
  experimental (see above): Coder only, one agent. Other hardware is not supported yet.
- Not built yet, no date promised: reading documents and images, audio to text, reading aloud, image generation.

[Unreleased]: https://github.com/tobias-nawa/tona/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/tobias-nawa/tona/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/tobias-nawa/tona/releases/tag/v0.1.0
