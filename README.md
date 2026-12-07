<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/tona-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/brand/tona-logo-light.svg">
  <img alt="Tona" src="docs/brand/tona-logo-light.svg" width="260">
</picture>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/tobias-nawa/tona)](https://github.com/tobias-nawa/tona/releases/latest)
[![CI](https://github.com/tobias-nawa/tona/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/tobias-nawa/tona/actions/workflows/check.yml?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/tobias-nawa/tona/badge)](https://scorecard.dev/viewer/?uri=github.com/tobias-nawa/tona)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/17556/badge)](https://www.bestpractices.dev/projects/17556)

Local AI inference engine and desktop assistant for AMD, NVIDIA, and Apple Silicon GPUs.

Tona measures your GPU memory and system RAM, recommends models for coding, research, or chat, and serves them locally behind OpenAI- and Anthropic-compatible APIs. Large models spill across GPU memory, RAM, and SSD so 8 to 16 GB desktop GPUs and 16 GB Macs can run 30B to 70B models.

![tona control center](docs/images/tona-start.png)

## Install

Linux (AMD Radeon or NVIDIA GeForce) and macOS (Apple Silicon):

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Windows (NVIDIA RTX 30 / 40 / 50 series, PowerShell):

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

Both scripts install per-user (`~/.local/bin/tona` on Linux and macOS, `%LOCALAPPDATA%\tona` on Windows, no admin rights), verify release signatures, and launch the setup. Direct binary downloads, update, uninstall, and building from source: [docs/install.md](docs/install.md). Setup details: [docs/use/installer.md](docs/use/installer.md).

## Hardware

| Platform | GPU backend | Minimum memory | Notes |
|---|---|---|---|
| Linux (AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700) | AMD ROCm/HIP | 8–16 GB VRAM + 16 GB+ RAM | [Reference platform](docs/backends/reference-platform.md) |
| Linux & Windows (NVIDIA RTX 30 / 40 / 50 series) | NVIDIA CUDA | 8–24 GB VRAM + 16 GB+ RAM | [Linux](docs/install.md#linux-nvidia), [Windows](docs/use/windows.md) |
| macOS (Apple Silicon M1–M5) | Apple Metal | 16 GB+ unified memory | [macOS guide](docs/use/macos.md) |

Other hardware: tell your coding agent "optimize Tona for my hardware" ([docs/contribute/optimize-for-your-hardware.md](docs/contribute/optimize-for-your-hardware.md)).

![Setup model recommendations](docs/images/installer-models.png)

## Use

| Command | Does |
|---|---|
| `tona` | open the control center (starts setup on first run) |
| `tona app` | open the local browser chat and Markdown notes (`--no-open`, `url`) |
| `tona api` | print OpenAI and Anthropic API endpoints (`http://127.0.0.1:8662`) and masked key (`--show-key`) |
| `tona setup` | run the guided setup again (tasks, languages, models, options) |
| `tona start` / `stop` / `restart` | start, stop, or restart the local server |
| `tona status` / `doctor` | server status and system checks |
| `tona models` / `models get` / `use` | list, download, or switch models |
| `tona config` / `licence` / `accept` | settings and model licenses |
| `tona claude` / `opencode` / `junie` / `pi` | launch a coding agent against the local server in the current folder |
| `tona update` | check for a release, install it, restart, or roll back |
| `tona autostart on` / `off` / `status` | start the server at login |
| `tona completions <shell>` | print tab-completion script (`bash`, `zsh`, `fish`, `powershell`) |
| `tona uninstall` | remove Tona (keeps downloaded models unless requested) |
| `tona --version` | print version, platform, and backend |

Local chat and Markdown notes via `tona app` ([app/README.md](app/README.md)):

![tona-app local chat and notes](docs/images/tona-app-chat.png)

## Models

Seven launch models, all running across AMD HIP, NVIDIA CUDA, and Apple Metal. Models are downloaded from Hugging Face under their own licenses.

| Model | Size | Strengths |
|---|---|---|
| Inkling 2 Mini | 11.9 GB | Coding, agent tool calls, and math; runs from 8 GB VRAM |
| Ornith 1.5 35B-A3B | 21.7 GB | Multilingual knowledge and web search (DE/EN/FR/ES), fast coding turns; runs from 8 GB VRAM |
| Qwen4 35B-A3B | 34.9 GB | Closed-book knowledge (89.2%, 97.9% STEM/CS), multilingual (90.5%), C#/TypeScript/Rust, 1M context, Apache-2.0; fits 16-24 GB GPUs + 32 GB RAM and 32 GB Macs |
| Qwen Coder | 62.5 GB | Large coding model for 64 GB RAM PCs (C#, Python, JavaScript); direct answers on 16-24 GB GPUs |
| Ministral 3 14B Instruct | 8.2 GB | Compact multilingual assistant (EN, FR, ES, DE; 100% web-search discipline); fits 12 GB VRAM and 16 GB Macs |
| Nemotron 3.5 Bolt 74B | 23.0 GB | Closed-book knowledge (EU history, FR/ES) and instruction following |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | Apache-2.0 German and English assistant for web search and RAG; fits 32 GB RAM and 32 GB Macs |

## Benchmarks

### Decode (tok/s)

| Model | RTX 4060 Ti (8 GB / 32 GB RAM) | RTX 4070 (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 9 | 81 | 74 | 160 | 27 |
| Ornith 1.5 35B-A3B | 39 | 113 | 126 | 391 | 63 |
| Qwen4 35B-A3B | - | - | 95 | 266 | 50 |
| Qwen Coder | - | - | 95 | 183 | 10 |
| Ministral 3 14B Instruct | - | 54 | 34 | 100 | 28 |
| Nemotron 3.5 Bolt 74B | - | 61 | 90 | 333 | 32 |
| Kolibri 1.1 | - | - | 82 | 310 | 42 |

*Server E2E decode with default drafters (M1 Max Ornith 1.5: 63 tok/s raw `b=1`, 58 tok/s E2E including prompt prefill). `-`: not measured on that test machine; RTX 4060 Ti and RTX 4070 figures predate the release-candidate optimizations and will be re-measured. `tona setup` estimates speeds for your actual GPU and RAM.*

### Prefill (4K prompt, tok/s)

| Model | RTX 4060 Ti (8 GB / 32 GB RAM) | RTX 4070 (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 50 | 497 | 2,466 | 6,551 | 305 |
| Ornith 1.5 35B-A3B | 303 | 590 | 5,085 | 11,200 | 617 |
| Qwen4 35B-A3B | - | - | 4,229 | 6,517 | 422 |
| Qwen Coder | - | - | 2,435 | 2,198 | 173 |
| Ministral 3 14B Instruct | - | 1,292 | 2,490 | 6,088 | 176 |
| Nemotron 3.5 Bolt 74B | - | 444 | 2,394 | 5,820 | 214 |
| Kolibri 1.1 | - | - | 3,770 | 4,867 | 300 |

*4K prompt (~4,096 tokens). Kolibri 1.1 uses the 21.3 GB `IQ2_XS` quantization across RX 9060 XT, RTX 4090, and Apple M1 Max.*

### Coding (78 Exercism tasks + 32 tool-call checks)

| Model | Tool calls | Python (18) | JS (20) | TS (10) | Rust (10) | Go (10) | C# (10) | Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Inkling 2 Mini | 32/32 | 16/18 | 13/20 | 9/10 | 9/10 | 8/10 | 9/10 | Reasoning on (default) |
| Qwen Coder | 32/32 | 13/18 | 12/20 | 7/10 | 0/10 | 5/10 | 10/10 | Direct answers (skip Rust) |
| Qwen4 35B-A3B | 32/32 | 7/18 | 7/20 | 8/10 | 6/10 | 5/10 | 9/10 | Direct answers (thinking off) |
| Ornith 1.5 35B-A3B | 32/32 | 5/18 | 8/20 | 7/10 | 5/10 | 2/10 | 8/10 | Direct answers (fastest turns) |

### Multilingual knowledge and web search (440 paired DE/EN/FR/ES items)

| Model | Size | Overall (440) | Knowledge (240) | Math (80) | Web search (80) | Instruction (40) | DE / EN / FR / ES |
|---|---:|---:|---:|---:|---:|---:|---|
| Ornith 1.5 35B-A3B | 21.7 GB | 91.1% | 88.3% | 91.2% | 98.8% | 92.5% | 91.8 / 92.7 / 88.2 / 91.8% |
| Qwen4 35B-A3B | 34.9 GB | 90.5% | 89.2% | 90.0% | 92.5% | 95.0% | 91.8 / 88.2 / 91.8 / 90.0% |
| Inkling 2 Mini | 11.9 GB | 88.0% | 81.2% | 92.5% | 98.8% | 97.5% | 87.3 / 86.4 / 88.2 / 90.0% |
| Kolibri 1.1 (`Q4_K_M`) | 45.5 GB | 88.0% | 82.1% | 92.5% | 98.8% | 92.5% | 89.1 / 90.0 / 85.5 / 87.3% |
| Nemotron 3.5 Bolt 74B | 23.0 GB | 87.7% | 84.2% | 92.5% | 88.8% | 97.5% | 83.6 / 88.2 / 89.1 / 90.0% |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | 85.2% | 77.5% | 92.5% | 98.8% | 90.0% | 87.3 / 89.1 / 80.9 / 83.6% |
| Ministral 3 14B Instruct | 8.2 GB | 83.2% | 77.5% | 91.2% | 100.0% | 67.5% | 82.7 / 84.5 / 81.8 / 83.6% |

*Symmetric evaluation with [`bench/quality/`](bench/quality/README.md) (`Global-MMLU`, `MGSM`, mock `web_search`, instruction following, and language purity). Full report: [2026-12-05-multilingual-quality-6models-9060xt.md](research/measurements/2026-12-05-multilingual-quality-6models-9060xt.md). Full methodology and individual runs: [BENCHMARKS.md](BENCHMARKS.md).*

## Documentation

- [How it works](docs/how-it-works.md) and [all features](docs/use/features.md)
- [Control center](docs/use/client.md), [browser app](app/README.md), and [settings](docs/use/environment.md)
- [Install and build from source](docs/install.md), [development setup](docs/contribute/development.md)
- [Contributing](CONTRIBUTING.md), [governance](GOVERNANCE.md), [roadmap](docs/roadmap.md), [security](SECURITY.md), [privacy](PRIVACY.md), [code signing policy](CODE_SIGNING_POLICY.md)
- [Full index](docs/README.md)

Tona never sends prompts to external servers. It downloads only the models you choose and checks for updates only if enabled ([PRIVACY.md](PRIVACY.md), [docs/use/update.md](docs/use/update.md)).

## Support

One maintainer. First reply to issues and pull requests within 14 days, to security reports within 7. Only the latest release receives fixes.

## License

Tona is MIT licensed ([LICENSE](LICENSE)) and runs locally without accounts, telemetry, or paid tiers.

Third-party licenses: [docs/contribute/licenses.md](docs/contribute/licenses.md). License policy: [docs/contribute/licence-policy.md](docs/contribute/licence-policy.md). Release signing: [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) (offline YubiKey 5 PIV minisign, Apple Developer ID notarization, Azure Artifact Signing).
