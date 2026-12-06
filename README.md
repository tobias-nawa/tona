# Tona

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/tobias-nawa/tona)](https://github.com/tobias-nawa/tona/releases/latest)
[![CI](https://github.com/tobias-nawa/tona/actions/workflows/check.yml/badge.svg)](https://github.com/tobias-nawa/tona/actions/workflows/check.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/tobias-nawa/tona/badge)](https://scorecard.dev/viewer/?uri=github.com/tobias-nawa/tona)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/17556/badge)](https://www.bestpractices.dev/projects/17556)

Your local AI Assistant for the Desktop PC.

No single local model fits every task and every machine. Pick what you do — coding with agents, research, or multilingual knowledge — and Tona recommends models that fit your exact GPU memory and system RAM continuously, spreading large models across GPU memory, system RAM, and SSD so they run fast from 8 GB / 12 GB desktop GPUs and 16 GB+ Macs up to flagship workstations.

![tona, the control centre](docs/images/tona-start.png)

## Install

Linux (AMD Radeon & NVIDIA GeForce) and macOS (Apple Silicon):

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Windows (NVIDIA RTX 30 / 40 / 50 series, PowerShell):

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

Both scripts come from the signed GitHub Release, download the matching `tona` binary into a temporary folder, start the guided setup, and remove the temporary folder on exit. `tona` installs per-user (`~/.local/bin/tona` on Linux/macOS, `%LOCALAPPDATA%\tona` on Windows — no `sudo` or admin rights), verifies release signatures before installing, and downloads only the models you choose. Direct binary downloads without a script, update, uninstall, and building from source: [docs/install.md](docs/install.md). Setup details: [docs/use/installer.md](docs/use/installer.md).

## Hardware

Tona ships native GPU support for **AMD**, **NVIDIA**, and **Apple Silicon**, automatically sized to your GPU memory and RAM:

| Platform | GPU backend | Minimum memory | Notes |
|---|---|---|---|
| Linux (AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700) | AMD ROCm/HIP | 8–16 GB VRAM + 16 GB+ RAM | [Reference platform](docs/backends/reference-platform.md) |
| Linux & Windows (NVIDIA RTX 30 / 40 / 50 series) | NVIDIA CUDA | 8–24 GB VRAM + 16 GB+ RAM | [Linux](docs/install.md#linux-nvidia), [Windows](docs/use/windows.md) |
| macOS (Apple Silicon M1–M5) | Apple Metal | 16 GB+ unified memory | [macOS guide](docs/use/macos.md) |

Other hardware: tell your coding agent "optimize Tona for my hardware" ([docs/contribute/optimize-for-your-hardware.md](docs/contribute/optimize-for-your-hardware.md)).

![The setup recommends one model per task](docs/images/installer-models.png)

## Use

| Command | Does |
|---|---|
| `tona` | control centre; starts the guided setup when nothing is installed yet |
| `tona app` | open the local chat and notes app in the browser (`--no-open`, `url`) |
| `tona setup` | run the guided setup again (tasks, languages, models, options) |
| `tona start` / `stop` / `restart` | start, stop, or restart the local server |
| `tona status` / `api` / `doctor` | server status, API endpoints & key, system checks |
| `tona models` / `models get` / `use` | list, download, or switch models |
| `tona config` / `licence` / `accept` | settings and model licences |
| `tona claude` / `opencode` / `junie` / `pi` | launch a coding agent against the local server in the current folder |
| `tona update` | check for a new release, install it, restart, or roll back |
| `tona autostart on` / `off` / `status` | start the server at login |
| `tona uninstall` | remove Tona (keeps downloaded models unless you ask to remove them) |
| `tona completions bash\|zsh\|fish\|powershell` | print shell tab-completion script |
| `tona --version` | version, platform, backend |

Tona serves both the OpenAI and Anthropic APIs on `http://127.0.0.1:8662` (run `tona api` for endpoints and the masked key, or `tona api --show-key` to reveal it). For local chat and Markdown notes, run `tona app` ([app/README.md](app/README.md)):

![tona-app, local chat and notes](docs/images/tona-app-chat.png)

## Models

Six launch models, all running across AMD HIP, NVIDIA CUDA, and Apple Metal. Models are downloaded from Hugging Face under their own licences.

| Model | Size | Best for |
|---|---|---|
| **Inkling 2 Mini** | 11.9 GB | Best overall coding and agent tool calls; strong STEM/math; runs from 8 GB VRAM |
| **Ornith 1.5 35B-A3B** | 21.7 GB | Best overall multilingual knowledge & web search (DE/EN/FR/ES) and fastest coding turns; runs from 8 GB VRAM |
| **Qwen Coder** | 62.5 GB | Large coding model for 64 GB RAM PCs; strong in C#, Python, and JavaScript; fast direct answers on 16–24 GB GPUs |
| **Ministral 3 14B Instruct** | 8.2 GB | Compact multilingual assistant (EN, FR, ES, DE; 100 % web-search discipline); fits in 12 GB VRAM & 16 GB Macs |
| **Nemotron 3.5 Bolt 74B** | 23.0 GB | High closed-book knowledge (strong EU history, FR/ES) and strict instruction following |
| **Kolibri 1.1 (`IQ2_XS`)** | 21.3 GB | Fast Apache-2.0 German & English assistant with strong web search & RAG; fits 32 GB RAM / 32 GB Macs |

## Benchmarks

### Decode speed (tokens per second — higher is faster)

| Model | RTX 4060 Ti (8 GB / 32 GB RAM) | RTX 4070 (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|
| **Inkling 2 Mini** | 9 tok/s | 81 tok/s | 92 tok/s | 145 tok/s | 27 tok/s |
| **Ornith 1.5 35B-A3B** | 39 tok/s | 113 tok/s | 162 tok/s | 370 tok/s | 62 tok/s |
| **Qwen Coder** | — | — | 74 tok/s | 183 tok/s | 10 tok/s |
| **Ministral 3 14B Instruct** | — | 54 tok/s | 35 tok/s | 101 tok/s | 28 tok/s |
| **Nemotron 3.5 Bolt 74B** | — | 61 tok/s | 72 tok/s | 214 tok/s | 25 tok/s |
| **Kolibri 1.1** | — | — | 77 tok/s | 152 tok/s | 40 tok/s |

*`—`: not measured on that test machine (exceeds its tested RAM/VRAM budget or not part of that run); `tona setup` checks your actual GPU and RAM automatically.*

### Prefill speed (4K prompt, tokens per second — higher is faster)

| Model | RTX 4060 Ti (8 GB / 32 GB RAM) | RTX 4070 (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|
| **Inkling 2 Mini** | 50 tok/s | 497 tok/s | 2,369 tok/s | 5,988 tok/s | 189 tok/s |
| **Ornith 1.5 35B-A3B** | 303 tok/s | 590 tok/s | 5,311 tok/s | 8,352 tok/s | 614 tok/s |
| **Qwen Coder** | — | — | 2,453 tok/s | 2,198 tok/s | 173 tok/s |
| **Ministral 3 14B Instruct** | — | 1,292 tok/s | 2,304 tok/s | 6,033 tok/s | 171 tok/s |
| **Nemotron 3.5 Bolt 74B** | — | 444 tok/s | 2,208 tok/s | 5,763 tok/s | 192 tok/s |
| **Kolibri 1.1** | — | — | 3,843 tok/s | 3,681 tok/s | 269 tok/s |

*4K prompt (~4,096 tokens; Kolibri 1.1 uses the recommended 21.3 GB `IQ2_XS` file across RX 9060 XT, RTX 4090, and Apple M1 Max). `—`: not measured on that test machine.*

### Coding quality (same 78 Exercism tasks + 32 tool-call checks, default settings)

| Model | Tool calls | Python (18) | JS (20) | TS (10) | Rust (10) | Go (10) | C# (10) | Answering style |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Inkling 2 Mini** | 32/32 | 16/18 | 13/20 | 9/10 | 9/10 | 8/10 | 9/10 | Thinking on (deeper, slower turns) |
| **Qwen Coder** | 32/32 | 13/18 | 12/20 | 7/10 | 0/10 | 5/10 | 10/10 | Direct answers (fast turns; skip Rust) |
| **Ornith 1.5 35B-A3B** | 32/32 | 5/18 | 8/20 | 7/10 | 5/10 | 2/10 | 8/10 | Direct answers (fastest; strong C#/TS, handles Rust) |

*Note: Qwen Coder and Ornith 1.5 were evaluated with thinking off (fast direct replies); Inkling 2 Mini uses native reasoning tokens by default.*

### Multilingual knowledge & web-search quality (same 440 paired DE/EN/FR/ES items, default settings)

| Model | Size | Overall (440) | Knowledge (240) | Math (80) | Web search (80) | Instruction (40) | DE / EN / FR / ES |
|---|---:|---:|---:|---:|---:|---:|---|
| **Ornith 1.5 35B-A3B** | 21.7 GB | **91.1 %** | **88.3 %** | 91.2 % | 98.8 % | 92.5 % | 91.8 / 92.7 / 88.2 / 91.8 % |
| **Inkling 2 Mini** | 11.9 GB | 88.0 % | 81.2 % | **92.5 %** | 98.8 % | **97.5 %** | 87.3 / 86.4 / 88.2 / 90.0 % |
| **Kolibri 1.1 (`Q4_K_M`)** | 45.5 GB | 88.0 % | 82.1 % | **92.5 %** | 98.8 % | 92.5 % | 89.1 / 90.0 / 85.5 / 87.3 % |
| **Nemotron 3.5 Bolt 74B** | 23.0 GB | 87.7 % | 84.2 % | **92.5 %** | 88.8 % | **97.5 %** | 83.6 / 88.2 / 89.1 / 90.0 % |
| **Kolibri 1.1 (`IQ2_XS`)** | 21.3 GB | 85.2 % | 77.5 % | **92.5 %** | 98.8 % | 90.0 % | 87.3 / 89.1 / 80.9 / 83.6 % |
| **Ministral 3 14B** | 8.2 GB | 83.2 % | 77.5 % | 91.2 % | **100.0 %** | 67.5 % | 82.7 / 84.5 / 81.8 / 83.6 % |

*Evaluated symmetrically with [`bench/quality/`](bench/quality/README.md) (`Global-MMLU`, `MGSM`, deterministic mock `web_search` calibration/QA/hallucination trap, and verifiable instruction following + language purity; full report in [2026-12-05-multilingual-quality-6models-9060xt.md](research/measurements/2026-12-05-multilingual-quality-6models-9060xt.md)). `Kolibri 1.1 IQ2_XS` stays within 2.7 pp of `Q4_K_M` (95 % CI `[−5.5, 0.0]` pp) while using 2.1× less memory and running 1.9× faster.*

Full methodology, prefill speeds, and individual run reports: [BENCHMARKS.md](BENCHMARKS.md).

## Documentation

- [How it works](docs/how-it-works.md) and [all features](docs/use/features.md)
- [The control centre](docs/use/client.md), [browser app](app/README.md), and [settings](docs/use/environment.md)
- [Install and build from source](docs/install.md), [development setup](docs/contribute/development.md)
- [Contributing](CONTRIBUTING.md), [security](SECURITY.md), [privacy](PRIVACY.md), [code signing policy](CODE_SIGNING_POLICY.md)
- [Full index](docs/README.md)

Tona sends your prompts nowhere. It downloads only the models you choose and, only if you switch it on, checks for updates ([PRIVACY.md](PRIVACY.md), [docs/use/update.md](docs/use/update.md)).

## Support

One maintainer. A first reply to issues and pull requests within 14 days, to security reports within 7. Only the latest release gets fixes.

## Licence

Tona is free and open source ([MIT](LICENSE)). No paid features, no accounts, no telemetry, no hosted service.

Third-party code: [docs/contribute/licenses.md](docs/contribute/licenses.md). Rules for code, dependencies, models and data: [docs/contribute/licence-policy.md](docs/contribute/licence-policy.md). Code signing: [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) (signed releases via hardware-backed YubiKey 5 PIV minisign, Apple Developer ID + notarization on macOS, and Azure Artifact Signing on Windows).
