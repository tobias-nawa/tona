# Tona

Your local AI Assistant for the Desktop PC.

No single local model fits every task and every machine. Pick what you do — coding with agents, research, or multilingual knowledge — and Tona recommends models that fit your exact GPU VRAM and system RAM continuously, spreading large MoE models across VRAM, RAM, and SSD so they run fast from 8 GB / 12 GB desktop GPUs and 16 GB+ Macs up to flagship workstations.

![tona, the control centre](docs/images/tona-start.png)

## Install

Linux (AMD Radeon & NVIDIA GeForce — auto-detects your GPU):

```sh
curl -fL -o tona https://github.com/tobias-nawa/tona/releases/latest/download/linux-x86_64-tona && chmod +x tona && ./tona
```

macOS (Apple Silicon, 16 GB+ unified memory):

```sh
curl -fL -o tona https://github.com/tobias-nawa/tona/releases/latest/download/macos-arm64-tona && chmod +x tona && ./tona
```

Windows (NVIDIA RTX 30 / 40 / 50 series):

```powershell
Invoke-WebRequest https://github.com/tobias-nawa/tona/releases/latest/download/windows-x86_64-cuda-tona.exe -OutFile tona.exe; .\tona.exe
```

`tona` asks what you want to do, picks models that fit your machine, verifies release signatures before installing, and downloads only the models you choose. Every platform, update, uninstall, and building from source: [docs/install.md](docs/install.md). Setup details: [docs/use/installer.md](docs/use/installer.md).

## Hardware

Tona ships native GPU backends for **AMD HIP**, **NVIDIA CUDA**, and **Apple Metal**, sized continuously to your VRAM and RAM (no fixed hardware buckets):

| Platform | GPU backend | Minimum memory | Notes |
|---|---|---|---|
| Linux (AMD Radeon RX 9060 XT / 9070 / R9700) | HIP (`gfx1200` / `gfx1201`) | 8–16 GB VRAM + 16 GB+ RAM | [Reference platform](docs/backends/reference-platform.md) |
| Linux & Windows (NVIDIA RTX 30 / 40 / 50 series) | CUDA (`sm_80` / `sm_89` / `sm_120`) | 8–24 GB VRAM + 16 GB+ RAM | [Linux](docs/install.md#linux-nvidia), [Windows](docs/use/windows.md) |
| macOS (Apple Silicon M1–M5) | Metal | 16 GB+ unified memory | [macOS guide](docs/use/macos.md) |

Other hardware: tell your coding agent "optimize Tona for my hardware" ([docs/contribute/optimize-for-your-hardware.md](docs/contribute/optimize-for-your-hardware.md)).

![The setup recommends one model per task](docs/images/installer-models.png)

## Use

| Command | Does |
|---|---|
| `tona` | control centre; starts the guided setup when nothing is installed yet |
| `tona setup` | run the guided setup again (tasks, languages, models, options) |
| `tona start` / `stop` / `restart` | start, stop, or restart the local server |
| `tona status`, `api`, `models`, `models get`, `use`, `config`, `licence`, `accept`, `doctor` | status, API endpoints & key, model downloads, model switch, settings, licences, checks |
| `tona claude` / `opencode` / `junie` / `pi` | launch a coding agent against the local server in the current folder |
| `tona update` | check for a new release, install it, restart, or roll back |
| `tona autostart on` / `off` / `status` | start the server at login |
| `tona uninstall` | remove Tona (keeps downloaded models unless you ask to remove them) |
| `tona --version` | version, platform, backend |

Tona serves both the OpenAI and Anthropic APIs on `http://127.0.0.1:8662` (run `tona api` for endpoints and the masked key, or `tona api --show-key` to reveal it). For local chat and Markdown notes, run `tona-app` ([app/README.md](app/README.md)):

![tona-app, local chat and notes](docs/images/tona-app-chat.png)

## Models

Six launch models, all running across AMD HIP, NVIDIA CUDA, and Apple Metal:

| Model | Size | Best for | Coding (6 langs, 78 tasks) | Measured decode (tok/s) |
|---|---|---|---|---|
| **Inkling 2 Mini** (`IQ3_S` + DSpark) | 11.9 GB | #1 coding & tool calls; runs from 8 GB VRAM via MoE offload | **82.1 %** (64/78), 32/32 tools | 43 / 60 / 69 (8 / 12 / 16 GB HIP), 145 (RTX 4090) |
| **Ornith 1.5 35B-A3B** (`Q4_K_M` + MTP) | 21.7 GB | Fastest coding & agent turns; runs from 8 GB VRAM | **44.9 %** (35/78), 32/32 tools | 147 (RX 9060 XT), 39 (RTX 4060 Ti 8 GB), 113 (RTX 4070 12 GB), 370 (RTX 4090), 42.5 (M1 Max) |
| **Coder** (`Qwen3.8-Flash-Next IQ1_M` + MTP) | 62.5 GB | Strongest C# (10/10) & large-repo coding (64 GB RAM) | **60.3 %** (47/78), 32/32 tools | 74 (RX 9060 XT), 183 (RTX 4090) |
| **Ministral 3 14B Instruct** (`Q4_K_M`) | 8.2 GB | Compact multilingual knowledge (EN, FR, ES, DE+); 100 % in 12 GB VRAM & 16 GB Macs | — | 31 (RX 9060 XT), 54 (RTX 4070 12 GB), 101 (RTX 4090), 15 (M1 Max) |
| **Nemotron 3.5 Bolt 74B-A9B** (+ LiLiCorr) | 23.0 GB | Deep English knowledge, research & browsing (256K ctx) | — | 40 (RX 9060 XT), 214 (RTX 4090), 22 (M1 Max) |
| **Kolibri 1.1** (`Q4_K_M`) | 45.5 GB | German & English reasoning and RAG (262K ctx, 64 GB RAM/Mac) | — | 73 (RTX 4090 512p) / 32 (4K) |

Numbers come from tracked measurement runs ([BENCHMARKS.md](BENCHMARKS.md), [7×3 coding matrix](research/measurements/2026-12-03-coding-matrix-coder-ornith-inkling.md), [Inkling 8/12/16 GB offload](research/measurements/2026-12-03-inkling-offload-hip.md), [RTX 4060 Ti 8 GB](research/measurements/2026-12-03-cuda-rtx4060ti-8gb.md), [RTX 4070 12 GB](research/measurements/2026-12-03-cuda-rtx4070-12gb-suite.md), [RTX 4090 24 GB](research/measurements/2026-12-02-v1-rtx4090-suite.md), [Apple M1 Max 32 GB](research/measurements/2026-12-03-metal-m1max-v1-suite.md), and Ministral 3 14B on [HIP](research/measurements/2026-12-03-ministral3-hip.md), [CUDA](research/measurements/2026-12-03-ministral3-cuda-rtx4090.md), and [Metal](research/measurements/2026-12-03-ministral3-metal.md)). Models are downloaded from Hugging Face under their own licences.

## Documentation

- [How it works](docs/how-it-works.md) and [all features](docs/use/features.md)
- [The control centre](docs/use/client.md), [browser app](app/README.md), and [settings](docs/use/environment.md)
- [Install and build from source](docs/install.md), [development setup](docs/contribute/development.md)
- [Contributing](CONTRIBUTING.md), [security](SECURITY.md)
- [Full index](docs/README.md)

Tona sends your prompts nowhere. It downloads only the models you choose and, only if you switch it on, checks for updates ([docs/use/update.md](docs/use/update.md)).

## Support

One maintainer. A first reply to issues and pull requests within 14 days, to security reports within 7. Only the latest release gets fixes.

## Licence

Tona is free and open source ([MIT](LICENSE)). No paid features, no accounts, no telemetry, no hosted service.

Third-party code: [docs/contribute/licenses.md](docs/contribute/licenses.md). Rules for code, dependencies, models and data: [docs/contribute/licence-policy.md](docs/contribute/licence-policy.md).
