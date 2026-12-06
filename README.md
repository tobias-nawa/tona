# Tona

Your local AI Assistant for the Desktop PC.

No single local model fits every task and every machine. Pick what you do — coding with agents, research, or multilingual knowledge — and Tona recommends models that fit your exact GPU memory and system RAM continuously, spreading large models across GPU memory, system RAM, and SSD so they run fast from 8 GB / 12 GB desktop GPUs and 16 GB+ Macs up to flagship workstations.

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
Invoke-WebRequest https://github.com/tobias-nawa/tona/releases/latest/download/windows-x86_64-tona.exe -OutFile tona.exe; .\tona.exe
```

`tona` asks what you want to do, picks models that fit your machine, verifies release signatures before installing, and downloads only the models you choose. Every platform, update, uninstall, and building from source: [docs/install.md](docs/install.md). Setup details: [docs/use/installer.md](docs/use/installer.md).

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
| `tona --version` | version, platform, backend |

Tona serves both the OpenAI and Anthropic APIs on `http://127.0.0.1:8662` (run `tona api` for endpoints and the masked key, or `tona api --show-key` to reveal it). For local chat and Markdown notes, run `tona app` ([app/README.md](app/README.md)):

![tona-app, local chat and notes](docs/images/tona-app-chat.png)

## Models

Six launch models, all running across AMD HIP, NVIDIA CUDA, and Apple Metal. Models are downloaded from Hugging Face under their own licences.

| Model | Size | Best for |
|---|---|---|
| **Inkling 2 Mini** | 11.9 GB | Best overall coding and agent tool calls; runs from 8 GB VRAM |
| **Ornith 1.5 35B-A3B** | 21.7 GB | Fastest coding and quick agent turns; runs from 8 GB VRAM |
| **Qwen Coder** | 62.5 GB | Large coding model for 64 GB RAM PCs; strong in C#, Python, and JavaScript; fast direct answers on 16–24 GB GPUs |
| **Ministral 3 14B Instruct** | 8.2 GB | Compact multilingual assistant (EN, FR, ES, DE+); fits in 12 GB VRAM & 16 GB Macs |
| **Nemotron 3.5 Bolt 74B** | 23.0 GB | Deep English knowledge, research, and long documents |
| **Kolibri 1.1** | 45.5 GB | German and English reasoning and RAG (64 GB RAM / Mac) |

## Benchmarks

### Decode speed (tokens per second — higher is faster)

| Model | RTX 4060 Ti (8 GB / 32 GB RAM) | RTX 4070 (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|
| **Inkling 2 Mini** | 9 tok/s | 81 tok/s | 69 tok/s | 145 tok/s | 25 tok/s |
| **Ornith 1.5 35B-A3B** | 39 tok/s | 113 tok/s | 147 tok/s | 370 tok/s | 43 tok/s |
| **Qwen Coder** | — | — | 74 tok/s | 183 tok/s | 10 tok/s |
| **Ministral 3 14B Instruct** | — | 54 tok/s | 31 tok/s | 101 tok/s | 15 tok/s |
| **Nemotron 3.5 Bolt 74B** | — | 61 tok/s | 40 tok/s | 214 tok/s | 22 tok/s |
| **Kolibri 1.1** | — | — | 72 tok/s | 73 tok/s | — |

*`—`: not measured on that test machine (exceeds its tested RAM/VRAM budget or not part of that run); `tona setup` checks your actual GPU and RAM automatically.*

### Prefill speed (4K prompt, tokens per second — higher is faster)

| Model | RTX 4060 Ti (8 GB / 32 GB RAM) | RTX 4070 (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|
| **Inkling 2 Mini** | 50 tok/s | 497 tok/s | 2,088 tok/s | 3,712 tok/s | 158 tok/s |
| **Ornith 1.5 35B-A3B** | 303 tok/s | 590 tok/s | 5,311 tok/s | 8,352 tok/s | 491 tok/s |
| **Qwen Coder** | — | — | 2,428 tok/s | 2,198 tok/s | 173 tok/s |
| **Ministral 3 14B Instruct** | — | 1,292 tok/s | 2,915 tok/s | 2,651 tok/s | 124 tok/s |
| **Nemotron 3.5 Bolt 74B** | — | 444 tok/s | 1,929 tok/s | 4,271 tok/s | 171 tok/s |
| **Kolibri 1.1** | — | — | 2,871 tok/s | 77 tok/s | — |

*4K prompt (~4,096 tokens; Kolibri 1.1 row is Q4_K_M 45.5 GB — the compact 21.3 GB IQ2_XS file reaches 3,843 tok/s prefill and 75 tok/s decode on RX 9060 XT). `—`: not measured on that test machine.*

### Coding quality (same 78 Exercism tasks + 32 tool-call checks, default settings)

| Model | Tool calls | Python (18) | JS (20) | TS (10) | Rust (10) | Go (10) | C# (10) | Answering style |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Inkling 2 Mini** | 32/32 | 16/18 | 13/20 | 9/10 | 9/10 | 8/10 | 9/10 | Thinking on (deeper, slower turns) |
| **Qwen Coder** | 32/32 | 13/18 | 12/20 | 7/10 | 0/10 | 5/10 | 10/10 | Direct answers (fast turns; skip Rust) |
| **Ornith 1.5 35B-A3B** | 32/32 | 5/18 | 8/20 | 7/10 | 5/10 | 2/10 | 8/10 | Direct answers (fastest; strong C#/TS, handles Rust) |

*Note: Qwen Coder and Ornith 1.5 were evaluated with thinking off (fast direct replies); Inkling 2 Mini uses native reasoning tokens by default.*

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

Third-party code: [docs/contribute/licenses.md](docs/contribute/licenses.md). Rules for code, dependencies, models and data: [docs/contribute/licence-policy.md](docs/contribute/licence-policy.md). Code signing: [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) (signed releases via offline minisign, Apple Developer ID + notarization on macOS, and Azure Artifact Signing on Windows).
