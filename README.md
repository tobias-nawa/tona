# Tona

Your local AI for any task.

No home PC runs one model that does everything. Pick a task — coding, research and knowledge — and Tona suggests models built for it and for your hardware. It spreads each model across VRAM, RAM and SSD, so large models run fast on a normal PC.

![tona, the control centre](docs/images/tona-start.png)

## Install

Linux (AMD RX 9060 XT):

```sh
curl -fL -o tona https://github.com/tobias-nawa/tona/releases/latest/download/linux-x86_64-gfx1200-tona && chmod +x tona && ./tona
```

Linux (NVIDIA RTX 30 / 40 / 50 series):

```sh
curl -fL -o tona https://github.com/tobias-nawa/tona/releases/latest/download/linux-x86_64-cuda-tona && chmod +x tona && ./tona
```

macOS:

```sh
curl -fL -o tona https://github.com/tobias-nawa/tona/releases/latest/download/macos-arm64-tona && chmod +x tona && ./tona
```

Windows:

```powershell
Invoke-WebRequest https://github.com/tobias-nawa/tona/releases/latest/download/windows-x86_64-cuda-tona.exe -OutFile tona.exe; .\tona.exe
```

`tona` asks what you want to do, recommends one model per task and downloads it. It checks the signature of the
release before it installs anything. Every platform, update, uninstall and building from source: [docs/install.md](docs/install.md). Setup details: [docs/use/installer.md](docs/use/installer.md).

## Hardware

| Platform | Status |
|---|---|
| Linux (AMD RX 9060 XT) | supported ([numbers](docs/backends/reference-platform.md)) |
| Linux (NVIDIA RTX 30 / 40 / 50 series) | experimental ([docs/install.md](docs/install.md#linux-nvidia)) |
| macOS (Apple silicon) | experimental ([docs/use/macos.md](docs/use/macos.md)) |
| Windows 11 (NVIDIA RTX 30 / 40 / 50 series) | experimental ([docs/use/windows.md](docs/use/windows.md)) |
| Other GPUs, CPU only | not supported |

Other hardware: tell your coding agent "optimize Tona for my hardware"
([docs/contribute/optimize-for-your-hardware.md](docs/contribute/optimize-for-your-hardware.md)).

![The setup recommends one model per task](docs/images/installer-models.png)

## Use

| Command | Does |
|---|---|
| `tona` | control centre; the guided setup when nothing is installed yet |
| `tona setup` | the guided setup again: models, tasks, room |
| `tona start` / `stop` / `restart` | server on, off, stop then start |
| `tona status`, `api`, `models`, `models get`, `use`, `config`, `licence`, `accept`, `doctor` | server, API endpoints & key, model offer/download, switch model, settings, licences, checks |
| `tona claude` / `opencode` / `junie` / `pi` | a coding agent against the local server, in this folder |
| `tona update` | check for a new release, install it, restart, roll back |
| `tona autostart on` / `off` / `status` | start the server at login |
| `tona uninstall` | remove Tona; the models stay unless you say so |
| `tona --version` | version, platform, backend |

Tona speaks the OpenAI and the Anthropic API on `http://127.0.0.1:8662`, so other tools work with it too (run `tona api` for endpoints and the masked API key, or `tona api --show-key` to reveal it). For direct chat and local Markdown notes, run `tona-app` ([app/README.md](app/README.md)):

![tona-app, local chat and notes](docs/images/tona-app-chat.png)

## Models

| Model | For | Decode, 2K / 64K context |
|---|---|---|
| Coder (Qwen3.8-Flash-Next, IQ1_M) | coding with agents | 71 / 74 tok/s |
| Ornith 1.5 35B-A3B (Q4_K_M) | coding, Rust, images | 114 / 65 tok/s |
| Nemotron 3.5 Bolt 74B-A9B (2-bit, no drafter) | knowledge and research | 40 / 36 tok/s |

Measured on the reference PC ([BENCHMARKS.md](BENCHMARKS.md)). Models come from Hugging Face and keep their own
licences. **In development:** browser app and document parser ([app/README.md](app/README.md)). **Coming:** speech to
text (dictation and local audio files).

## Documentation

- [How it works](docs/how-it-works.md) and [all features](docs/use/features.md)
- [The control centre](docs/use/client.md), [browser app](app/README.md), and [settings](docs/use/environment.md)
- [Install and build from source](docs/install.md), [development setup](docs/contribute/development.md)
- [Contributing](CONTRIBUTING.md), [security](SECURITY.md)
- [Full index](docs/README.md)

Tona sends your prompts nowhere. It downloads the models you choose and, only if you switch it on, checks for updates
([docs/use/update.md](docs/use/update.md)).

## Support

One maintainer. A first reply to issues and pull requests within 14 days, to security reports within 7. Only the
latest release gets fixes.

## Licence

Tona is free and open source ([MIT](LICENSE)). No paid features, no accounts, no telemetry, no hosted service.

Third-party code: [docs/contribute/licenses.md](docs/contribute/licenses.md). Rules for code, dependencies, models and data:
[docs/contribute/licence-policy.md](docs/contribute/licence-policy.md).
