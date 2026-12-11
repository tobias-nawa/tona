# Contributor architecture guide

Where code lives in Tona, which module boundaries the gates enforce, and which files to touch when extending each subsystem. Setup and daily commands: [development.md](development.md).

## Repository layout

| Directory | Language | Role | Entry point or spec |
|---|---|---|---|
| `engine/` | C++23, HIP, CUDA, Metal | Inference engine (`tona-server`, `tona-gen`, `tona-check`, `tona`) | [engine/layers.toml](../../engine/layers.toml) |
| `app/` | Go, ES modules, CSS | Local browser app (`tona-app`), daemon (`tona-agent`), embedded WebUI (`app/web/`) | [app/README.md](../../app/README.md) |
| `app/parse/` | Go with cgo (PDFium) | OS-sandboxed document parser (`tona-parse`) for PDF, Office, and archive files | `app/parse/cmd/tona-parse` |
| `installer/` | C++23 | Guided hardware detection, model selection, and service setup (`tona setup`) | `installer/CMakeLists.txt` |
| `mobile/` | Swift (iOS), Kotlin (Android) | Native companion apps synced with `tona-app` over LAN or HTTPS | [mobile/README.md](../../mobile/README.md) |
| `data/` | JSON, C++ headers | Model database (`data/modeldb/`), mini-model fixtures (`data/mini-models/`), shared API contract fixtures (`data/contracts/`) | [data/modeldb/README.md](../../data/modeldb/README.md) |
| `tools/` | Python | Code gates (`tools/gates/`), model fetcher (`get_model.py`), hardware checks, offer generator | [development.md](development.md#code-gates) |

## Runtime boundaries

Tona runs as separate local processes with explicit trust boundaries:

```mermaid
flowchart LR
  Web["WebUI (app/web/) and mobile/"] -->|"HTTP + SSE (X-Tona-App, session cookie)"| App["tona-app (app/)"]
  App -->|"OpenAI / Anthropic HTTP"| Engine["tona-server (engine/)"]
  App -->|"isolated stdin/stdout subprocess"| Parse["tona-parse (app/parse/)"]
  Agent["tona-agent (app/cmd/tona-agent)"] -->|"local store + engine HTTP"| Engine
```

- `tona-server` owns model loading, KV cache, GPU/CPU compute, and `/v1/chat/completions`, `/v1/messages`, and `/v1/audio/transcriptions`.
- `tona-app` owns workspace storage (chats, notes, documents, todos, sources, knowledge graph, schedules, backups), loopback/LAN auth, and tool execution. The browser never runs model tool calls directly.
- `tona-parse` runs untrusted binary parsers inside an OS sandbox with read-only access to originals and output size caps.
- `mobile/` talks only to the `tona-app` HTTP/SSE and `/api/sync` contract ([app-api.md](../architecture/app-api.md), [data-model.md](../architecture/data-model.md)).

## Layering and automated boundary enforcement

Architecture rules are enforced by automated tests and pre-commit hooks rather than review memory.

### Engine C++ layers (`engine/layers.toml`)

`tools/gates/layers.py` parses every `#include "..."` under `engine/` and checks it against [engine/layers.toml](../../engine/layers.toml).

| Layer | Allowed dependencies | Rule |
|---|---|---|
| `base/` | none | OS, environment, and IO utilities only |
| `gguf/` | `base/` | GGUF reader, quantization tables, tokenizer |
| `cpu/` | `base/`, `gguf/` | CPU expert kernels per ISA |
| `models/<arch>/` | `base/`, `gguf/`, `cpu/`, `models/`, `models/chat/`, `models/ref/` | One model architecture never includes another `models/*` directory |
| `core/` | `base/`, `gguf/`, `cpu/`, `models/`, `models/*` | `Backend` interface, registry, VRAM/RAM planners, speculative decoding |
| `backends/<name>/` | `base/`, `gguf/`, `cpu/`, `models/`, `models/*`, `core/` (plus `media/` for HIP) | A backend never includes `server/` or another backend |
| `backends/<name>/models/<arch>/` | above + its own `backends/<name>/` | Per-model GPU code stays isolated under `models/<arch>/` |
| `server/` | `base/` through `core/`, `context/`, `media/`, `watermark/` | Talks to backends only through `core/backend.h` |
| `apps/` | all layers + `backends` | Only layer that links generated backend registration |

`tools/gates/arch_isolation.py` rejects `ArchId` references inside kernel headers and blocks `switch (arch)` outside registration and factory files.

### Go app layers (`app/internal/layers_test.go`)

`TestInternalPackageLayers` in [app/internal/layers_test.go](../../app/internal/layers_test.go) parses Go imports across `app/internal/*` during `just test`.

| Tier | Packages | Forbidden imports |
|---|---|---|
| Foundation | `migrate`, `i18n`, `qr`, `charts`, `extract`, `parseclient`, `notify`, `enginectl`, `modelctl`, `websearch`, `engine` | `internal/server`, `internal/agent`, `internal/agentd`, `cmd/` |
| Domain stores | `chats`, `canvas`, `sources`, `notes`, `documents`, `todos`, `knowledge`, `index`, `schedule`, `batchjobs`, `backup`, `sync` | `internal/server`, `internal/agent`, `internal/agentd`, `cmd/` |
| Agent runtime | `agent`, `agentd` | `internal/server`, `cmd/` |
| HTTP transport | `server` | `cmd/` |

### Repository gates (`tools/gates/`)

- Size caps (`tools/gates/file_length.py`, `tools/gates/functions.py`, `tools/gates/dir_size.py`): files at most 500 lines, functions at most 80 lines, cyclomatic complexity at most 15, parameters at most 6, at most 60 files per directory in `engine/` and `installer/`.
- Model metadata sync ([tools/gates/modeldb_sync.py](../../tools/gates/modeldb_sync.py), [tools/gates/offer.py](../../tools/gates/offer.py)): checks IDs, revisions, SHA-256 pins, drafter links, architecture fields, license records, and task categories across `toolchain/models.toml`, `data/modeldb/models/*.json`, and `data/modeldb/offer.json`.
- WebUI CSP and localization (`app/web/web_test.go`, `app/web/i18n_audit_test.go`): blocks inline scripts/styles, `innerHTML` or `eval` sinks, remote asset URLs, and missing locale keys.

## Extension points

### Adding a GPU backend

Full interface contract and tier requirements: [docs/backends/README.md](../backends/README.md) and [docs/backends/blueprint.md](../backends/blueprint.md).

1. Create `engine/backends/<name>/` with `module.cmake`, `AGENTS.md` (hardware safety rules), `runtime/`, `kernels/`, and `models/<arch>/`.
2. Implement the `Backend` interface in `engine/core/backend.h`. Rely on default stubs for optional hooks instead of empty overrides.
3. Add a layer entry for `backends/<name>` and `backends/<name>/models/*` in [engine/layers.toml](../../engine/layers.toml).
4. Query VRAM, RAM, CU/SM count, and target name from device APIs; derive memory splits from continuous formulas rather than machine-specific constants ([development.md](development.md#formulas-over-hardware-magic-numbers-and-backend-layout)).
5. Register the backend in `engine/backends/auto_order.txt` and `engine/backends/module.cmake`.
6. Verify deterministic parity against the CPU oracle (`TONA_DETERMINISTIC=1` with `tona-check`) and record quiet 3-round decode and prefill measurements in `research/measurements/`.

### Adding a model architecture

Admission criteria and lifecycle rules: [add-a-model.md](add-a-model.md). Architecture details: [model-architectures.md](../architecture/model-architectures.md).

1. Add `data/modeldb/models/<id>.json` with primary sources, verified license, architecture metadata, and hardware fit.
2. Create `engine/models/<arch>/` containing `hparams`, GGUF tensor `binder`, FP32 CPU reference oracle, and unit tests.
3. Register the architecture in `engine/models/arch.h`, `engine/models/arch.cpp`, `engine/models/model_registry.cpp`, `engine/models/chat/`, `engine/models/ref/`, and `engine/backends/cpu/register.cpp`.
4. Implement per-model backend code under `engine/backends/<backend>/models/<arch>/`, keeping shared math and placement planners in `engine/core/` or `engine/models/<arch>/`.
5. Pin weights and optional drafters (40-char revision and 64-char SHA-256) in `toolchain/models.toml`, add the card to `data/modeldb/offer.json`, and regenerate C++ offer data with `python3 tools/gen_offer_data.py`.
6. Run `python3 tools/gates/modeldb_sync.py`, `python3 tools/gates/offer.py`, `just test`, and `just cross-check`.

### Adding a workspace domain or agent tool

1. Create the domain store under `app/internal/<domain>/` without importing `internal/server`, `internal/agent`, or `cmd/` (enforced by `app/internal/layers_test.go`).
2. Add JSON HTTP handlers under `app/internal/server/` guarded by loopback/session auth and `X-Tona-App: 1`.
3. If the domain syncs to mobile, add delta and outbox support in `app/internal/sync/` and document the schema in [data-model.md](../architecture/data-model.md) and [app-api.md](../architecture/app-api.md).
4. For LLM agent tools, register flat typed schemas in `app/internal/agent/` following `tools/agent_files/local-tool-design.md`, and run `just test-app-tools` against baseline models.
5. Run `GOMAXPROCS=2 scripts/go.sh -C app test -race -count=1 ./...` and `python3 tools/gates/go.py vet`.

### Adding a WebUI panel

`app/web/js/` uses zero-dependency ES modules embedded into `tona-app` by `app/web/embed.go`.

1. Add API methods in `app/web/js/api.js` (or a domain helper module re-exported from `api.js` using `app/web/js/api-http.js`).
2. Create a panel module under `app/web/js/<panel>.js` (at most 500 lines, functions at most 80 lines). Build all DOM nodes with `document.createElement` and `textContent`; never write `innerHTML`, inline styles, or inline handlers.
3. Add localized strings in `app/locales/` ([localization.md](localization.md)) and subscribe to `onLocaleChange` from `app/web/js/i18n.js` for live EN/DE updates.
4. Register the section on the shared router ([app/web/js/router.js](../../app/web/js/router.js)) inside [app/web/js/main.js](../../app/web/js/main.js) via `router.register("<section>", handler)`. Use `router.navigate({ section, id })` for cross-panel jumps and `router.emit("<domain>:changed")` / `router.on(...)` for refresh notifications instead of passing direct panel callbacks.
5. Add desktop (`1280x800`) and phone (`400x800`) coverage in `app/uitest/` and run `just test-ui`.

### Cross-platform contract testing (`data/contracts/`)

`tona-app` serves three clients: the embedded browser app (`app/web/`), iOS (`mobile/ios/`), and Android (`mobile/android/`). Shared API and sync payloads (pairing, session headers, SSE chunks, sync delta pulls, outbox pushes, fractional `sort_key` ordering, and error codes) follow the contracts in [app-api.md](../architecture/app-api.md) and [data-model.md](../architecture/data-model.md).

When changing any cross-client payload:

1. Update or add canonical JSON fixtures under `data/contracts/` so Go, Swift, and Kotlin tests verify identical wire shapes instead of independent hand-written mocks.
2. Update the server handler and contract test in `app/internal/server/` and `app/internal/sync/`.
3. Update the decoders and unit tests in `mobile/ios/Tests/` (`just test-mobile-ios`) and `mobile/android/` (`just test-mobile-android`), plus WebUI assertions in `app/uitest/`.
4. Keep backward compatibility for in-flight offline outbox operations or bump the sync schema version documented in [data-model.md](../architecture/data-model.md).
