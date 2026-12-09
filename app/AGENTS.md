# AGENTS.md: tona-app and tona-parse

Read the root [AGENTS.md](../AGENTS.md) and [app/README.md](README.md) first. Before editing UI, CSS, or HTML mockups,
follow the `app-design` skill (`tools/agent_files/app-design.md`) and [docs/app/design-guide.md](../docs/app/design-guide.md).
Before adding or translating UI strings under `app/locales/`, follow [docs/contribute/localization.md](../docs/contribute/localization.md).
Before editing agent prompts or tool schemas under `app/internal/agent/` or `app/internal/documents/query_plan.go`,
follow the `local-tool-design` skill (`tools/agent_files/local-tool-design.md`).

## Build and test

Always invoke the pinned Go toolchain via `scripts/go.sh` (never raw `go`) and cap parallelism with `GOMAXPROCS=2`:

```sh
just app                                                              # build work/build/app/tona-app
just parse                                                            # build work/build/app/tona-parse
GOMAXPROCS=2 scripts/go.sh -C app test -race -count=1 ./...           # Go unit + race tests (app)
GOMAXPROCS=2 scripts/go.sh -C app/parse test -race -count=1 ./...     # Go unit + race tests (parser sandbox)
python3 tools/gates/go.py vet                                         # cross-OS go vet (Linux/macOS/Windows)
just test-ui                                                          # Playwright browser suite (app/uitest/)
```

## Security and UI invariants

- **Strict CSP (`app/web/`):** Zero inline `<script>`, zero inline `style="..."`, zero `innerHTML`/`outerHTML`/
  `insertAdjacentHTML` sinks. Build DOM nodes with `document.createElement` and `textContent`.
- **Loopback auth & guards (`app/internal/server/guard.go`):** Keep `127.0.0.1:8667` loopback-only with strict `Host`,
  `Origin`, Fetch Metadata (`Sec-Fetch-Site`), and `HttpOnly` + `SameSite=Strict` session cookies. Token and chat files
  must stay `0600` inside `0700` directories.
- **Sandboxed parsing (`app/parse/`):** Untrusted PDF, Office, and archive parsing runs isolated inside `tona-parse`
  with OS sandboxing (`app/parse/internal/sandbox/`), size/ratio caps, and read-only access to user originals. Never
  interpolate untrusted filenames or text into shells, AppleScript, or PowerShell.
- **Tool schemas & prompts (`app/internal/agent/`):** Keep schemas flat, typed, and free of host-internal approval prose;
  verify changes symmetrically with `bench/agent/app_tools_eval.py`.
- **Visual verification:** Any visual change to `app/web/` requires inspecting desktop (`1280x800`), split/canvas,
  compact (`900x720`), and phone (`400x820`) screenshots and updating `docs/images/tona-app-chat.png` when UI changes.
