# The control center: `tona`

`tona` is one program for everything: the guided setup, the terminal control center (three pages, 80 x 24), non-interactive commands, coding agents, background server control, and updates. Everything a page does is also available as a command.

## Pages

| Page | Key | What it does |
|---|---|---|
| Start | `1` | one row per conversation (`writes` = decode rate, `reads in` = prefill rate), graphics and memory, last requests, hints; load phases; if the server is down, what `tona doctor` found, including the error the last start ended with (read from the server log; the row shows it short: without `Error:`, a path as `…/file`, at most two lines) and the choices, which stay on the screen at 80x24: the first starts the server on the configured port (`Start the server on port N`, after a failed start `Try again`), then `Read the log`. A row `Start on port M instead (changes tona.conf)` is listed only while another program holds the configured port (also after a failed start); it is never the first row, and under the list it says that M goes into `tona.conf`, that agents started with `tona claude` and the like follow, and that agents and tools on the old port must be pointed at M. With no model installed, the page offers the installer and `Download the recommendation`: a download that stopped half-way comes first (the row says how many GB are there), else the setup's pick for the main task if it fits this machine's memory, else the first model that fits. A background server whose pid file is left without a process (crash, kill, reboot) is named in the first rows ("The server ended without a stop"; the end time is not recorded). Keys: `s` starts the server, `l` the log (listed in the footer when the log has content; `Esc` closes it; `Esc` closes it; at 80x24 it shows the newest lines that fit). A message above the footer stays through keys that change nothing and ends after 10 seconds, with the next action, or on another page or row. The footer of a running Start page lists `x` stop and `l` log, the Settings footer `r` restart (local server) and, in the group `Access`, `v` key. The page for a window that is too small names `tona status`. The log is the file `server.log` in the state folder where the server runs as a background process (macOS, Windows, Linux without a systemd unit), else the journal of the unit |
| Models | `2` | available models with state (`active`, `installed`, `download`, `loading N%` for the target of a switch), `▸` marks the row under the cursor (also under `NO_COLOR`), filters `f` `t` `m` (`m` limits the list to models that fit this PC or Mac, by the same rule as the `needs N GB` in a row), `/` search, `s` sort, detail lines (pane from 110 columns). `Enter` switches (asks), `d` downloads, `x` removes (asks); with no match for a search no row key acts. Audio models (transcription, speaker labels) have no switch: the hint line says they are used by `tona transcribe` and the app; `d` and `x` work as for other models |
| Settings | `3` | three questions and a closed block: Room for Tona (My programs first, Balanced, Tona first; sets `use` and `priority` together and names the resulting memory and graphics memory limits; a pair set by `tona config set` that is none of the three shows the nearest answer and a line `custom: use <x>, priority <y>` until you pick one), what closing this window does (Ask, Keep Tona running, Stop Tona), and Connect other programs (the address, `/v1` for OpenAI-compatible programs, the API key masked until `v` shows it, and "Only programs with the key"). `Advanced` opens with Enter or Space: memory limit and graphics memory (automatic, or a number with `←→`; automatic is the value the room plan computes, any other number is a limit set by hand), longest chat (automatic shows the context the running server planned), thinking default, saved chats on disk, port, and keeping the graphics card awake; `z` sets memory, graphics memory and the context back to automatic after asking. `s` saves to `tona.conf`; when the change needs a restart, the control center restarts the server as soon as no request is running or queued (the line says `Saved. Tona restarts when idle` and then `Restarted.`), and a change still waiting when the window closes applies at the next start. `r` restarts by hand and asks first. A number field takes typed digits, Enter sets it and Esc drops it; a graphics memory above the card is refused. `q`, Esc, `w`, `1` and `2` ask first while changes are not saved (Enter saves and leaves, `d` leaves without saving). The keys `agents`, `oea` and `drafter` are not on the page; they stay available through `tona config set` and `tona.conf` as expert keys |

Keys: `Enter` main action, `↑↓` or `j k` move, `←→` change a value, `Space` on/off, `Esc` or `⌫` back, `Tab` between form
fields, `1`-`3` pages, `?` help, `q` close (asks whether the server stops too, unless saved under Settings), `w` switch
model. Below 80 x 24 only `q` works. `NO_COLOR` is honored. Tona never
switches the model by itself.

### Switching the model, restarts and updates

All three ask first and name the running conversations. A model switch writes the settings and **restarts the server**,
which cuts running conversations; the dialog shows the size of the new model and where it sits on this machine (graphics memory, experts in RAM, or too large). `Esc` while the new model loads switches back to the old model by another restart, so that model loads again; the Models page then says `<old model> is loading` until it is loaded. `tona use` switches live without a restart when only the model changes. The close dialog (`q`) names what the server holds (the graphics memory of its configuration and its main memory, or the one shared figure on a Mac) and, as a separate line, how much graphics memory is in use on the card in all, other programs included; the server frees only its own part. Updates (release installation only): `u`
shows size and notes, then installs and restarts when no conversation runs; `c` turns checks on or off (press twice); `R`
goes back (press twice). See [update.md](update.md).

## Coding agents

In a project directory:

```sh
tona claude [dir]       # Claude Code against the local server in dir (default: here); options go to claude, e.g. tona claude -r
tona opencode           # OpenCode (provider "tona" as inline config, your opencode.json stays untouched)
tona junie              # Junie (custom model profile in work/tona/junie-models)
tona pi                 # pi (provider "tona" in ~/.pi/agent/models.json; other entries stay)
tona start, tona stop   # server in the background (also tona restart)
```

`tona` is in `~/.local/bin` after a release installation; in a checkout it is `work/build/engine/tona` (`just build`,
linked by `tona setup`, or `ln -sfn "$PWD/work/build/engine/tona" ~/.local/bin/tona`; `just tona` runs it).

If no server runs, the agent commands start it and wait for the load (about 20 s), and on exit ask whether to stop it (it
holds the loaded model in GPU memory and RAM until you run `tona stop`). Each agent keeps its tools, MCP servers and skills.
Claude Code compacts from 128K (`TONA_COMPACT`) and starts with `acceptEdits` (`TONA_MODE`); `TONA_TOOLS=lean` gives a
faster first answer ([environment.md](environment.md#the-tona-command)). Claude Code's claude.ai connectors do not load
against a local server; local MCP servers do. Port: `TONA_PORT=9000 tona`. The key comes from `TONA_API_KEY_FILE`
(default `~/.config/tona/api-key`). A missing agent is an error (`tona: claude is not installed`, exit 1). `tona <agent> --help` prints the usage without starting the server. A first argument that looks like a path (starts with `/` plus another separator, `~` or `.`, has a separator inside, or starts with a drive letter) and is no folder is a usage error before anything starts: `tona pi: no such folder: <path>`, or `<path> is a file, give the project folder` (exit 2). Words that are no paths (a prompt, `/init`, an option) go to the agent as they are. Every subcommand answers `tona <command> --help` and `-h` with its own short usage (arguments, options, an example) and exit 0, and does nothing else; an option or argument the command does not take prints one error line and that usage (exit 2).

## Commands without a screen

Plain text without a terminal, `--json` for data. `tona` without a terminal prints `tona status`. Interactive commands print a one-line notice to `stderr` when cached `state.json` holds a newer release (suppressed with `--json`, `completions`, `update`, or non-TTY `stderr`).

| Command | What it does |
|---|---|
| `tona app [--browser] [--no-open] [url] [options]` | open the local chat and notes app (`tona-app`) in a native OS WebView window by default, falling back to the browser when no graphical WebView runtime is available (`--browser` opens in the web browser; `--no-open` starts headless; `url` prints the sign-in link at any time, and `--print-url` prints it at start also when no terminal is attached, such as under a service or in a script; [app/README.md](../../app/README.md)) |
| `tona backup create\|verify\|restore [options]` | create, verify, or restore an encrypted or zip workspace backup (`tona-app backup`); restore refuses while tona-app runs, use Settings > Backup in the app |
| `tona status [--json]` | server state, model (name with the id in parentheses, `model.name` and `model.id` in `--json`), conversations, decode rate, memory (installed RAM and graphics memory as the size on the box, as in `tona setup`); when nothing answers and the server log ends in an error (the rule of the down page and `tona doctor`), `Server: start failed` with the reason, and `server.state` `failed` with `server.error` in `--json`; exit code 3 |
| `tona api [--show-key] [--json]` | OpenAI and Anthropic endpoints, active model (name with id), API key file, masked API key (`--show-key` reveals it), and agent quick-start |
| `tona models get <model> [--yes] [--json]` | download one model (and its drafter) without a screen: shows size and license, asks (`--yes` skips the question; without a terminal and without `--yes` nothing is fetched, exit 4) |
| `tona models rm <model> [--yes]` | remove one model from the disk, as `x` on the Models page: asks with the size it frees (`--yes` skips the question; without a terminal and without `--yes` nothing is removed, exit 4); the loaded model is refused (exit 1); a model that is not on the disk says so (exit 0) |
| `tona licence [model]` | Tona (MIT) and installed third-party licenses (`tona-LICENSES.txt`); with `<model>`, that model's license name, link, condition, and downloaded license text (`TONA-LICENCE.txt`) |
| `tona accept <model>` | the use policy of a model in full, with the license and the known limitations; asks, then records the acceptance. The control center asks the same in its download dialog. Neither the download nor a start of the server goes ahead before the current text is accepted. When the model's files are not there, start, restart, the control center and the agents say `<model>: the model files are missing (<folder>). Run tona setup, or choose another model with tona use <id>.` before any policy question, because the acceptance record is stored in the model folder |
| `tona models [--task ID] [--json]` | the offer, one row per model as `name (id)`, the size in decimal GB with one decimal (the drafter included, as the download), and its state: `loaded`, `installed`, `to_download`, `coming` (a task without a model is one `coming` row, exit 0; `--json` has `status` and `coming_note`); a model that does not fit this machine adds `too large (needs N GB)` to its state, and the json has `fits` and `partial_bytes` (bytes of a download that stopped half-way, 0 when none) |
| `tona use <model> [--yes] [--no-restart]` | `<model>` is an id, a display name, an older short name or the start of an id, the same names as `tona setup --models`; switch the active model live via `POST /admin/switch` and persist it in settings; falls back to restart when context or agents change or live switch is unavailable (with running conversations it asks or needs `--yes`); after a restart it prints what `tona start` prints (`started on port N`, `the model is loading`, or why the server did not start, exit 1) |
| `tona config get <key>`, `set <key> <value>`, `list` | the settings table; values are checked. `config get model` prints the active model as name with id; the model is read-only here (`tona use` changes it) |
| `tona config set port <n>` | saves the port; a running server keeps its old port until `tona restart`, and the command says so. `tona status`, `tona doctor` and `tona` find that server on the old port until then; after `r` on the Settings page the center opens again on the new port |
| `tona config set agents <1-4>`, `set context <auto\|32K\|64K\|128K\|256K>` | restart the server like `use` (`--yes`, `--no-restart`) and report the start like `tona start` |
| `tona doctor [--json]` | one line per check, `ok` or `warn` with the fix: programs, toolchain, model files, expert profile, key, port, service, last start (the error the server log ends with), RAM and VRAM limits (an unset limit reads `no limit set`; a limit above the free graphics memory, agents above the backend's maximum, a fixed context the RAM limit cannot hold, and out-of-range numbers of a hand-edited settings file are warnings; an unreadable model file is named `unreadable`) |
| `tona detect [--model FILE] [--first N] [--json] <file\|->...` | check whether a text carries the Tona mark and print score, token count, false-positive rate, and verdict ([text-mark.md](text-mark.md)) |
| `tona transcribe <file\|-> [--model ID] [--language CODE] [--format text\|json\|verbose_json\|srt\|vtt] [--diarize] [--max-speakers N] [--out FILE]` | send an audio file to `POST /v1/audio/transcriptions` on the local server and print or save the transcript (an unknown option is named before a missing value; a `--model` that is not installed lists the installed speech models; a `--language` outside the model's language list is refused, and a model without a recorded list gets a notice that the language may be ignored; built-in WAV, MP3, FLAC, OGG Vorbis, OGG Opus, AIFF, CAF, and ALAC in M4A on all platforms, plus native AAC (M4A/AAC/MP4) on macOS and Windows, see [media formats](media-formats.md); `--diarize` adds speaker labels: `text` prints one `[SPEAKER_00] ...` line per turn, `json` gains a `segments` list with `speaker`, `start`, `end`, `text`, and `srt`, `vtt`, `verbose_json` carry the speaker per segment; a recording that changes its language is decoded part by part, and a part that still gives no text is named on stderr as `tona transcribe: note: no text came back for 3.2 s of speech at 8.8 s`, in a `notes` list of `verbose_json`, and in an `X-Tona-Note` response header) |
| `tona ocr <file> [--format markdown\|text\|json] [--language CODE] [--out FILE] [--url URL]` | read an image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`) or PDF (rendered page by page with the bundled PDFium in `tona-parse`) with the document reader of the local server: each page goes to `POST /v1/ocr` and comes back as Markdown (`markdown`, pages separated by `---`), plain text (`text`, tables as tab-separated rows, page headers, footers, and page numbers left out), or JSON (`json`: per page `markdown`, `text`, `width`, `height`, and `blocks` with type, position, rotation, and content in reading order). A table that continues at the top of the next page joins the table before it when the column count and width match (a repeated header row is dropped once), in every format, as in `tona-app`; the Markdown of the two pages is then built again from their blocks with the rules of the server. `--language` is an optional hint such as `de`. Without the reader (`tona setup`, **Read scanned documents**) the server answers with that instruction and the command exits 1. The old `--format doclang` and `--model` are gone |
| `tona cache clear\|status [--json]` | inspect or clear everything stored about conversations: Lookback's session summaries and the prompt cache files of all models, with sizes |
| `tona memory [list\|on\|off\|add\|delete\|sure\|adopt] [--all] [--json]` | project memory of the folder you are in (on by default): list, switch on or off (`--all`: every project), add, delete, mark sure, adopt the entries of a renamed folder ([project memory](project-memory.md)) |
| `tona log [-n LINES]` | the last lines of the server log (default 40, up to 5000; a log file is read from its last 64 KiB): the file `server.log` where the server runs as a background process, else the journal of the unit. The same source as the log view (`l`) of the control center; exit 1 and a note when there are no lines yet |
| `tona claude\|opencode\|junie\|pi [dir] [options]` | an agent in `dir`; the exit code is the agent's |
| `tona start`, `tona stop`, `tona restart` | the server in the background (checkout: `just`; release: unit `tona-server`, on macOS a background process). A release start and restart watch for at most 4 seconds: `started on port N` when the model is loaded, `started on port N; the model is loading (progress: tona status, log: ...)` when the server answers or its process still runs, and `the server did not start` with the last error line of the log, the log location and exit code 1 when the server ends or reports a load error first |
| `tona autostart on\|off\|status` | release: start the server at every login or not (Linux: unit enabled; macOS: LaunchAgent); off by default, `on` starts nothing before the next login, `off` leaves a running server alone |
| `tona setup [options]` | the guided setup again; every option of [installer.md](installer.md#commands-without-a-screen) works here (`--yes`, `--models`, `--print`, `--json`, `--dry-run`) |
| `tona update [--check] [--yes] [--rollback] [--again]` | the update of key `u` without the screen: check (`--check` reports an available release without installing), show version and size, ask, install, restart; goes back by itself when the new version does not start; `--again` takes a rolled-back release on purpose ([update.md](update.md)) |
| `tona uninstall [--yes] [--models]` | stop the server and the `tona app` and `tona-agent` programs of this installation, turn autostart off, remove the unit or LaunchAgent, the `tona` link, the settings and the API key, and the install directory after one question (the summary names both); the models after a second one: in the install folder everything there, in a folder of your own only the model folders Tona downloaded (`<models dir>/<model id>`, with its verification marks); other files and the sources of `--model-from` links stay, and the folder goes only when it is empty |
| `tona completions bash\|zsh\|fish\|powershell` | print shell tab-completion script to stdout |
| `tona --version` | version, platform, backend |

| Exit code | Meaning |
|---|---|
| 0 | ok |
| 1 | the action failed (message on stderr) |
| 2 | unknown command, option, key or value |
| 3 | `status`, `ocr`, `transcribe`: nothing listens on the port (connection refused) |
| 4 | `use`, `models get`, `models rm`, `config set agents\|context`, `update`, `uninstall`: a question and neither `--yes` nor a terminal or "yes" to answer it |
| 5 | `doctor`: at least one check is `warn` |

A server that accepts the connection and does not answer yet is busy (computing or loading a model), not stopped. `tona status` waits up to 10 s for it, then prints state `busy`; the agent launchers wait up to 30 s and never start a second server beside it; `tona ocr` and `tona transcribe` end with exit code 1 and say so.

## Shell completions

Enable tab completion for commands and options:

```sh
# bash (~/.bashrc)
eval "$(tona completions bash)"

# zsh (~/.zshrc)
eval "$(tona completions zsh)"

# fish
tona completions fish > ~/.config/fish/completions/tona.fish
```

PowerShell (`$PROFILE`):

```powershell
tona completions powershell | Out-String | Invoke-Expression
```

## Where things are

- Settings: `work/tona.conf` (checkout) or `~/.config/tona/tona.conf` (release; on Windows `%LOCALAPPDATA%\tona\config`, and `XDG_CONFIG_HOME` is not read). The same folder holds the API key and the sign-in tokens of tona-app and tona-agent, and `tona uninstall` removes it whole. `tona start` reads this file so every setting stays in one place. `TONA_USE` and `TONA_CLOSE` control client behavior; `TONA_PRIORITY` controls how much memory Tona keeps free for your other apps and how quickly idle conversations park to free memory ([environment.md](environment.md#tools)).
- Machine-readable downloads: `tona models get <model> --json` streams one JSON object per line (`licence`, `progress`, then `done`, `error`, `stopped`, or `needs_confirm`; an already-installed model returns `done` with `already_installed`). Ctrl+C or SIGTERM ends a download at the next chunk and prints one line (`stopped` in JSON); the part already downloaded stays and the same command continues it. `tona setup` does the same on Ctrl+C.

Source code lives in `engine/client/`; see [development.md](../contribute/development.md) to build and test it.
