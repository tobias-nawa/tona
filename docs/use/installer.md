# Setup (`tona setup`)

`tona` starts the guided setup when nothing is installed yet; `tona setup` runs it again. On Linux, `install.sh` downloads `tona` into a temporary directory, detects AMD or NVIDIA GPUs, installs the matching signed backend automatically, and cleans up on exit. Setup detects your hardware, recommends models that fit your GPU memory and RAM with estimated speeds, and downloads and verifies only what you choose. Two pre-filled steps (**Languages & Coding**, **Recommended**) show all supported models directly with options (`o`) one keypress away. Every step also works from the command line. Install guide: [docs/install.md](../install.md), [README](../../README.md#install).

## The two steps

When your hardware is ready, setup opens directly on step 1 with a one-line hardware summary at the top (the hardware screen appears automatically only if a driver, memory, disk or port check needs attention; its Memory and Free disk rows say `low` when the preflight line under them has a cross):

| Step | What it asks | Pre-filled |
|---|---|---|
| 1. Languages & Coding | spoken languages (`English`, `Deutsch`, `Français`, `Español`, `Italiano`, plus `+ More` for global languages), optional coding languages (`Python`, `JS / TS`, `Rust`, `Go`, `C#`, `None`; only languages with a Tona coding test) and the optional `Knowledge` row (general questions and research) | English plus OS locale; coding on with the one recommended model and no language ticked (`None` turns coding off), Knowledge off |
| 2. Recommended | one table per chosen task (coding on a first run, knowledge when ticked on the first page or named) one for audio to text, and one for reading scanned documents (ticked from the start on a first run and on a configuration that never offered it), each with the models that fit the machine: tick, name, `Recommended`, download size, speed; a model that two chosen tables offer has one tick and says "also in Knowledge" or "also in Coding"; speaker labels as a row under the audio table, ticked from the start together with the recommended audio model; the focused model's maker, license and Tona test result per language below | for each chosen language the model with the best score |

![Guided two-step setup](../images/installer-setup.png)

![Setup model recommendations](../images/installer-models.png)

Press `o` on step 2 to adjust parallel agents, context per agent, RAM room priority, the models folder (Enter on the row opens a path field that checks the folder is writable and shows its free space; the install folder under it is read-only and set with `--install-dir`), login start, idle unload, server access, port, and API key (`e` opens deeper engine tuning; `i` opens full model details).

**Keys:** Enter continue or install, arrows or `Tab` move, Space toggle, `o` options, `i` model details, `w` the steps the install will run, `e` advanced engine tuning, Esc or Backspace back, `?` help (it lists the keys of the page it was opened from; the line under every page names the keys that act there), `q` quit (not while a step runs), `p` recheck free space, `l` log. Below 80 x 24 only a "too small" notice shows. `NO_COLOR` switches colors off; classic Windows PowerShell (`conhost.exe` without `WT_SESSION` or `TERM_PROGRAM`) uses reverse-video highlights so selections stay readable on a blue background.

On a small terminal a table that does not fit ends with "↓ N more below" (and "↑ N more above" once scrolled).

**Second run.** The first page names the installed version ("Installed: tona 1.0.0") and the pages start from the choices stored in `tona.conf`: spoken and coding languages (no coding
language is the answer "None"), the models (an unticked model stays unticked, so do the speaker labels), the options
(access, port, API key, priority) and the use. Defaults of a first run apply only where the file says nothing. While a
setup runs, setup keeps its choices in `setup-unfinished.conf` in the install folder and removes the file when every
step is done; if the file is there, the first page says that the last setup did not finish and goes on with its choices
(the partial download resumes). A model whose files are already in the models folder shows `on disk` in the Download column instead of a
size, and the total under the table counts only what is still missing. A model you leave unticked (or leave out of
`--models`) is dropped from `TONA_MODELS`, but its files stay: setup never deletes a model. The last page, the plan
(`--dry-run`, `--print`, and the start of `--yes`) and the `kept_models` field of the JSON plan name each such model with
its size on disk. To remove the files, open `tona`, press `2` for Models, select the model and press `x`.

An older file without `TONA_MODELS` gets the choices of a first run, and one without `TONA_LANGS` counts as "None": the
Coding table appears only when page 1 shows a coding language, or when a chosen model is offered for coding alone (then
the languages it has a test result for are ticked). In Advanced the drafter is named in plain words ("small helper model for
Inkling 2 Mini"), and a RAM limit that differs from the room choice says which value the choice would give.

A language without measurement says "still open". Setup shows no download time estimate: the size is on the page, and the
steps show the progress once the download runs. The list shows one approximate speed per model: [speed
estimate](#speed-estimate).

### Hardware fit

Tona sizes models continuously to your actual GPU VRAM and system RAM instead of fixed hardware buckets. All seven supported text models (**Inkling 2 Mini**, **Ornith 1.5 35B-A3B**, **Qwen4 35B-A3B**, **Coder**, **Ministral 3 14B Instruct**, **Nemotron 3.5 Bolt 74B**, and **Bienenelfe 1.1**) run across AMD HIP, NVIDIA CUDA, and Apple Metal, starting from 8 GB VRAM desktop GPUs and 16 GB Apple silicon Macs up to 32 GB+ GPUs and 64 GB+ workstations. The model lists show only models that fit your machine, with an estimated speed before you download; a model that is too large for it is not listed.

**How the pick is made.** For every chosen language, setup scores each model that fits the machine as `Q x S^w x R`: `Q` is the smallest error share of any model in that language divided by the model's own (coding: unsolved exercises, knowledge: wrong answers, both smoothed as `(fails + 1) / (n + 2)`; audio: word error rate), `S` the speed on this machine divided by the fastest model's speed, raised to `w` (coding 0.5, knowledge 0.25, audio 0.1: how much waiting matters), and `R = 1 / (1 + contention)` the room the model leaves on the machine. The model with the best score in a language is recommended and ticked. Different winners are all recommended; a model that wins several languages appears once. The score is not shown; the detail line of a recommended model says why in words ("Recommended: best in German and French of the models that fit", or "fastest of the models that fit" when no test applies to the choice). In the detail line the languages you chose are green; one where the model makes at least four times the smoothed errors of the best model is red and carries a `✗`. A chosen language without a test does not take part. Both speech-to-text models stay selectable via `--models`, `tona models get`, and `tona transcribe --model`.

### Second run over a running server

When a Tona server answers on the port of the saved `tona.conf`, the last page names it ("Server http://127.0.0.1:8662 ·
Model ...") instead of "server not started yet". A running server keeps the settings it started with: when setup changed
one of the settings the server reads (model, context, port, limits, ...), the page names them and shows `tona restart`.
When setup cannot reach a server, the page keeps "server not started yet" and `tona start`. On the hardware page the
`In use` row shows the graphics memory other programs hold and what is free and says `low` instead of `ok` when less is free than the model needs. Setup writes no VRAM limit: the engine takes the free graphics memory at its start less its own reserve, on a busy card too (with a smaller context). A limit exists only when you set it (`tona config set vram_gb <GB>`, or the room page); a limit that an older setup wrote from the card size alone is dropped on the next setup, which says so once.
Without a screen, a failed step prints its last line of output after `Step failed (status N):`.
The settings file is written after the model downloads, so a run that fails before it leaves the old file as it was and says "Settings left as they were."

### Finish

After the steps, the Finish screen lists what changes outside Tona's folders. Every box is ticked, Space switches,
Enter applies:

- Add `~/.local/bin` to `PATH`. Shown only when the folder is missing from `PATH`; it names the files.
- Add the desktop launcher for the Tona app (Linux `~/.local/share/applications/tona.desktop`, macOS `~/Applications/tona.app`,
  Windows Start Menu shortcut). Shown only in a release installation; `tona uninstall` removes it.
- Linux: start the phone app helper (`tona-agent`) at every login. Shown only in a release installation. Without the tick
  the helper is not enabled, and one an earlier setup enabled is switched off. macOS and Windows start it with the
  server login entry.
- Check for updates once a day. Shown only in a release installation ([update](update.md)).

The PATH row adds one block between `# >>> tona >>>` and `# <<< tona <<<` to the profile of your login shell and of every
other shell that already has one: `~/.zshrc` (or `$ZDOTDIR/.zshrc`), `~/.bashrc` (`~/.bash_profile` on macOS),
`~/.config/fish/conf.d/tona.fish`, `~/.profile` for other shells. A second run adds nothing, a linked file is edited at
its target, a file that cannot be written is skipped. `tona uninstall` removes the blocks.

Without a screen nothing is written to a profile unless you pass `--modify-path`; `--no-modify-path` forbids it. The last
page says "added to PATH in ...", or, when the box was empty, shows the line to add by hand. It also lists the four
agents (Claude Code, OpenCode, Junie, Pi) and marks those not found on `PATH`.

### Speed estimate

The list shows the middle of the decode range at 16K context as an approximate rate (`~126 tok/s`), `–` where the
backend cannot estimate. `i` shows the details of the model: the writing speed (decode) and the reading speed (prefill)
as ranges. For an audio model the list and the details say how long an hour of audio takes. The inputs of the estimate
and the anchor machine are in the JSON plan (`--json`) and the report, not on a page.

Decode of these models is bound by the bytes read per token. The estimate takes a rate measured on an anchor machine and
multiplies it by the ratio of the seconds per token, anchor to this machine: dense weights and the experts that fit in
GPU memory at its bandwidth, the experts in RAM at the RAM bandwidth, the rest at the drive's speed
(`installer/core/speed.cpp`). Prefill scales with the GPU's compute units.

| Input | From |
|---|---|
| GPU memory bandwidth, compute units | table of the backend module by GPU (PCI id) or Apple chip |
| Experts in GPU memory | the free graphics memory at the start less the engine's reserve, or the VRAM limit you set (PC); the GPU working set (Mac) |
| RAM bandwidth | measured once per run, 512 MiB read by 2 to 8 threads (PC); unified memory on the Mac |
| RAM for experts | the RAM limit less KV cache and engine overhead |
| Drive speed | measured on the model file, else by drive kind (PC); measured on the model file (Mac) |

| Anchor | Measured on |
|---|---|
| PC (AMD HIP) | RX 9060 XT 16 GB, Ryzen 9 9950X, 64 GB DDR5-6000 (rates of `data/modeldb/offer.json`) |
| PC (NVIDIA CUDA) | RTX 4090 24 GB (`installer/modules/cuda_nvidia.cpp`, `research/measurements/2026-12-02-v1-rtx4090-suite.md`) |
| Mac (Apple Metal) | M1 Max 32 GB (`installer/modules/metal_apple.cpp`, covering all seven offered LLMs) |

**Agents and context.** The rate shown in the Options step, in the plan and in `--json` follows the chosen agents and context
(`installer/core/speed.cpp`, `project_load`): one pass reads the dense weights once, the union of the experts the agents
route to (it grows with the agents) and every agent's KV cache. The rate of each agent is the anchor's rate times the
ratio of the pass times; "together" is that times the agents. KV that takes the experts' room in RAM (PC) or in the GPU
working set (Mac) moves experts to the drive, which shows as a step. On the Mac the rate in the list is the one of the
measured start (one agent, 32K); only the rate under the chosen settings takes that room. A dense model larger than the
VRAM limit reads the part that does not fit from RAM for every token. Ministral and Inkling run two conversations at once on AMD (two regions of one cache, no extra graphics memory) and
one on NVIDIA until their two-chat proof is in. For a model with one conversation the
Options page offers no agent count and says that more chats take turns and wait in RAM (a stash in RAM, no extra
graphics memory); on a Mac Inkling runs one conversation while its drafter is on. The KV size per position of Ornith and Bolt is fitted
to their measured decode at 2K and 64K (`installer/modules/hip_gfx1200.cpp`); a new measured point replaces an estimate
when it is added to the anchors (`data/modeldb/offer.json` rates; the Mac's in `installer/modules/metal_apple.cpp`).
In `--json` the rates under the chosen settings are `models[].speed.settings` (`agents`, `context_tokens`, `per_agent`,
`together`); `models[].speed.decode` stays the rate at 16K with one agent. The drive input of an anchor is what the
setup's own drive probe measures on the anchor machine (Mac: expert-style reads, 6.7 GB/s on the M1 Max), so the
estimate on the anchor's hardware is the anchor's rate.
The band widens by 15 points for more than one agent and for a context more than 4 times away from the anchor's.

**Width:** plus or minus 15% for the anchor's class (same GPU and VRAM size, as much RAM, RAM bandwidth within 20%;
M1 Max with 32 GB or more), plus or minus 30% for another GPU or chip of the backend. Each input the detection did not
find adds 15 points (60 at most) and is named in the details; without the GPU bandwidth there is no estimate. Prefill
adds 10 points. A model without a measurement on the backend has no estimate (HIP, CUDA, and Metal each cover all seven offered LLMs). The split of
experts and dense weights of Ornith and Bolt is derived from their parameter counts, not read from the files.

### What the priority does today

The answer (work first, balanced, Tona first) is stored as `TONA_PRIORITY` (`work`, `balanced`, `tona`) and sets the
memory you keep for your programs (on 64 GB: 27, 20 or 8 GB; the system keeps 4 GB). The engine does not throttle the
other side: Tona is hard-limited to its share (`TONA_RAM_GB`, `MemoryMax`). `TONA_USE` (`desktop` or `server`) records
whether the PC is also used for other work.

### Parallel agents and context

Both settings live under `e` (Advanced). More agents work automatically: idle sessions park in RAM or on the SSD and
return when needed, so the defaults rarely need tuning.

| Field | Values | Default |
|---|---|---|
| Parallel agents | automatic, 1 to 4 | automatic (a number is your upper limit) |
| Context per agent | auto, 64K, 128K, 256K | auto (Mac: 32K, the measured start) |

Auto keeps the RAM the experts need to stay pinned (about 30 GB for the Coder) and gives each agent the largest context that
fits in the rest, at least 32K. On a Mac the experts and dense weights stay in the smaller of the GPU working set and the RAM limit, and the context takes what is left. A fixed size is used as chosen; if the experts then do not fit, the Options step says so.
The speed line under the memory bars follows both fields. Same settings in `tona config`: `agents`, `context`
([client](client.md)).

### Advanced settings (`e`)

Parallel agents, context per agent, RAM and VRAM limit, drafter, effort, shared experts (OEA), subagent
effort, keeping the GPU clock up, port, API key, checkpoints on the SSD, the command `tona`. A digit edits a number row; Enter
keeps, Esc drops. Changing Options recomputes the RAM limit.

### States

- **No suitable graphics card:** nothing is installed. The page has no step counter, names the supported cards, links
  the list in [install.md](../install.md#use-tona) and points to key `b`, a report to send with a new issue. A
  processor-only setup is not offered.
- **No access to the graphics card** (Linux, AMD): the hardware page marks `GPU access` with a cross and names the
  command, `sudo usermod -aG render $USER`, then log out and in again. Enter does not go on there; it says to start
  `tona setup` again after the step. A low memory or disk row only warns and Enter goes on.
- **Sizes:** RAM and graphics memory are the nominal sizes of the machine ("16 GB"), the same on the pages and in the
  report for developers; free space and downloads are decimal GB with one place. On Windows every path is written
  with backslashes, and a Windows machine counts its physical cores, not its threads.
- **Too little space:** one sentence everywhere, for example "need 33.6 GB (download 28.6 GB + buffer 5.0 GB), free
  25.0 GB"; the buffer is room for conversations on the SSD. The machine page works out the need from the models
  selected at that moment (the same formula as the model page) and only warns; the model page and the page for too
  little space block. The choices show their sizes: a shorter list ("Download only: ... , not now: ..."), a smaller
  alternative, another drive (release installation). `p` checks again. Nothing is downloaded before it fits. Every
  model size, fit mark and disk need counts the model with its drafter.
- **Download failed:** names the step (for example "Step 3 of 5 failed"), says why, and keeps complete files; a partial
  file resumes. The first choice depends on the cause. Connection lost or server busy: "Resume". Wrong bytes: "Download
  again" (the file was removed). Hugging Face refused (401, 403): "Quit, set HF_TOKEN, then run tona setup again", or
  untick the model; no resume is offered, because a token is read at start. Disk full: "Resume" when the free space,
  read again, holds the rest, otherwise the page with the choices for too little space. No permission: quit and fix the
  folder, or resume after fixing it. Closing the window or Ctrl+C ends the download after the running step; the next
  `tona setup` continues.

## Commands without a screen

```sh
tona setup --task coding --lang rust --dry-run      # the plan for this machine, nothing changes
tona setup --models coder,bolt --yes                # downloads exactly these models and sets up
tona setup --task coding --json                     # the plan as JSON on stdout
tona setup --port 9100 --yes                         # another server port (the page proposes the next free one)
tona setup --print                                  # detect and recommend only
```

| Option | Meaning |
|---|---|
| `--task LIST` | `coding`, `knowledge`, `transcription`, `documents`; a coming task is a usage error (exit 6) |
| `--lang LIST` | `python`, `typescript`, `javascript`, `rust`, `csharp`, `go`, `java`, `cpp`, `php`, `dart`, `bash` |
| `--models LIST` | `inkling`, `ornith`, `qwen4`, `coder`, `ministral`, `bolt`, `bienenelfe`, `parakeet-ultra`, `cohere-transcribe-2.0`, `mineru-2.5-pro` (card name or id); the tasks follow |
| `--priority P`, `--use U` | the answers of the Options step |
| `--updates on\|off` | the question "Check for updates once a day?" on the last page (release; default on) |
| `--json`, `--dry-run`, `--print` | change nothing; `--json` prints only the JSON |
| `--backend NAME` | set up this backend instead of the one the hardware picks; `cpu` (processor only, for tests) has no model in a release |
| `--no-launcher` | release: no desktop launcher for the Tona app (the Finish screen asks; without a screen it is added) |
| `--no-phone-app` | Linux release: `tona-agent` is not started at login (the Finish screen asks; without a screen it is enabled) |
| `--no-service` | release: no service unit, login agent, or Windows HKCU `Run` entry (containers, CI) |
| `--yes` | no questions; downloads exactly what is named, else the existing configuration, else the models the guided setup proposes on its first run (the one recommended coding model, plus audio to text with speaker labels and the document reader; knowledge stays off until named) |
| `--help-dev` | the options for developers: `--repo`, `--release`, `--model-from`, `--dump-pages` (every page as text at 80 x 24) |

Without a terminal the output is plain English text. A named choice without `--yes`, `--dry-run` or `--json` opens the
guided setup pre-filled (terminal) or is a usage error (no terminal).

### Exit codes

| Code | Meaning |
|---|---|
| 0 | done; with a plan option: the plan can run |
| 1 | a step failed, the plan has errors (each `ERROR:` line is repeated above the abort line), or you quit the guided setup with `q` before the installation started ("Nothing was installed.") |
| 2 | usage error; no terminal and nothing to do |
| 3 | no backend for this hardware |
| 4 | not enough free space; the abort line is preceded by the folder, what is to download, what is free, and the way out: fewer models with `--models`, another drive with `--models-dir` |
| 5 | a model could not be fetched or stored (a download resumes on the next run) |
| 6 | a named task is not available yet |
| 7 | a required program is missing (the line above the abort names it) |

### The JSON plan

Schema 1: `hardware` (`class`, `class_exact`, `ram_bytes`, `disk_free_bytes`, `backend`), `tasks`, `languages`, `models`
(`id`, `role` `primary` or `additional`, `size_bytes`, `present`, `speed`: `"unknown"` or `decode` and `prefill` with
`low`, `high` (tok/s), `context_tokens`, `width`, `anchor`, `unknown_inputs`), `kept_models` (`id`, `size_bytes`, `remove`: models on disk that are no longer chosen; their files stay), `drafter`, `download` (`bytes`, `seconds`, `assumed_mbit_per_s`), `space` (`free_bytes`, `buffer_bytes`, `fits`),
`room`, `notes`, `packages_ok`, `steps`, `exit_code` (what the same run would return).

## Configuration

The installer writes `TONA_MODELS` (the first model starts), `TONA_LANGS`, `TONA_DOCUMENTS` (`on` or `off`: whether the document reader is chosen; a file without the key comes from a setup that never offered it, so the reader is ticked, and a recorded `off` stays off), `TONA_USE`, `TONA_PRIORITY`, `TONA_SEQS`, `TONA_CTX` (the size auto resolved to), `TONA_CTX_AUTO` and the advanced
settings to `work/tona.conf` (checkout) or `~/.config/tona/tona.conf` (release). Switching models is the client's job.

## Tests

Installer unit tests run without a GPU, network, or model files; see [testing.md](../contribute/testing.md).

## License and gated models

The page "Ready to set up" names the license of every model it downloads, with the link to its text, in the same
page as the size and Enter. A license with a condition (Qwen Community, Gemma, Llama, NVIDIA Open Model, CC-BY-NC) adds
one plain line with the main condition. Enter is the confirmation; Tona asks no second question. `tona setup --dry-run`
and `--json` print the same (`licences`). The control center asks before a download (key `d`) with the same lines.

After the download, the hub's LICENSE file (or the link) is stored as `TONA-LICENCE.txt` next to the model files;
`tona licence <model>` prints it.

## Use policies

Some publishers set a use policy beside the license (Inkling: the Model Acceptable Use Policy). It binds you directly;
Tona does not host the weights and is not a party. A model with a policy is not downloaded before you have read its
current text and accepted it. In `tona setup` (after "Ready to set up") Tona opens one Licenses page for all chosen models: per model its license,
and for a model with a policy the policy name and its link on the next line. Two lines say that the weights come from
the publishers and that you pass the terms on when you open the API to others. Enter accepts and installs, Esc goes back
and records nothing. The control center asks the same in its download dialog. If a publisher's page cannot be fetched
there is nothing to accept and no download. `tona setup --yes` asks on a terminal and refuses non-interactively until accepted;
`tona accept <model>` does the same on the command line (it needs a terminal to answer).

Tona keeps no copy of the text. The offer data holds the link, the SHA-256 of the normalized text a reviewer read and the
day; a live text with another hash is recorded as fetched. The acceptance is stored as
`TONA-POLICY-ACCEPTED.json` next to the model files (time, policy URL, SHA-256 of the accepted text, model, repository,
revision). The text is compared normalized (scripts, styles, head, navigation, footer, tags, entities and white space
removed), so a changed page layout asks nothing and a changed text does. A server start never waits for the network: it
compares the acceptance with the hash the last check saw and refuses with `tona accept <model>` when the policy changed
since. `tona licence <model>` and the download dialog show the policy link.

A gated repository answers 401 or 403. Tona never accepts terms for you: open the model page, accept the terms there,
create an access token and set `HF_TOKEN`, then start again. The token goes to the hub only, never to the servers it
redirects to.
