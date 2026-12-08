# Writing style

For every text in this repository: docs, README, screens of `tona`, pull requests, commits,
release notes. Readers give a text a few seconds. Write for that.

## The rules

1. **Action first.** The first lines are what the reader does: a command, a table, a choice.
2. **One sentence per point.** One fact per sentence, 1 to 3 sentences per paragraph.
3. **A reason only where the reader needs it** to act or to avoid breaking something. Never two reasons for one rule.
   Never the same reason on two pages: link instead.
4. **Cut, do not add.** If a sentence can go without the reader doing anything wrong, it goes.
5. **Numbers, not adjectives.** "68 tok/s decode", not "fast". Name every rate: decode or prefill.
6. **Plain US English.** Short words, sentence-case headings, US spelling (`center`, `license`, `optimize`, `notarization`), and no space before `%` (`91.1%`, not `91.1 %`). Keep literal CLI subcommands (`tona licence`) and existing file paths (`licence-policy.md`) unchanged.
7. **Consistent lowercase `tona`.** Use lowercase `tona` for product, CLI, and UI brand references (alongside `tona-app` and `tona-server`). Sentence-initial `Tona` is fine in prose; keep existing filenames, anchored headings, and SPDX headers unchanged.
8. **Let user tables speak for themselves.** User-facing benchmark and model tables do not carry methodology or RAM caveat prose below them; use `-: not measured or not supported` and link the measurement report instead.
9. **Current facts and direct descriptions.** Document how the codebase works now without narrating removed behavior ("X is no longer Y"; history belongs in git), and describe Tona features directly without "like <other product>" comparisons.

## Pages

| Part | Rule |
|---|---|
| Title line | one sentence, e.g. "Your local AI for any task." |
| Start | the command or table, no introduction ("This page describes ...") |
| Facts | tables and lists over paragraphs; commands in code blocks |
| Details | on their own page, linked once |
| History, decisions, measurements | in `research/` or a linked measurement file, not in user docs |
| Anchors | keep every heading another file links to (`tools/gates/md_links.py`) |

The README follows [ollama](https://github.com/ollama/ollama) and [llama.cpp](https://github.com/ggml-org/llama.cpp):
title, one sentence, install commands, a few usage commands, short tables, links. Under 100 lines.

## Screens (tona)

- Show what the user decides or acts on. Nothing else.
- A label only where rows differ. `[x]` already marks the choice: no "Recommended" on every row.
- No word that is always the same ("measured" on every model).
- Speeds: one line per page that says for which system they hold.
- No explanations of words on the main screen ("Token = word piece"); they go in help (`?`).
- No hints, nags or status the user did not ask for ("You are working: ..."). An update or a running job: one line.
- Short keywords, never a cut-off sentence: "strong: browsing, agents, 256K context".
- Screens are English only.

## Avoiding AI-generated prose (anti-slop)

Most contributors and agents draft docs with LLMs. Unedited LLM prose triggers immediate distrust among developers. Edit every doc, README, and PR description against this checklist before committing:

| Pattern to remove | Why it reads like AI slop | Fix |
|---|---|---|
| Em dashes (`—`) in prose | Formulaic LLM cadence; substitutes for normal punctuation | Split into two sentences, or use a comma or parentheses |
| Formulaic openers ("No single X fits...", "In today's...", "Welcome to...") | Generic marketing throat-clearing | Start with what the tool does and what problem it solves |
| Contrast clichés ("It's not just X, it's Y", "Not X, but Y") | Pseudo-profound LLM rhythm | State the plain fact directly |
| Trailing participle clauses ("..., ensuring...", "..., spreading...", "..., enabling...") | Inflates sentences and pads outcomes | End the sentence and start a new one, or cut the tail |
| Anaphoric lists ("No paid features, no accounts, no telemetry, no hosted service.") | Artificial three/four-part cadence | Write one plain clause ("runs locally without accounts, telemetry, or paid tiers") |
| Hype adjectives (`robust`, `seamless`, `powerful`, `comprehensive`, `crucial`, `key`, `flagship`, `best overall`, `leverage`, `delve`, `showcase`, `boasts`) | Empty claims with no measurement | Replace with a measured number or delete |
| Filler verbs and hedges (`ensure`, `enables`, `serves as`, `allows you to`, `it is worth noting`, `note that`, `simply`, `just`, `in order to`, `moreover`, `furthermore`, `overall`, `in short`) | Wordy padding | Use `is`, `has`, `does`, `can`, or delete |
| Emoji bullet-point storms | Signature of unedited agent READMEs | Use plain Markdown bullets or tables |
| Decorative bolding inside tables or headings | Visual noise; buries real warnings | Bold only real warnings or table headers |
| Table + prose duplication | Repeating a command or URL in prose below a table | Put each command once in the table with its flags and endpoint |
| Mixed UK/US spelling or spaced percentages (`centre` + `notarization`, `100 %`) | Inconsistent machine edits across files | Use US English (`center`, `license`, `100%`) everywhere except literal CLI flags and filenames |
| Missing "why" | Mechanical feature list without context | State the concrete constraint or engineering reason in 1–2 sentences |

Drop "vendor:", "basis:", and source labels on UI screens; put the source in details.

Bold only for a real warning.

## Pull requests, commits, release notes

- Title: Conventional Commit, the change in under 70 characters ([CONTRIBUTING.md](../../CONTRIBUTING.md)).
- Body: what changed and the result, as a short list. Numbers with their file. No story of how it was found.
- Release notes: what a user notices, one line per change.

## Examples

| Before | After |
|---|---|
| "Local AI instead of one frontier model: the right model for each task, tuned for your hardware, with the tools to use it." | "Your local AI for any task." |
| "Coming, not built yet (no model for them in Tona today, no date promised)" | "Coming:" |
| "[x] Coder  Recommended  decode ≈ 68 tok/s at 16K  58 GB  measured" | "[x] Coder  68 tok/s  58 GB" plus one line "Speed on this PC" |
| "strong: vendor: strong on agent and browsing tasks, 256K context  weak…" | "strong: browsing, agents, 256K context" |
| "You are working: Tona gives your screen priority." | nothing |
