# Project memory

Tona keeps what you tell it about a project and brings it into your next chat in that project. It is on by default.

## Use

```sh
cd ~/code/shop
tona claude             # or tona pi, tona opencode, tona junie (memory is on)
tona memory             # what is stored
tona memory off         # opt out for this project
tona memory off --all   # opt out for every project, also future ones
tona memory on          # turn this project back on (or --all for every project)
```

Nothing to confirm. Work as usual; open the list only when something looks wrong.

| You say or do | What happens |
|---|---|
| "Remember that we use tabs." (also `merk dir: ...`) | Saved at once as sure. |
| A lasting rule or decision in your own words ("we always squash-merge") | Saved as noted. |
| Correcting the same habit twice ("No, use tabs instead of spaces.") | Saved as a noted rule proposal that you can confirm or delete. |
| "Forget that" or "that no longer applies" | The one entry that fits is erased. If two fit, nothing changes. |
| A new statement on the same subject | Replaces the old entry. |
| `tona memory add rule "Run the formatter before every commit."` | Saved as sure. |
| `[tona:no-memory]` at the start of the first message | Opt out for a single chat, harness, or subagent. That conversation gets no notes and adds none, for good: the engine remembers the session (also over a restart), so a history the client replaces later, for example after `/compact`, does not bring the notes back. A client that sends no session ID is told apart by its first message only, so after it replaces that message the marker no longer applies; Claude Code, pi, OpenCode and Junie started with `tona` send one and include this marker in their agent hint while project memory is on. |

A sure rule is in every new chat of the project. Everything else is added only when it matches your request, and a
noted entry reads as "the user said on <date>", not as a rule. What you say in the chat always wins over the notes. The
notes take at most half of the space the session ledger may use.

## Which words work

The words that mark a sentence as lasting ("always", "never", "from now on", "remember") are tables per language:
English, German, French, Spanish, Italian, Portuguese, Dutch, Polish, Russian, Swedish, Danish, Norwegian, Turkish,
Japanese, Chinese and Korean, also mixed in one sentence. English and German "remember" cues start as sure; the other
14 languages start as noted. For another language, sentences add nothing by themselves; `tona memory add` and the app
still work.

When you correct the same habit twice across turns (for example, "No, use tabs instead of spaces." or "Don't use raw
pointers in engine modules."), Tona adds a noted rule proposal so you can confirm it as sure or delete it.

## Semantic matching

When `Qwen3-Embedding-0.6B` is installed locally, project memory uses it on CPU for semantic matching alongside word
overlap. It catches paraphrased updates, whole-sentence "forget" requests, repeated corrections phrased differently,
and cross-lingual recall. Set `TONA_MEMORY_EMBED=0` to disable semantic matching and use word overlap only.

## Projects

The project is the git repository you start the agent in (worktrees and subfolders are the same project); without git
it is the folder. A project appears when an agent starts there or `tona memory add` / `tona memory on` runs there. While
a project or global memory is off, nothing new is written to disk for it. If you move or rename the folder, run
`tona memory adopt <old folder>` in the new one. Chats of the app itself have no folder and no project memory.

## Where it is stored and how to delete

One file per project and API key in a `projects/` folder next to the Lookback cache, readable by you only. `tona memory
delete <id>` erases an entry with its old text; `tona memory delete --project` removes the file. `tona memory` ends with
the command that opens the same list in the app. Project memory needs Lookback on (`TONA_LOOKBACK`) and its cache
(`TONA_LOOKBACK_PERSIST` not 0).

What is never stored: values that look like secrets, hidden characters, tool output, file contents, web text, text in
code blocks or quotes, long pasted messages, and anything a model wrote. Lookback's session ledger is separate and keeps
working with the memory off.
