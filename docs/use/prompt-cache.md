# Prompt cache: what a hit computes

The prompt cache keeps states of earlier prompts (RAM stash, SSD checkpoint files) and continues a new prompt from the
longest one that is the start of it. Sizes, budgets and switches are in [environment.md](environment.md); this page is
about the numbers: a hit must not change the answer.

## The rule

**A prompt is computed in one canonical way, whatever the cache holds:** all tokens but the last through the prefill
kernels, the last one through `forward` (it leaves the logits the sampler needs and writes the drafter state).
Where the prefill is cut does not matter: with `TONA_DETERMINISTIC=1` the state after a prefill of n tokens in one call
and in any number of pieces is byte-equal, in the chunk-by-chunk plan and in the layer-by-layer plan, with pieces that
cross the chunk edge (6,144) and the group edge (12,288)
([measurement](../../research/measurements/2026-11-02-prefix-bitexact.md), section 2). Chunk size and group are chosen from
the length of the piece (`PrefillRun::choose_plan`), but no kernel adds in an order that depends on where a chunk
starts: dense and expert matmuls compute every row alone, DeltaNet runs token by token, attention and the indexer per
token.

What can differ between a hit and a cold run is therefore only a token that goes through another path. Two kinds of
state exist:

| State | Made by | Last token | Logits stored | Continues |
|---|---|---|---|---|
| checkpoint inside a prompt (fork, start of the last message, head of a warm-up, slice boundary of an interrupted warm-up) | `Generator::checkpoint_at`, `prefill_warm` | through the prefill, like in a cold run | no | every longer prompt that starts with it |
| checkpoint before the first message the next Lookback mask batch changes (`Request::ckpt_msg`) | `Generator::plan_checkpoints`, `checkpoint_at` | through the prefill | no, RAM only | prompts that keep everything before that message; one per conversation, the next hint replaces it; skipped when the RAM budget is short |
| end of a prompt (every request, second stage of a warm-up) | `Generator::prefill` | through `forward` | yes | longer prompts (not canonical, see below) and exactly this prompt again |

A checkpoint inside a prompt that ended in a forward token would round that one position differently from a cold run;
the rest of the prompt then inherits the difference and the answer departs after a few hundred characters (cold,
after a fork, after a warm-up each gave another answer, each repeatable). That was the cause behind it; the chunk
plan was not (section 2 of the measurement). `split_run` (`engine/server/run_split.h`) states the rule in one place.

Because a state without logits cannot answer the prompt it ends, `Generator::find_source` never picks one for a prompt
of exactly its length; the next candidate (or a cold run) takes over. Checkpoint files record whether they hold logits
(`DISK_VERSION` 4; files from before version 3 have the forward token and are ignored).

Behind a checkpoint even a short rest (at most `TONA_PREFILL_MIN` = 32 tokens, which a cold start would send through
`forward`) stays in the prefill, because the cold run of the whole prompt prefilled those tokens.

## Tests

- `ctest -L unit`: `run_split` (which tokens go where, for any cut), `checkpoint_file` (files without logits).
- `scripts/golden-server.sh` case `hit` (`GOLDEN_MODEL=mini` takes seconds): the start of the last message, the fork, a
  warm-up head, a warm-up of exactly the prompt, and the same prompt again, each answered by a server with checkpoints
  and by a server with `TONA_PROMPT_SLOTS=1` (none written); the pairs must be byte-equal.
- `tona-hip-gen --teacher TEXT --mega` with `TONA_TEACHER_TAIL` and `TONA_TEACHER_CUTS`: logits of the tail after a prefill
  cut at chosen tokens against the unsplit prefill, for a quality or invariance check of a kernel change.

## Known limits

- **A turn that continues a conversation is not bit-equal to a cold run of the same tokens.** The state at the end of
  the previous request holds the tokens the model generated, and those went through decode passes (width 1-8, other
  roundings in the dense part, see [how-it-works.md](../how-it-works.md#how-the-engine-computes) on speculation). A cold prefill of the same text computes them in the
  prefill. The answer is deterministic and of the same quality, but it is not the cold answer. This covers the running
  conversation, the end state (`Source` 0 and 1) and a stashed conversation end; only the three checkpoint kinds above
  are canonical. Making them canonical would mean recomputing the generated tokens through the prefill after every
  turn.
- **An exact repeat of a prompt whose only stored state is a checkpoint inside it** (no end state) is computed from the
  next shorter state or from scratch: the checkpoint has no logits.
- **CUDA, Coder (Qwen3.8 MoE, `qwen4exp`): the equality of the cut is not guaranteed.** The dense matrices and the
  experts of the prefill run in our own GEMM kernels, which sum a row in one order whatever the number of tokens, but a
  prompt cut at another token still leaves a state that differs in the last bits (`tona-check --prefill` reports "state
  DIFFERS"; the logits of one prompt at chunk widths 256, 1,024 and 2,048 differ in the hash, with the previous GEMM
  library as well; the cause is not isolated, see
  [measurement](../../research/measurements/2026-12-01-cublaslt-replacement.md)). Ornith (tensor-core MoE kernel) and
  Bolt were invariant with the previous library at its settings; their state with the own kernels is not re-measured.
- **Without `TONA_DETERMINISTIC=1`** the prefill and `forward` for one token are the same code, but wide passes of the
  decode path round differently; the equality above is tested with the switch.

## What is stored on disk

| Question | Answer |
|---|---|
| What | With `TONA_PROMPT_CACHE` set: prompt text as tokens, the model state of a conversation, and its last logits. Whole conversations are written at a fork checkpoint, at a warm-up, and when the server stops. |
| Where | The folder in `TONA_PROMPT_CACHE` (release: `<install folder>/prompt-cache`, or `TONA_CACHE_DIR`). Folder mode 0700, files 0600. |
| How long | Until the limit `TONA_PROMPT_CACHE_GB` is reached (the longest unused files go first), or until deleted. There is no age limit. |
| Turn off | Unset `TONA_PROMPT_CACHE` (RAM only). |
| Delete | Deleting a chat in the app deletes its files here, its saved state in memory, its Lookback summaries and the project notes taken from it (notes you asked for stay). If the server is off, the app keeps the request and sends it when the server runs. `tona cache clear` removes every prompt cache file of every model, in the install folder and in a `TONA_CACHE_DIR` outside it, and Lookback's summaries, and prints the size. Only files with the cache's extension and header go. `tona uninstall` removes the default folder. |
| Delete through the API | `POST /admin/forget` with `{"session": "tona-chat-<id>"}` removes the files, stash entries and idle slot of that chat, or of all chats with `{"all": true}` ([api.md](api.md)). Files that hold only the shared beginning of prompts (system part, warm-ups) stay. A file that two chats hold goes with the second. Other clients call the same route with the name they send in `X-Tona-Session` or `X-Tona-Chat`. |
| Refuse storing | `"tona_store": false` in a request (or the header `X-Tona-Store: 0`): nothing of it is written to the SSD, neither at a checkpoint nor at a stop. Default: stored. |
| Who | One server, one key, one cache ([SECURITY.md](../../SECURITY.md)); there is no per-user separation. |

The files carry no chat names. The folder has an index `tags.idx` (mode 0600) with a hash of each name per file.
