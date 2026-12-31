# Server HTTP API

`tona-server` listens on `127.0.0.1:8662` by default. It exposes OpenAI and Anthropic inference routes under `/v1/*`, a versioned control API under `/tona/v1/*`, and backward-compatible aliases under `/admin/*` and `/status`.

## Authentication and request guards

- Pass the API key in `Authorization: Bearer <key>` or `x-api-key: <key>` when `--api-key-file` is active.
- On a loopback bind (`127.0.0.1`, `localhost`, `[::1]`), `GET /health`, `GET /status`, `GET /tona/v1/status`, and `GET /tona/v1/capabilities` stay readable without a key. On a non-loopback bind, all `/v1/*`, `/tona/v1/*`, `/admin/*`, and `/status` routes require the key, and unauthenticated `GET /health` omits local workspace fields.
- Foreign `Host` or `Origin` headers receive `403` on a loopback bind unless listed in `TONA_ALLOWED_ORIGINS`.

## Control API (`/tona/v1/*`)

Every `/tona/v1/*` JSON response carries `"api_version": "1"`.

| Method and path | Purpose | Notes |
|---|---|---|
| `GET /tona/v1/status` | Server state, active model, coding status, scheduler, Lookback, lifecycle, active job count | Readable on loopback without a key |
| `GET /tona/v1/capabilities` | Backend name, hardware memory totals, registered models, skill availability | Readable on loopback without a key |
| `GET /tona/v1/models` | List registered model slots with `task`, `loaded`, `active`, `state`, `n_ctx`, `kv_fast_ctx`, `vision` | Requires API key when configured |
| `POST /tona/v1/models/load` | Load the active model slot synchronously | Returns `501` if lifecycle is disabled, `503` on load error |
| `POST /tona/v1/models/switch` | Hot-swap to `{"model": "<id>"}` (or `{"target": "coding"}` to yield) | Pass `"if_idle": true` to refuse with `409` while a coding agent is active; `"force": true` overrides |
| `POST /tona/v1/models/unload` | Unload the active model immediately (`200`) or when idle (`202`) | Returns `501` if lifecycle is disabled |
| `POST /tona/v1/models/refresh` | Reload `--models-catalog` or rescan `--models-dir` for newly added models | Returns `{"api_version": "1", "status": "ok", "added": N, "total": M}` or `501` if unconfigured |
| `DELETE /tona/v1/models/:id` | Drain, unload, and unregister a model slot | Requires header `X-Tona-Admin-Confirm: 1` (`403` without it); returns `409` on the last remaining slot |
| `POST /tona/v1/scheduler/yield` | Hand GPU ownership back to a waiting coding agent | Returns `{"api_version": "1", "status": "yielded", "woken": N, "scheduler": {...}}` |
| `POST /tona/v1/jobs` | Register a background job (`kind`, `label`, `message`) | Returns `201`; `kind` is `transcription`, `document_ingest`, `vision`, `index_build`, or `custom` |
| `GET /tona/v1/jobs` | List background jobs (`?status=...&kind=...`) | Includes `active` count and `jobs` array |
| `GET /tona/v1/jobs/:id` | Inspect one background job | Returns `404` if unknown |
| `DELETE /tona/v1/jobs/:id` | Cancel a queued or running background job | Returns `{"api_version": "1", "cancelled": true|false, "job": {...}}` |
| `GET /tona/v1/context/ledger` | Export Lookback v2 ledger entries (`?status=active&include_persisted=1`) | Returns hashed session IDs and structured entries only |
| `POST /tona/v1/context/ledger/item` | Mutate a ledger item (`{"session", "id", "action": "pin"|"unpin"|"forget"}`) | Returns `409` when Lookback is disabled or item is not active |
| `GET /tona/v1/memory/projects` | Project memory: `{default_enabled, projects: [{key, name, path, enabled, entries}]}` | Same authentication as the ledger; separate per API key ([project-memory.md](project-memory.md)). A `404`, `405` or `501` here means an engine without project memory. Creating answers `201` with the entry, changing answers `200` with the project, deleting a project `204` |
| `PUT /tona/v1/memory/default` | `{enabled}`: the setting of every project without its own | |
| `GET`, `PUT`, `DELETE /tona/v1/memory/{key}` | The project's entries; `{enabled}` switches it; `DELETE` removes its file | `key` is 16 hex digits |
| `POST /tona/v1/memory/{key}/entries` | `{kind, text}` with kind `rule`, `decision`, `fact` or `dead_end`; `422` with `reason` `secret`, `too_long`, `empty`, `hidden`, `erased` or `full` | |
| `PATCH`, `DELETE /tona/v1/memory/{key}/entries/{id}` | `{text}` or `{strength: "sure"}`; `DELETE` erases the entry and its old text | |
| `POST /tona/v1/memory/{key}/preview`, `/adopt` | `{text}` gives the entries a request would get; `{from}` takes over a project whose folder is gone | |

`forget` erases the item and its text from Lookback's session file, summaries and archive, and keeps a salted hash so the sentence is not taken up again. The coding agent keeps its own history file and sends it with every request; Tona cannot erase that file.

### Model task metadata

`GET /tona/v1/models`, `GET /tona/v1/status`, and `GET /tona/v1/capabilities` report each model's `task` from explicit metadata in this order:

1. `"task"` (or the first entry of `"tasks"`) in `models-catalog.json` (`tona` writes this from `offer.json` when launching the server).
2. Explicit model metadata when loaded (`embeddings` for embedding models, GGUF `tona.task` metadata key, or `documents` for the document reader `mineru-2.5-pro`).
3. Substring fallback on the model ID only for raw `--model` paths without catalog or GGUF task metadata.

### Backward-compatible aliases

`/admin/*` and `/status` call the same internal handlers as `/tona/v1/*` and omit `"api_version"`:

| Legacy alias | Equivalent `/tona/v1/*` route |
|---|---|
| `GET /status` | `GET /tona/v1/status` |
| `POST /admin/load` | `POST /tona/v1/models/load` |
| `POST /admin/unload` | `POST /tona/v1/models/unload` |
| `POST /admin/switch` | `POST /tona/v1/models/switch` |
| `POST /admin/yield` | `POST /tona/v1/scheduler/yield` |
| `POST /admin/models/refresh` | `POST /tona/v1/models/refresh` |

### Deleting stored conversations (`POST /admin/forget`)

Body: exactly one of `{"session": "<name>"}` (the name a client sends in `X-Tona-Session` or `X-Tona-Chat`, 1 to 128 bytes) or `{"all": true}`. The route acts for the whole server (it needs the server key): it removes the chat's data under every user id, including Lookback summaries and project notes, and `"all": true` removes everything stored for every user. The requests of that chat are cancelled, then its stash entries, idle slots and files of the prompt cache go ([what is stored](prompt-cache.md#what-is-stored-on-disk)). Answer `200` `{"files", "stash", "bytes", "slot", "slots", "lookback", "memory", "all"}`; zeros when nothing was stored. Errors `{"error": {"code", "message"}}`: `400 invalid_request`, `503 busy` (its requests have not ended in 20 s; the deletion still happens when they have), `500 partial` (some files could not be removed; `removed` holds the counts). A request field `"tona_store": false` (or the header `X-Tona-Store: 0`) keeps the request out of the SSD cache.

`GET /health` remains available for lightweight readiness probes (`{"status": "ok"|"idle"|"loading", "state", "model", "n_ctx"}`).

## OpenAI and Anthropic inference routes (`/v1/*`)

| Method and path | Protocol | Purpose |
|---|---|---|
| `GET /v1/models` | OpenAI + Anthropic | List registered models in combined OpenAI/Anthropic shape |
| `POST /v1/chat/completions` | OpenAI | Chat completion (plain and SSE streaming, tool calls, thinking, vision, JSON schema) |
| `POST /v1/embeddings` | OpenAI | Text embeddings (`float` or `base64`) when running an embedding model |
| `POST /v1/audio/transcriptions` | OpenAI | Local speech-to-text with optional speaker diarization |
| `POST /v1/ocr` | Tona | Reads one page image into blocks and Markdown with the document-reading model (loads on demand, never uses the chat model; on a GPU it reads on memory the engine lends between chat passes and falls back to the CPU while a chat runs, `TONA_READER_GPU=0` keeps it on the CPU): body `{"image": "data:image/png;base64,...", "page": 1, "language": "de"}` (PNG or JPEG; `page` and `language` optional), answer `model`, `page`, `width`, `height`, `markdown`, `blocks` (`type`, `bbox` as fractions of the page, `angle`, `content`, `merge_prev`); `503` when no document-reading model is installed, `413` for an image over 20 MiB or 40 megapixels, `400` for an unreadable one ([schema](../../data/contracts/schemas/ocr.schema.json)) |
| `POST /v1/messages` | Anthropic | Messages API (plain and SSE streaming, tool use, thinking, vision) |
| `POST /v1/messages/count_tokens` | Anthropic | Exact prompt token count for the active or requested model |
| `POST /v1/watermark/detect` | Tona | Watermark score for `{"text": "..."}` using the loaded tokenizer |

### Request fields

Fields the server reads, per route. Everything else is named in the response header `X-Tona-Ignored-Fields` (comma
separated, also `chat_template_kwargs.<key>`; streaming responses too) and logged once per client (`User-Agent`) and field; the request still runs.
Fields that would change the meaning of the answer get `400` with the field name.

| Field | `/v1/chat/completions` | `/v1/messages` | Notes |
|---|---|---|---|
| `temperature`, `top_p`, `top_k`, `seed`, `stream`, `stop` / `stop_sequences`, `max_tokens` | yes | yes | `max_completion_tokens` also on OpenAI |
| `presence_penalty`, `frequency_penalty` | yes | yes (extension) | -2 to 2; 0 is off. Subtracted from the logit of every token that occurred in the answer: once (presence) or per occurrence (frequency) |
| `repetition_penalty`, `repeat_penalty` | yes | yes (extension) | above 0 up to 2; 1 is off. Positive logits are divided, negative ones multiplied, for every token of the prompt and the answer. Both names mean the same; sending both is a `400` |
| `min_p` | yes | yes (extension) | 0 to 1; 0 is off. Drops tokens whose probability is below `min_p` times the largest one, after temperature and before `top_k` and `top_p` |
| `logit_bias` | yes | yes (extension) | `{"<token id>": -100 to 100}`, at most 1024 entries; an id outside the vocabulary is a `400` |
| `n`, `best_of` | only 1 (or unset) | - | other values: `400` |
| `logprobs`, `top_logprobs` | yes | - | `logprobs: true` adds `choices[0].logprobs.content`: one entry per generated token in order (thinking and tool call tokens included) with `token`, `logprob`, `bytes` and `top_logprobs` (`top_logprobs` 0 to 20). Values come from the raw logits of the model at temperature 1, before penalties, `logit_bias`, `top_k`, `top_p` and a schema. A stream sends the entries in its chunks, each token once, with the first chunk after the engine logged it. `top_logprobs` without `logprobs`, or a number for `logprobs`: `400`. Nothing is computed for a request without it |
| `functions` | not supported | - | a non-empty list: `400` (send `tools`) |
| `response_format` `json_schema` | yes | - | The answer follows the schema. Keys are written in the order the schema declares its `properties` in (a `reasoning` key declared before `answer` is written before it), required keys that are not declared come last |
| `output_config.format` (older name `output_format`) | - | `json_schema` | Same path as `response_format` `json_schema`: the answer follows the schema, after the thinking block when thinking is on, streaming or not. Other types, a missing `schema`, an unsupported schema, a forced `tool_choice` or a prefill that does not fit: `400` with the reason |
| `mcp_servers` | - | not supported | `400` |
| `user`, `metadata`, `prompt_cache_key`, `stream_options` | yes | `metadata` | session scope and usage; not an error to leave out |

Order of the steps for one token, as in vLLM's sampler (`logit_bias`, then the penalties, then temperature, `min_p`,
`top_k`, `top_p`): `logit_bias`; repetition penalty; frequency penalty; presence penalty; temperature; `min_p`; `top_k`;
`top_p`; draw. With temperature 0 the largest logit after the penalties wins. A request that sets none of them takes the
plain path: no logits are copied, and tokens and speed are unchanged.

Speculative decoding stays exact: each row of a draft block is judged with the tokens drafted before it, so the output
distribution (sampling) or the tokens (temperature 0) are the ones of the model without drafts. The drafter proposes from
its own unpenalized distribution; a penalty that moves the target away from it lowers the share of accepted drafts, not
the quality. Greedy requests with penalties check the rows of a block one after the other instead of in parallel.

Inkling 2 Mini always thinks before it answers: a request with thinking off (`reasoning_effort` `none`) does not stop it,
the reasoning arrives as `reasoning_content`, and the answer follows after it (about 7 s for a short question).

Tool calls: a call the model writes before it closes its thinking block (`</think>`, `[/THINK]`, or an unclosed block
before a call block) is a call when it is complete, names an offered tool and ends the output. A tag that is only
mentioned, a call that more text follows, a call to a tool that was not offered and a truncated call stay thinking. A
request without tools never gets a call. Ministral's `[THINK]...[/THINK]` is reasoning, like `<think>` for the other families.

### Coding-agent conflict errors (`409`)

When a request with `X-Tona-Client: app` arrives on `/v1/*` while a coding agent holds the GPU exclusively (and `X-Tona-Force: 1` is not set), `tona-server` responds with HTTP `409`, response header `X-Tona-Error-Code: coding_active`, and a protocol-compliant nested error envelope.

OpenAI routes (`/v1/chat/completions`, `/v1/embeddings`):

```json
{
  "error": {
    "message": "Coding agent is active. Answering here unloads the coding model.",
    "type": "conflict_error",
    "code": "coding_active",
    "details": {
      "coding_active": true,
      "coding_model": "coder-iq1_m",
      "coding_project": "my-repo",
      "retry_after_ms": 30000
    }
  }
}
```

Anthropic routes (`/v1/messages`, `/v1/messages/count_tokens`):

```json
{
  "type": "error",
  "error": {
    "type": "conflict_error",
    "code": "coding_active",
    "message": "Coding agent is active. Answering here unloads the coding model.",
    "details": {
      "coding_active": true,
      "coding_model": "coder-iq1_m",
      "coding_project": "my-repo",
      "retry_after_ms": 30000
    }
  }
}
```

`coding_project` is included when the active coding agent supplied `X-Tona-Project`. Retry with header `X-Tona-Force: 1` after user confirmation to unload the coding model and run the app request.
