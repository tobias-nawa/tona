# Add or retire a model

Tona ships a curated set of models, the right one for each task and hardware class. Open a **Propose a model** issue and wait for the `accepted` label before writing engine code.

## Before you write code

Every proposed model must meet all five criteria.

| Criterion | Requirement |
|---|---|
| Clear user benefit | Beats an offered model on symmetric benchmarks, or fills an open gap (task, language, or hardware class such as 8–12 GB VRAM or 16 GB Mac). |
| Desktop fit | Runs locally on consumer hardware (8–32 GB VRAM PCs or 16–64 GB Macs) at usable decode and prefill rates without datacenter hardware. |
| Everyday license | Passes [licence-policy.md](licence-policy.md#4-models-the-installer-offers-or-downloads). The license text is read from the rights holder. No research-only or evaluation-only license, and no territory exclusion. Official or trusted GGUF pinned with SHA-256. |
| Task readiness | Coding models support tool calling and pass symmetric evaluation across the coding benchmark suites. |
| Named owner | The issue names who implements and maintains the engine path. A model that is only downloaded and run without built-in engine support does not belong in Tona. |

## Technical onboarding checklist

1. **Research prior art and external yardsticks first:** Before writing kernels, follow `research-before-building`: check recent papers (last 12 months), issue trackers, and PRs of llama.cpp, vLLM, SGLang, MLX, and TensorRT-LLM for the exact architecture (attention/GQA/SSM/MoE kernels, speculative drafting, quantization layouts, KV cache tricks). Treat other engines as performance yardsticks to match or beat, never as templates to copy blindly.
2. **Model record:** Add `data/modeldb/models/<id>.json` with primary sources, verified license, architecture, and hardware fit ([data/modeldb/README.md](../../data/modeldb/README.md)).
3. **Self-registering model module and CPU reference:** Add `engine/models/<arch>/` (`module.cmake`, `register.cpp` registering a `ModelDescriptor`, hparams, GGUF binder, FP32 CPU reference oracle, chat format and parser, unit tests with >= 80% line coverage on changed lines). Add `<arch>` to `engine/models/arch.h` and `engine/models/module.cmake` (CMake generates `models_register_all.cpp`, `models_ref_register_all.cpp`, and `models_chat_register_all.cpp` in the build directory), override `MoeModel* as_moe()` on MoE models (dense, vision, and audio models inherit `nullptr`), declare drafter support via `ModelBase::drafters()`, and wire `engine/backends/cpu/register.cpp`.
4. **GPU backends (correctness first):** Implement per-model backend paths under `engine/backends/{hip,cuda,metal}/models/<arch>/`, register supported architectures and modalities in `engine/core/registry.h` (Text, Embed, Vision, Audio), and cross-check against the CPU oracle with `TONA_DETERMINISTIC=1` (`tona-check`: top-1 match, logit deviation, width bit-identity, prefill vs decode, and full-context needle retrieval past any sliding window).
5. **Optimize every backend to its hardware ceiling:** Never stop at a working first port. For each target GPU/Mac backend:
   - Compute the theoretical memory-bandwidth ceiling (`active_bytes / mem_bw`) for both short (~512) and long (~4K+) context and profile every op (`TONA_MEGA_PROF=1` or the backend's profiler).
   - Attack the measured bottlenecks iteratively until hot ops approach the hardware ceiling (following the execution-model matrix in [blueprint.md](../backends/blueprint.md#execution-architecture-megakernel-vs-graph-vs-encoder)): persistent megakernel on HIP/CUDA for high-op-density MoE/SSM/looped decode, graph capture for dense decode, single-command-encoder fusion on Metal, Split-K / WMMA / simdgroup vectorized attention for long context, software-pipelined coalesced quantized matvecs, F16/BF16 small matrices (routers, controllers), MoE expert profiles (`scripts/make_expert_profile.py` -> `toolchain/profiles/<model>.bin`) for VRAM/RAM placement, and fused speculative drafters (MTP / DFlash / DSpark) with **measured per-width `pass_costs()`**.
   - Re-verify `tona-check`, greedy plain-vs-speculative output, and unit tests after every optimization phase.
6. **Symmetric measurements and yardstick check:** Record 3-round quiet speed runs at short (~512) and long (~4K+) context (comparing against Tona's own models and external yardsticks such as llama.cpp/MLX on the same machine and GGUF where relevant) plus symmetric task quality evals (e.g., 32 tool-call JSON + 78 Polyglot coding exercises under identical sampler and context budgets) in `research/measurements/<date>-<model>-<backend>.md` with `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after ([measurement.md](measurement.md)).
7. **Catalog and offer:** Pin the revision and SHA-256 in `toolchain/models.toml`, add the offer card in `data/modeldb/offer.json` (`tools/gen_offer_data.py`), verify cross-file metadata sync with `python3 tools/gates/modeldb_sync.py` and `python3 tools/gates/offer.py`, add the row of its ggml tensor types to `toolchain/model_tensor_types.json` (`tools/gguf_info.py FILE --json --tensors`; `tools/tests/test_backend_weight_types.py` checks it against the weight type list of every GPU backend), and add measured speed anchors under `installer/modules/`.
8. **KV row and setup plan:** Add the model's attention layout and one row per backend to `engine/core/memory/kv_rows.h` (layers that keep a cache, KV heads, head size, cache format, where the cache lives, conversations the backend runs), and its memory profile to `installer/core/model_memory.h`. `engine/backends/cuda/tests/test_setup_plan_matrix.cpp` derives the layout from the model's hyperparameters with the engine's own functions; `installer/tests/test_kv_plan.cpp` checks that the plan fits the card, keeps the expert slots, never shrinks when memory grows, gives a second agent only if both keep 65,536 positions, and never writes less than the engine's planner gives. A model that keeps under 8K of context on a card is not offered there; from 8K to 32K it stays in the list (ranked behind models that keep 32K for coding) with a note that it suits chat and documents, not coding agents. Where the engine plans the context itself, add its planner call to `kv_engine_ctx` in `installer/core/setup/kv_plan.cpp`. A cache format or placement that changes is one line of `kv_rows.h`. Add the model's row to `ModelFormats` (`engine/models/kv_choice.h`): the cache formats it supports on each platform and the one it starts with, each start measured on that platform. `TONA_KV_FORMAT` is one setting for every model; a value the model does not support starts its own default and says so.

## Model lifecycle and offboarding

Models move through four states. Tona never drops a model silently overnight.

| State | Meaning | Transition rule |
|---|---|---|
| `recommended` | Default choice in `tona setup` for a task and hardware class. | Current best model for that task and hardware budget. |
| `supported` | Selectable alternative in setup and client. | Kept when a newer model takes the default, as long as it holds a measurable niche or user demand (language specialty, higher decode rate on a hardware class, or user preference). |
| `deprecated` | Removed from default setup recommendations; existing local weights still run with a deprecation notice. | Set only when the model no longer holds a distinct advantage or demand (or has a license or security issue) and maintenance slows down the engine or backends. Announced in `CHANGELOG.md` and kept for at least one minor release. |
| `removed` | Engine path and catalog entry removed. | Happens in the next major release after the deprecation window. |

## Sharing the work on one model

Several people can bring one model up: one on HIP, one on CUDA, one on Metal, one on the Windows checks. The points to
reach are the standards in [model-status.md](model-status.md) (generated from `data/modeldb/standards.json`); each has a
command or test that verifies it. The state of every point lives in the repository only, in
`data/modeldb/status/<model id>/`: `shared.json` and one file per platform, so two people never edit the same file.

1. **Tracking issue.** The accepted model proposal becomes the tracking issue. Paste the table of
   `python3 tools/model_table.py --model <id>` into it. The issue is for claiming and talking; the files are the state.
2. **Shared work first** (model record, license, catalog pin, CPU reference, chat format, tokenizer). Every platform
   depends on it. The first three are derived and need no entry.
3. **One pull request per platform or part.** It creates or edits only that platform's file, fills `Model work:` in the
   pull request template (points closed, points left open and who can take them), and refreshes the overview with
   `python3 tools/model_table.py --write`.
4. **Claim a point:** comment in the tracking issue, and set the cell to `{"state": "in-work", "ref": "#<issue or pull request>"}`
   in a small pull request. A claim without a pull request or activity for 14 days is freed: a maintainer resets it to
   its earlier state (`missing`, `unproven` or `unknown`) and says so in the issue.
5. **States of a point that is not done:** `missing` is a known gap and links its issue (build it). `unproven` means the
   code has it and the proof is missing: run the command or test in the standard's "How it is verified" column and file
   the result. `unknown` is the state of a cell without an entry: check it first, then set the real state. A point is
   `unproven` only when the audit or a pull request shows the code path; otherwise it stays `unknown`.
   `python3 tools/model_table.py --gaps` lists them.
6. **Close a point:** `done` with evidence, at least one file of the repository (a test, a measurement file, a golden).
   `not-useful` with a reason of a full sentence. Do not write `done` for what no file shows.
7. **Hardware you do not have:** the platform keeps its state (`missing`, `unproven` or `unknown`) in your pull
   request. Name it under `Open points:`. The person who owns that hardware runs the command of the standard and sends the output as a measurement file, or the
   maintainers run it ([backends README](../backends/README.md#tiers)).

What the check does (`python3 tools/gates/modeldb_sync.py`, part of `just lint`): an offered model has `shared.json` and
a file for each platform it is offered on; every cell is well formed (`done` has existing evidence, `in-work` and `missing` have a
reference, `not-useful` has a reason); standards of level `block` must be done. Points of level `report` that are not done are counted apart
by state and listed by `python3 tools/model_table.py --gaps`, not failed. A new standard starts as `report` and becomes `block`
when every model has met it.
