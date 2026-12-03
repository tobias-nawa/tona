# Add or retire a model

Tona ships a curated set of models, the right one for each task and hardware class. Open a **Propose a model** issue and wait for the `accepted` label before writing engine code.

## Before you write code

Every proposed model must meet all five criteria.

| Criterion | Requirement |
|---|---|
| Clear user benefit | Beats an offered model on symmetric benchmarks, or fills an open gap (task, language, or hardware class such as 8–12 GB VRAM or 16 GB Mac). |
| Desktop fit | Runs locally on consumer hardware (8–32 GB VRAM PCs or 16–64 GB Macs) at usable decode and prefill rates without datacenter hardware. |
| Everyday licence | Passes [licence-policy.md](licence-policy.md#4-models-the-installer-offers-or-downloads). The licence text is read from the rights holder. No research-only or evaluation-only licence, and no territory exclusion. Official or trusted GGUF pinned with SHA-256. |
| Task readiness | Coding models support tool calling and pass symmetric evaluation across the coding benchmark suites. |
| Named owner | The issue names who implements and maintains the engine path. A model that is only downloaded and run without built-in engine support does not belong in Tona. |

## Technical onboarding checklist

1. **Model record:** Add `data/modeldb/models/<id>.json` with primary sources, verified licence, architecture, and hardware fit ([data/modeldb/README.md](../../data/modeldb/README.md)).
2. **Model module and CPU reference:** Add `engine/models/<arch>/` (hparams, GGUF binder, FP32 CPU reference oracle, chat format and parser, unit tests with >= 80 % line coverage on changed lines) and wire `engine/backends/cpu/register.cpp`.
3. **GPU backends:** Implement the backend paths (`engine/backends/{hip,cuda,metal}/`) and cross-check against the CPU oracle with `TONA_DETERMINISTIC=1` (`tona-check`: top-1 match, logit deviation, width bit-identity, prefill vs decode).
4. **Measurements:** Record symmetric quality and speed runs in `research/measurements/<date>-<model>-<backend>.md` with `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after ([measurement.md](measurement.md)).
5. **Catalog and offer:** Pin the revision and SHA-256 in `toolchain/models.toml`, add the offer card in `data/modeldb/offer.json` (`tools/gen_offer_data.py`, `python3 tools/gates/offer.py`), and add measured speed anchors under `installer/modules/`.

## Model lifecycle and offboarding

Models move through four states. Tona never drops a model silently overnight.

| State | Meaning | Transition rule |
|---|---|---|
| `recommended` | Default choice in `tona setup` for a task and hardware class. | Current best model for that task and hardware budget. |
| `supported` | Selectable alternative in setup and client. | Kept when a newer model takes the default, as long as it holds a measurable niche or user demand (language specialty, higher decode rate on a hardware class, or user preference). |
| `deprecated` | Removed from default setup recommendations; existing local weights still run with a deprecation notice. | Set only when the model no longer holds a distinct advantage or demand (or has a licence or security issue) and maintenance slows down the engine or backends. Announced in `CHANGELOG.md` and kept for at least one minor release. |
| `removed` | Engine path and catalog entry removed. | Happens in the next major release after the deprecation window. |
