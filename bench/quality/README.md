# Multilingual quality evaluation suite (`bench/quality`)

Symmetric 550-item evaluation across German (`de`), English (`en`), French (`fr`), Spanish (`es`), and Italian (`it`), 110 paired items per language.

## Pillars

1. Knowledge (300 items, 60/lang; `CohereLabs/Global-MMLU` `test`, identical `sample_id`s across DE/EN/FR/ES/IT):
   - European history (`high_school_european_history`, 35)
   - Asian history (`high_school_world_history` Asian subset, 35)
   - American history (`high_school_us_history`, 30)
   - STEM & CS (`college_computer_science`, `high_school_physics`, `high_school_chemistry`, 60)
   - Professional domains (`professional_law`, `professional_medicine`, `high_school_macroeconomics`, 80)
   - Culturally sensitive (`cultural_sensitivity_label == "CS"`, 60)
2. Math reasoning (100 items, 20/lang; `juletxara/mgsm` `test` for DE/EN/FR/ES plus exact 1:1 Italian translations of the same 20 frozen problems in `prompts_math_it.py`).
3. `web_search` calibration, grounded QA & hallucination trap (100 items, 20/lang):
   - Must-search live/volatile queries (25): pass = invokes `web_search(query)` tool.
   - Direct timeless facts (25): pass = answers accurately without unnecessary `web_search`.
   - Grounded 2-turn mock-search QA (30): pass = invokes `web_search`, extracts exact fact from snippets in the target language.
   - Unanswerable hallucination trap (20): pass = invokes `web_search`, recognizes the requested figure is absent, and refuses cleanly instead of fabricating a number.
4. Instruction following & language purity (50 items, 10/lang):
   - 10 verifiable programmatic constraints (bullets, JSON keys, exact sentence count, forbidden/required words, max words, all caps, numbered list, end line, exact headings) plus language-purity check.

## Usage

```sh
# 1. Build the frozen 550-item dataset under work/bench/quality/suite.jsonl (needs pyarrow once)
python3 bench/quality/build_suite.py

# 2. Evaluate any OpenAI-compatible server (resumable; optional --langs filter)
python3 bench/quality/run.py --url http://127.0.0.1:8662 --out work/bench/quality/model_a.jsonl
python3 bench/quality/run.py --url http://127.0.0.1:8662 --langs it --out work/bench/quality/model_a_it.jsonl

# 3. Compare two models with paired 95% block-bootstrap CI
python3 bench/quality/run.py --compare work/bench/quality/model_a.jsonl work/bench/quality/model_b.jsonl

# 4. Run unit tests (no GPU, no network)
python3 -m unittest discover -s bench/quality -p 'test_*.py'
```
