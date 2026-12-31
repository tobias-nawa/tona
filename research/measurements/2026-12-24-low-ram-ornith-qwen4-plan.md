# Ornith and Qwen4 on machines with 16 and 32 GB RAM (plan, written before the runs)

Date: 2026-12-24. Status: plan; results are appended per arm.

## Question and decision

1. May Qwen4 be offered on a PC with 12 or 16 GB VRAM and 32 GB RAM (`offer.json`)? Its per-layer embedding table of
   12.6 GB is read through the page cache and is not counted by the pin budget (`engine/core/memory/budget.h`,
   `mega_experts.cpp`).
2. Is any number the setup shows for these machines wrong (context, RAM use), against what the engine gives?
3. Does 64K of context run as usably as 32K at these RAM limits?

Decision: the offer row stays only if the Qwen4 arms at 32 GB are usable (below); an unusable arm removes Qwen4 from that
row or lowers its context, with the failing term in the record. A shown number that differs from the engine's by more than
3% is a bug and gets an issue.

## Arms and setup

Eight arms named model-RAM-context: Ornith and Qwen4 (Q4_K_M) at 16 GB RAM (limit 10 GB: installed RAM minus 6 GB, the
setup's rule) and 32 GB RAM (limit 26 GB), each with 32K and 64K of context. The server runs in a user scope with
`MemoryMax` (page cache counts) and no swap, `TONA_RAM_GB` set to the limit, Lookback off. Before each start the model
files are evicted from the page cache. Per arm: self-check, then 3 distinct prompts each of 4,000 and 16,000 tokens (code
corpus slices, no prefix reuse), greedy, 128 answer tokens. Recorded per prompt: wall seconds, prefill and decode tok/s
(named as such), bytes read from storage (`/proc/<pid>/io`), major faults and OOM kills of the cgroup; per arm the context
the engine gives (`n_ctx` and the `context:` log line), load time, and the setup's figure (`tona setup --dry-run` with the
same RAM and VRAM) next to it. The 128K arms of the earlier script are not run (not asked).

Usable (set before the run): median decode at least 8 tok/s and median prefill at least 100 tok/s at both depths, no OOM
kill. 64K counts as no worse than 32K when its 16K prompt has at least 85% of the decode and prefill of the 32K arm and
reads at most 1.25 times its bytes.

## Size arithmetic

Prompt tokens per arm 3 x (4,000 + 16,000) = 60,000. At 26 GB the experts of Ornith (25 GB) fit nearly pinned: prefill
about 300 tok/s, 200 s of prompt plus 1 to 3 min cold load, about 8 min per arm. At 10 GB the experts are read from the SSD:
expected 50 tok/s prefill, 20 min per arm. Eight arms: about 4 x 8 + 4 x 20 = 112 min; each arm is its own stage of at
most 40 minutes (`ARM_LIMIT_MIN` 40), the card lock is released between arms. Three prompts per depth: the median and the
range are shown; two arms are called different only when the ranges do not overlap. Expectation (tolerance 15%): at 26 GB
the 64K arm differs from the 32K arm by less than 10% (the cache grows by 0.37 to 0.5 GB); at 10 GB both arms are bound by
the SSD and 64K reads at most 10% more; Qwen4 reads more than Ornith at the same limit because the table takes cache room
from the experts.

STOP: an OOM kill, a failed self-check, or an arm over its limit ends that arm and is a finding; the next arm still runs.

## Smaller form for the common test (decided 2026-12-24)

One pull request and one common test on the frozen head: the run only confirms now. Five arms instead of eight, 2 prompts
per depth (4K and 16K): `ornith-16-64k` (Ornith at 16 GB RAM, the setup's 1x64K), `ornith-32-32k` and `ornith-32-64k`,
`qwen4-32-32k` and `qwen4-32-64k` (Qwen4 is offered only with 32 GB RAM, so no 16 GB arm). About 8 + 20 + 8 + 8 + 8
minutes plus loads: 60 minutes. Same usable rule and the same 64K against 32K rule as above; the shown context is compared
with the given one in every arm. The dropped arms (Ornith 16 GB at 32K, Qwen4 at 16 GB) were never part of an offer.
