# Lookback n4 arms: decision rule written before the repeats

Status: plan; results are appended below per arm when the runs are in.

## Question and decision

Does Lookback lower what the user waits for in a long agent session, for Claude Code at the window size the client is
told (100%) and with the client's own compaction pushed out (130%), and for pi? The computed tokens follow the number of
steps an agent takes, so they do not decide.

## Arms and runs

| Compare | Without Lookback | With Lookback |
|---|---|---|
| Claude Code, client told 100% | off, off2, off3, off4 | A1 to A5 |
| Claude Code, client told 130% | D1 to D3 | B1 to B5 |
| pi | off, pi-off2, pi-off3 | C1 to C3 |

Each run is one long session of nine turns on the same files, measured with `scripts/lookback_excess.py` over its server
log and request dumps (refused requests paired out, the script stops when the pairing is not unique).

## Deciding numbers, before the runs are seen

1. Busy seconds of the session (`busy_s`: prefill plus generation seconds the server reports), per arm: median and
   range over its runs.
2. Excess tokens (`excess`: tokens computed again beyond the new client text), per arm: median and range.

A difference counts only when the ranges of the two arms do not overlap. Otherwise the result is "no difference shown".
Seconds to the first token per request (`ttft_per_req`) and the share of requests above 5 s are reported next to them
and do not decide.

## Test conditions

The results section carries `tools/hw_report.py` and `tools/quiet_check.py` output from before and after the runs, and
the number of other programs' CPU threads per run, as AGENTS.md rule 2 asks. The same binary serves all arms.
