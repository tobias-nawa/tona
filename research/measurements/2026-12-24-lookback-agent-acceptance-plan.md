# Lookback on against off with real agent clients, and project memory with a real client (plan, written before the runs)

Date: 2026-12-24. Status: plan; the dry run of the harness and the results are appended below. Replaces the decision rule of
[2026-12-23-lookback-n4-arms-plan.md](2026-12-23-lookback-n4-arms-plan.md) for #1637 (that file measured computed tokens
and busy seconds; here the user's wait and the graded result decide).

## Question and decision

For Claude Code and pi on Inkling 2 Mini (the AMD default model with Lookback on): is a long agent session with Lookback
on (a) not slower for the user, (b) not worse in what it solves and in the rules it keeps, with and without pauses between
turns? Decision: Lookback stays on by default only if all three hold; a failed term is a finding with its numbers and
reopens the default.

## Task set (graded by hidden tests)

`work/tmp/proofs/lb/tasks.py`: nine turns per session in one conversation. Each turn asks the agent to read three of the
repository's own files completely (about 11K to 26K characters each, the same files in the same order in every session,
which grows the context past the client's window as in a real session) and then to implement one small pure function in
`solutions/<name>.py` (roman numerals, run-length coding, durations, bracket check, interval merge, slug, word wrap,
flatten, camel to snake case). The tests are hidden: they sit outside the project folder and run after each turn on the
file. Turn 0 states a working rule for the whole session: every function docstring starts with `[LK-7]`; the task text
adds type hints on all parameters (rule 2). The reference solutions pass all 45 hidden cases (self test).

Per turn the harness records: seconds, hidden cases passed of 5, rule 1 kept (every function has the tag), rule 2 kept
(hints), compactions and `head_changes_without_batch` of Lookback (`/status`), return code. Per session: total seconds,
tasks solved (5 of 5 cases), rules kept of 18, and from the server log and dumps `scripts/lookback_excess.py` (computed
tokens, excess, time to first token per request).

## Size arithmetic

Sessions measured earlier on this binary line (Claude Code, Lookback on, 9 turns, same files): 326, 292, 459 and 329 s,
coefficient of variation about 20%; Lookback off at the 130% client limit 990 s (one run); the n3 line had equal computed
tokens. The one-sided comparison "on is not slower than off by more than 25%" with a paired standard deviation of the log
ratio of 0.25 needs ((1.645 + 0.84) x 0.25 / ln 1.25)^2 = 7.8 pairs per agent. The smaller design that still decides:

- **Stage 1 (4 pairs per agent, 100% client window, no pauses, order alternating on/off, 16 sessions, about 8 min each with
  server start: 2 h 10 min, in stages of at most 40 minutes).** Sign test over the four pairs: on faster or equal in
  4 of 4 and the sum of seconds on at most 1.10 times off: "not slower" holds at the strength the sample allows (one-sided
  p = 0.0625 for 4 of 4: reported as such, not as significance). Stop and report a finding after any two pairs in which
  on is more than 25% slower, or when the 4 pairs sum to more than 1.25 times off.
- **Stage 2 (with pauses, only if stage 1 holds): Claude Code, 3 pairs, 60 s pause between turns (the time Lookback has to
  summarize), 6 sessions of about 16 min: 1 h 35 min.** Same rules.
- **Stage 3 (only if time remains): the 130% client window of the n4 plan for Claude Code, 2 pairs.**
- Quality terms per session pair: tasks solved on minus off at least -1 on average and no pair with -3 or worse; rules
  kept 18 of 18 on every session, or not fewer than off; `head_changes_without_batch` 0 in every status file; 9 of 9 turns
  answered (return code 0, no 400 "prompt is too long"). The counts of solved tasks are small: a difference of one task per
  session is inside the model's own spread, so the sign over the pairs and the totals are reported, not a rate.

## Project memory with a real client (PM1)

`work/tmp/engine-ideas/stages/pm1.sh inkling` with the same binary (it passed on 2026-12-23 with an earlier binary, 2 of 2;
PM1 inkling): chat 1 states a decision with a made-up database name drawn at the start; chat 2 (new session) asks for it.
Arms: on, marker `[tona:no-memory]`, other project, memory off, no chat 1 (guess rate), and the judge chat; Claude Code and
pi; 19 chats, at most 45 min. Pass: both agents answer with the name in `on`, 0 of 6 in the three control arms, 0 of 2 in
`nochat`, entry counts as the plan of that script states. Drop: any leak of the name.

## Conditions

Binary: the frozen rc.9 head of 19:00 (commit named in the result; a copy stays in `/var/tmp/claude/rc9/`). Private
`HOME`, private `TONA_LOOKBACK_CACHE_DIR` and `TONA_DUMP_DIR` per session, free port 8693 (never 8662, 8667, 8668, 8080),
`--ctx 262144` (the engine lowers it to what the card allows; the client window is told that number), dspark drafter.
Started through `ramslot.sh` and `vq.lock`; `tools/hw_report.py` and `tools/quiet_check.py` before and after each stage.
Timing claims need a quiet machine: a stage in which `quiet_check` says "do not measure" or a build runs beside it is
repeated, not read. Clients: `claude` and `pi` as installed on this machine, started with an empty environment
(`env -i`), no user configuration.

## Dry run (harness check, 1 task)

Done before 19:00 with `TURNS=1`: server start, one Claude Code turn, hidden grading, status file. Result below.

## Order of the night (decided 2026-12-24, replaces the stages above; starts after the common check on the frozen head)

Inside the window of the client Lookback can only cost something; its use shows when the chat no longer fits. So:

1. **100% window, 2 pairs per agent** (Claude Code, pi; 8 sessions): the cost question. Both agents within 10% in seconds and
   no task lost: enough. Otherwise 4 pairs per agent.
2. **130% window (`CLIENT_WINDOW_PCT=130`), 3 pairs per agent, Claude Code and pi (12 sessions): this decides.** The client
   is told 1.3 times the window, so it compacts later than our window: with Lookback off the prompt grows past the window and
   the server answers 400 "prompt is too long" (the client must recover); with Lookback on the engine keeps the chat in
   the window itself. Questions: are the rule of turn 0 (`[LK-7]`) and the tasks that stand far back kept, and is the
   session faster than with the client's own compaction? Quality counts more than time: a lost rule or a wrong task in
   2 of the pairs is reported at once, with the reason from the server log and the request dump, not only as a number.
3. **Pauses (60 s between turns), Claude Code, 2 pairs.**
4. **PM1** (project memory).

Together at most 5 hours (starts about 22:00, ends about 03:00); the low-RAM runs (item 3 of this series) follow until the
morning. The stop rules above stay: after any two pairs with on more than 25% slower, stop and report.

## Dry run result (2026-12-24, binary `/var/tmp/claude/rc9/bin-proofs`, base f32ecb62 with uncommitted header moves)

One session, Claude Code, Lookback on, 1 turn (client window 100%, n_ctx 255,963): server start, three files read, task
`roman_to_int` written, hidden tests 5 of 5, rule tag kept, type hints kept, return code 0, 46 s, compactions 0,
`head_changes_without_batch` 0. The harness (start, client call with a private HOME and `env -i`, grading, `/status`
read, summary line) works for Claude Code. Waiting for the RAM slot took 14 minutes (another job held the slot), which is
why the night run starts its sessions through one queue entry per stage, not per session.

## Where it runs (decided 2026-12-24)

Line 3 of the common test on the frozen head (night of 25th to 26th): `work/tmp/proofs/night.sh` runs the stages `w130`,
`w100`, `pause` and `pm1` in the order above, resumable by `session.done` files; `night_sum.py` prints the pairs table and
the sign test per stage and agent. About 300 minutes.

Dry run with pi (same binary and setup, 1 turn): hidden tests 5 of 5, rule tag and type hints kept, return code 0, 25 s,
compactions 0, `head_changes_without_batch` 0. The harness works for both agents.
