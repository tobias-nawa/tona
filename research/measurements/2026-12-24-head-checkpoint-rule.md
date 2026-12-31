# Head checkpoint after another head (#1637)

Date: 2026-12-24

Question: a prompt that starts cold gets a checkpoint at the start of its last message (the fixed head: system prompt, tools,
first message), which a later conversation of the same client reuses. In a recording the rule held for a 2,300-token head;
heads of 3,200 and 4,100 tokens reused an older 2,800-token checkpoint and computed the rest again.

## Cause (read in the code, `Generator::write_checkpoints`, `prefill_interleave.cpp`)

The floor of that checkpoint was chosen by `from == 0`: nothing reused means the fork's break-even (`fork_min`, 2,048 tokens
of recompute), anything reused means a message in the middle of a conversation (`last_msg_min`, 4,096). A head that starts
with the 2,800 tokens of another head reuses that checkpoint (`from` = 2,800), so it was judged as a speculative checkpoint in
a conversation and needed 2,800 + 4,096 tokens before it got one. Two things follow from the numbers:

| Head | Reused | Adds | Floor before | Floor now | Checkpoint |
|---|---|---|---|---|---|
| 2,800 (cold) | 0 | 2,800 | 2,048 | 2,048 | yes |
| 3,200 | 2,800 | 400 | 4,096 | 2,048 | no (400 tokens, about 0.3 s, under the break-even of a stash and an SSD write) |
| 4,100 | 2,800 | 1,300 | 4,096 | 2,048 | no (about 0.9 s at 1,400 tok/s, under the break-even) |
| 5,000 | 2,800 | 2,200 | 4,096 | 2,048 | before no, now yes |

The 3,200 and 4,100 heads are under the break-even by design: their own checkpoint would save 0.3 to 0.9 s on the first request
of a new conversation of that client and cost a stash and an SSD file. They stay as they are (documented rule, pinned by
`test_head_after_older_head`). The defect was the second row group: a head that adds 2,048 tokens or more over another head's
checkpoint got nothing.

## Change

`head_floor(th, reused, after_fork)`: the fork's floor also applies when the reused tokens came from a fork checkpoint (a
head, not a live conversation or a moving tail or hint checkpoint). A request in the middle of a conversation continues the
live state or a moving checkpoint and keeps the speculative floor. Host test: `test_checkpoint_policy` (red with the old
rule at `pays(5000, 2800, true)`, green with the change); `test_prompt_cache_recovery` and `test_prefill_interleave` stay green.
The long proof with real agents is line 3 of `work/tmp/common-test.md` (checkpoint lines of the server log).
