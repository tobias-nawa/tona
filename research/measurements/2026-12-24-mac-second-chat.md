# A second conversation on Metal: auto context and two chats at once (2026-12-24)

Plan: Ornith and Bolt make a further conversation's storage on first use, grow its K and V in steps and give it back
when parked (`engine/backends/metal/slot_kv.h`); the auto context reserves for each further conversation what the
setup counts (`core/memory/seq_kv_terms.h`: its first step of 16,384 cells and its own recurrent state). Check: one
start per model with `TONA_CTX_AUTO=1 --ctx 262144` and `TONA_SEQS=1`, then `=2`, two chat requests at once, the
context and the planned bytes from the start log. Expectation: Bolt keeps the full 262,144 with two (its KV is
small); Ornith loses the second conversation's reserve, about (16,384 cells x 13.4 KB + three recurrent copies) / 13.4
KB per position, 30,000 positions or 12%; the planned total (`VRAM`) the same with one and two. Both answers back.
Duration 2 min. Active tooling: none. Not a speed run.

| Model | Context, one conversation | Context, two | Change | Planned total, one / two | Two answers at once |
|---|---|---|---|---|---|
| Ornith 1.5 35B Q4_K_M | 254,976 | 223,232 | -31,744 (-12.4%) | 25.91 / 25.92 GB | both back |
| Bolt 74B 24 GB | 262,144 | 262,144 | 0 | 24.62 / 25.24 GB | both back |

Read against the plan: as expected. Ornith's second conversation costs 0.43 GB of the working set: its first step
(16,384 cells, 0.22 GB of int8 K and V) and three copies of its DeltaNet state. The setup counts the same terms, so
the setup shows no more than the start gives. Bolt reaches its asked context with and without the second
conversation; the second takes 0.59 GB more (its first step and its Mamba state).

Correctness on the mini models: `tests/test_slots_metal.cpp` (slot 1 cold until used, K and V in steps of 16 over 70
positions give the same logits bit for bit as the full planes, parked slot gives its memory back, `kv_fits` of a cold
slot), `tests/test_mtp_stash_metal.cpp` (A, B, back to A drafts the same picks and logits bit for bit as A alone,
with the same 6 head passes; without the head part 11), `ctest -L gpu` 22 of 22, `tools/backend_mini_check.py
--backend metal` with `TONA_KV_STEP_INIT=8` identical on 9 of 9 models.

Conditions: quiet check before the starts: warning (load average 6.33 right after the mini check, other programs 12.2% of the CPU
threads); after: warning (load average 4.44, other programs 5.1%). Context sizes do not depend on load; they depend on
the GPU memory other programs hold (0.60 GB in all four starts).

## The shared rule for the reserve (`core/memory/second_chat.h`)

Plan: the further conversations' reserve is chosen by `choose_second_chat` with the lone chat's context as the
measure (Metal has no expert slots): the full first step of 16,384 cells, else 8,192, else none, while the lone chat
keeps at least 90% (kContextLossShare) of the context it gets alone. Expectation from the table above: Ornith lands at
8,192 cells and about 231,000 positions (16,384 cost 12.4%), Bolt at 16,384 and 262,144. One start each with
`TONA_SEQS=2`, two chats at once, as above. Duration 1 min.

| Model | Reserve chosen | Context with two | Lone chat alone | Loss | Two answers at once |
|---|---|---|---|---|---|
| Ornith 1.5 35B Q4_K_M | 8,192 cells, together | 231,424 | 254,976 | 9.2% | both back |
| Bolt 74B 24 GB | 16,384 cells, together | 262,144 | 262,144 | 0 | both back |

As expected. The start log names the choice ("second chat: two chats at the same time (reserve 8192 cells; a lone
chat keeps a context of 231424 of 254976)"). Quiet check before: warning (load average 3.73, other programs 5.7% of
the CPU threads); 0.60 GB of GPU memory held by other programs, as in the first starts.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 4.65, 7.35, 5.44
- CPU use by other programs over 0.5 s: 7.5 % of all threads
- sandbox: no
- Commit: `a41a60fdf` (dirty tree)
