# Bolt with and without the LiLiCorr drafter, by card size (calculation)

Date: 2026-12-24. Kind: calculation from the plan and the price model, not a new measurement. Decode rates.

## Question

Does the Bolt start need a variant without the drafter for small cards, since the drafter file takes about 1 GB of VRAM?

## Plan

Scope: the cache rule's choice at 262,144 requested cells, 1 agent, on cards with 8, 12, 16 and 24 GB. Inputs: the shipped Bolt file numbers (`installer/core/setup/bolt_files.h`), the CUDA price with the Bolt expert miss curve, 448 GB/s card memory, 10 GB/s host read, 8 GB/s copy, the engine's start reserve of 1.07 GB plus the drafter reserve of 0.99 GB (`nh_draft_plan.h`). Expectation: the model reproduces the two measured decode points (24 GB card 178 tok/s on code, 8 GB card 19.4 tok/s) within 5%. It does at both points.

## Result

| Card | Drafter on | Drafter off | Reading |
|---|---|---|---|
| 8 GB | context 262,144, hot 64K, 13 slots, 18.0 tok/s | context 240K, 16 slots, 18.4 tok/s | tie, keep the drafter |
| 12 GB | context 238K, 54 slots, 30.1 tok/s | context 262,144, 66 slots, 26.6 tok/s | drafter +13% |
| 16 GB | context 262,144, 116 slots, 49.1 tok/s | 130 slots, 34.1 tok/s | drafter +44% |
| 24 GB | context 117K, 496 slots, 172 tok/s | context 262,144, 496 slots, 49 tok/s | drafter 3.5x |

## Decision

The engine needs no variant without the drafter for Bolt: the drafter pays on 12 GB and up and is a tie on 8 GB, where the extra reserve costs 3 slots and the cache rule trades them for a smaller hot head at the same speed. The setup counts the same reserve as the engine (`nh_drafter_reserve`), so the shown context is the one the start gives.

On 24 GB the context stops at 117K because a chat that fills 262,144 cells would run at about a third of the speed of the whole-cache placement at that length (24.9 to 31.7 ms against 8.2 ms per token), which the full-chat rule of the cache choice does not allow.
