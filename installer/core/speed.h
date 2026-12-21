// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Speed of a model on a machine, as a range scaled from one measured anchor. Decode of the MoE models is bound by the
// bytes read per token: dense weights and the experts in GPU memory at its bandwidth, the experts in RAM at the RAM
// bandwidth, the experts left on the drive at its speed. The anchor is a machine where the rate was measured; this
// machine's rate is the anchor's times the ratio of the seconds per token. Each backend module (module.h) describes
// its machine and its anchor; this file holds the shared model.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan.h"

namespace tona::install {

// What the model needs from a machine, in the units of its backend's memory plan
struct Machine {
    double gpu_gbs = 0;    // GB/s the GPU reads its own memory at (0: unknown)
    double units = 0;      // GPU compute units (CUs or cores), for prefill (0: unknown)
    double fast_gb = 0;    // GB of experts GPU memory holds beside the dense weights
    double ram_gb = 0;     // GB of RAM that can hold the experts GPU memory does not (0: none, unified memory)
    double ram_gbs = 0;    // GB/s the CPU reads RAM at (0: unknown)
    double drive_gbs = 0;  // GB/s the drive serves experts at (0: unknown)
    // Behavior of the engine the bandwidths do not show, measured on the anchor's backend (1: none)
    double decode_factor = 1, prefill_factor = 1;
    double short_gb = 0;  // GB of the dense weights that do not fit GPU memory: read from RAM for every token
};

// Bytes of a model, from its parameter counts and file size (the derivation sits next to each table)
struct Traffic {
    double dense_gb = 0;          // read for every token, from GPU memory
    double expert_gb = 0;         // experts read per token
    double experts_gb = 0;        // all experts together
    double kv_bytes_per_pos = 0;  // KV bytes one token reads per position of its context (0: the context costs nothing)
};

// What the user chose: parallel agents and the context each has. One pass of the engine serves every agent one token.
struct Load {
    int agents = 1;
    double context = 0;  // tokens per agent
};

// One measured prefill rate at a prompt depth (tokens) on the anchor machine.
struct PrefillPoint {
    uint32_t context_tokens = 0;
    double prefill_tps = 0;
};

// One measured multi-agent decode rate (per agent) on the anchor machine.
struct AgentPoint {
    int agents = 1;
    uint32_t context_tokens = 0;  // 0: applies at the anchor's context
    double decode_tps = 0;        // measured per-agent tok/s (0: derive scaling from tokens_per_pass)
    double tokens_per_pass = 0;   // optional measured accepted tokens/pass per agent
};

// Linear seconds-per-token prefill model on the anchor machine: s(depth) = base_s + depth_s * depth.
// `base_s` covers O(N) projection/MoE GEMMs and SSM/DeltaNet scans; `depth_s` covers O(N^2) causal attention.
struct PrefillCurve {
    double base_s = 0;
    double depth_s = 0;
    uint32_t min_ctx = 0;
    uint32_t max_ctx = 0;
    bool multi_anchor = false;
};

struct Anchor {
    Machine machine;
    double decode = 0, prefill = 0;             // tok/s measured there
    uint32_t context_tokens = 0;                // context of the decode rate (and default prefill anchor)
    std::string label;                          // "RX 9060 XT 16 GB, Ryzen 9 9950X, 64 GB DDR5-6000"
    double tokens_per_pass = 1.0;               // single-agent accepted tokens/pass (1: no drafter)
    std::vector<PrefillPoint> prefill_anchors;  // optional multi-depth prefill points on `machine`
    std::vector<AgentPoint> agent_anchors;      // optional measured multi-agent decode points on `machine`
};

// Share of the expert reads served by the fast tier when it holds `share` of all experts (0 to 1). The routing is
// skewed: llama.cpp issue 29887 on this model gives 85 % hits at a third of the experts cached and 94 % at two
// thirds (docs/hardware/README.md, step 4); linear between these points.
double hit_rate(double share);

// Seconds of one pass on this machine: dense weights once, the union of the experts the agents route to (it grows with
// the agents, up to all experts), and every agent's KV cache. With one agent and no context this is the bytes of one
// token.
double seconds_per_pass(const Machine& m, const Traffic& t, const Load& load = {});
double seconds_per_token(const Machine& m, const Traffic& t);

// Expected accepted tokens per pass per agent and total verify-pass token width for `agents` concurrent streams
// sharing one BMAX=8 verify pass (engine/core/backend.h), derived from geometric draft acceptance.
double expected_tokens_per_pass(double single_agent_tpp, int agents);
double pass_tokens_for_load(double single_agent_tpp, int agents);

// Per-agent decode throughput (tok/s) on machine `m` under `load`, combining pass-time scaling with measured
// multi-agent anchors (`a.agent_anchors`) or the continuous BMAX=8 tokens-per-pass decay model.
double decode_per_agent_tps(const Anchor& a, const Machine& m, const Traffic& t, const Load& load);

// Fit `s/token = base_s + depth_s * depth` on the anchor machine from `a.prefill_anchors` (or fall back to `a.prefill`
// plus the tiled causal-attention KV-read slope derived from `t.kv_bytes_per_pos` and `a.machine.gpu_gbs`).
PrefillCurve fit_prefill_curve(const Anchor& a, const Traffic& t);

// Depth-dependent prefill time per token (seconds) and throughput (tok/s) on machine `m` at prompt `depth` tokens.
// Returns 0 when the anchor has no valid prefill measurement.
double prefill_seconds_per_token(const Anchor& a, const Machine& m, const Traffic& t, double depth);
double prefill_tps_at_depth(const Anchor& a, const Machine& m, const Traffic& t, double depth);

// Fills decode, prefill, width, unknown and anchor of `e` for `t` on `m`. `same_class`: the machine is of the
// anchor's class (plus or minus 15 %), else plus or minus 30 %. Each unknown input widens the range by 15 points
// (60 at most); an unknown GPU bandwidth gives no estimate (e.setup says so).
void project(const Anchor& a, const Machine& m, const Traffic& t, bool same_class, Estimate& e);

// Fills per_agent and together of `e` for `load`: the anchor's rate (measured at its own context with one agent) times
// the ratio of the pass times. The range widens by 15 points for more than one agent and for a context more than 4
// times away from the anchor's: the further from the measured point, the wider the band.
void project_load(const Anchor& a, const Machine& m, const Traffic& t, const Load& load, Estimate& e);

// "58-78" for a range, one decimal below 10 tok/s
std::string range_text(const Range& r);

}  // namespace tona::install
