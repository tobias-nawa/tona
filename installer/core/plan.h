// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Settings, recommendation and estimate of the installer. A backend module (module.h) recommends values for its
// hardware and estimates the speed; the front ends (TUI, --yes) only show them and let the user change them.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/hw.h"
#include "offer/offer.h"

namespace tona::install {

// Default idle timeout before unloading weights from VRAM when `idle_unload` is enabled (seconds)
constexpr int64_t kDefaultIdleUnloadS = 300;

// everything the installer decides; written to work/tona.conf (config.h)
struct Settings {
    double ram_gb = 0;   // RAM the engine may use, page cache included (TONA_RAM_GB, MemoryMax)
    double vram_gb = 0;  // VRAM the plans count on: the user's limit, else what is free on the card (TONA_VRAM_GB)
    double vram_total_gb =
        0;               // graphics memory of the card (GB), 0 where unknown or shared with the system (Mac); not saved
    double gpu_gbs = 0;  // GB/s the card reads its own memory at, 0 where unknown; not saved
    double host_link_gbs =
        0;  // GB/s per direction of the card's PCIe link at its best (core/pcie_rate.h), 0: unknown; not saved
    double vram_reserved_gb = 0;    // kept by the driver and firmware (NVIDIA memory.reserved), 0: not known; not saved
    double vram_used_gb = 0;        // held by the programs that are open now (total less free); not saved
    double ram_total_gb = 0;        // the machine's RAM in GB, 0: unknown; not saved (the Mac's plan, metal_apple.cpp)
    double prompt_cache_gb = 16;    // checkpoints on the SSD (TONA_PROMPT_CACHE_GB)
    std::string model;              // entry of toolchain/models.toml (chosen dynamically from hardware fit)
    std::string drafter = "none";   // mtp, dflash or none
    std::string backend;            // backend the server starts with (--backend); empty: the one it picks itself
    std::string effort = "medium";  // default thinking effort
    std::string role_effort;        // effort per role (TONA_ROLE_EFFORT), empty: off
    std::string models_dir;         // custom models folder (TONA_MODELS_DIR); empty: <root>/models
    std::string cache_dir;          // custom prompt cache folder (TONA_CACHE_DIR); empty: <root>/prompt-cache
    std::string model_from;         // existing download to verify and link instead of downloading (not saved)
    // What the user chose on the pages (flow.h). `model` stays the one the server starts with; `models` are all that
    // are downloaded (empty: only `model`).
    std::vector<std::string> models, languages, knowledge_languages;
    std::string use = "desktop";        // "desktop": the user works on this PC, "server": only for Tona (room.h)
    std::string priority = "balanced";  // "work", "balanced", "tona": who has priority in a shortage (room.h)
    int ctx = 262144;                   // context per agent; with ctx_auto the module's plan (TONA_CTX)
    int seqs = 2;                       // parallel agents, 1 to 4 (TONA_SEQS); with agents_auto what the plan counts
    bool agents_auto = true;  // "automatic": the engine offers the model's maximum, a number is the user's limit
    int port = 8662;
    // Flags first in one run: the members sit by size so that the struct has no padding between them
    bool gpu_fp8 =
        false;  // the card has FP8 tensor cores (NVIDIA sm89 and newer): the engine may keep FP8 copies; not saved
    bool vram_headless = false;  // NVIDIA without a screen on the card: the engine reserve is the smaller headless one
    bool vram_limit = false;     // the user chose vram_gb: only then it is written (the engine decides otherwise)
    bool vram_dropped = false;   // this run dropped the limit an older setup had written (not saved: says it once)
    bool languages_known = false;  // the file named the coding languages (TONA_LANGS): none is the answer "None"
    bool documents_known = false;  // the file records whether the document reader was chosen (TONA_DOCUMENTS)
    bool ctx_auto = true;          // "auto": experts pinned first, then the largest context (TONA_CTX_AUTO)
    bool oea = true;               // shared experts of parallel conversations (TONA_OEA_K0=0: off)
    bool clock_hold = false;       // keep the GPU clock up between requests (TONA_CLOCK_HOLD): the user's choice, off
    bool api_key = true;           // key for the API (~/.config/tona/api-key)
    bool service = false;          // service that starts with the login
    bool idle_unload = true;       // unload model weights from VRAM after idle (TONA_IDLE_UNLOAD_S)
    bool unit = true;              // release: write the service unit or login agent (false: --no-service)
    bool shell = true;             // the command tona in ~/.local/bin
    bool modify_path = true;       // with it: put ~/.local/bin on PATH in the shell profiles (shell_path.h)
    bool network = false;          // listen for other PCs (with the key), release installation only
    // Daily check for a new release (state.json of the install root, the same switch as key c in tona); on unless the
    // user says no: one line on the last page asks once. Not saved in tona.conf: state.json holds it.
    bool update_checks = true;
    bool phone_login =
        true;  // Linux release: tona-agent (the phone app helper) starts at every login (a row on the last page)
    bool desktop_launcher = true;  // release: the launcher of `tona app` (a row on the last question page)
};

// Every model that gets downloaded, the one the server starts with first
std::vector<std::string> models_of(const Settings& s);
// True when one of them is the document reader: the settings file records the answer (TONA_DOCUMENTS), so a later setup
// can tell a reader that was left unticked from one that an earlier setup never offered
bool documents_chosen(const Settings& s);

struct Range {
    double lo = 0, hi = 0;
};

// Speed of one model on this machine, for the plan: a range scaled from a measured anchor by this machine's memory
// bandwidths (speed.h). hi == 0: no estimate.
struct Estimate {
    std::string model;            // catalog id the numbers belong to
    Range decode, prefill;        // tok/s: decode (code, at `context_tokens`) and prefill
    uint32_t context_tokens = 0;  // context of the anchor's decode rate
    // Decode and prefill under the chosen settings: each agent's decode rate, all agents together, and prefill at
    // `load_context` tokens per agent. Scaled from the anchor's measured points by the KV cache, expert union, and
    // prefill depth curve; hi == 0 without an estimate.
    Range per_agent, together, prefill_at_load;
    // The same decode rates with only the agent's own prompt in the context (a normal request); per_agent and together
    // are at `load_context`, a full context. hi == 0 when load_context is not above that fill.
    Range per_agent_normal, together_normal;
    int agents = 1;
    uint32_t load_context = 0;
    double width_load = 0;  // half width of per_agent and together
    double width = 0;       // half width of the range, 0.15 = plus or minus 15 %
    // what the estimate used: key (gpu-bandwidth, gpu-size, ram-bandwidth, drive-speed, gpu-experts, ram-experts) and
    // value; describe.cpp names them
    std::vector<std::pair<std::string, double>> inputs;
    std::vector<std::string> unknown;  // keys of the inputs the detection did not find; they widen the range
    std::string anchor;                // "measured on <machine>", the one line of the details
    double load_s = 0;                 // server start until ready (loading, pinning), 0: unknown
    bool pinned = true;                // all experts stay pinned in RAM under these settings
    std::string setup;                 // why there is no estimate, in words (empty with one)
};

// Whether the engine sets the number of conversations itself (no TONA_SEQS is written): the automatic choice where the
// engine offers the model's maximum without it. The CUDA and Metal engines still take one conversation without the
// variable, so there "automatic" writes the planned number.
inline bool engine_picks_agents(const Settings& s) { return s.agents_auto && s.backend == "hip"; }

// The "Parallel agents" choice: automatic first, then a number that is the user's own upper limit.
inline std::vector<std::string> agent_labels(int max) {
    std::vector<std::string> out = {"automatic"};
    for (int i = 1; i <= max; i++) out.push_back(std::to_string(i));
    return out;
}

inline int agent_index(const Settings& s) { return s.agents_auto ? 0 : s.seqs; }

// Moves the choice by `dir` with wrap-around; automatic takes the number the setup recommends for planning.
inline void step_agents(Settings& s, int dir, int max, int recommended) {
    const int n = max + 1;
    const int i = (agent_index(s) + dir % n + n) % n;
    s.agents_auto = i == 0;
    s.seqs = i == 0 ? std::clamp(recommended, 1, max) : i;
}

// note on a choice: warn = it runs badly or not at all like this
struct Note {
    bool warn = false;
    std::string text;
};

// models and drafters from toolchain/models.toml (through tools/get_model.py --list)
struct ModelInfo {
    std::string id, title, kind, license, quality;  // kind: "model" or "drafter"
    std::string first_file;                         // name of the first file (the server gets this one)
    double size_gb = 0;
    bool tested = false;         // runs in the engine and is measured (the installer offers nothing else)
    bool present = false;        // already under work/models/<id>/ and verified
    uint64_t partial_bytes = 0;  // bytes of a download that stopped (finished files and .part files), 0 when present
};
std::vector<ModelInfo> load_catalog(const std::string& repo);

}  // namespace tona::install
