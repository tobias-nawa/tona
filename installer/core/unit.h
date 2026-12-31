// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The systemd user unit of a release installation and the command line of the server. The unit holds one line that
// matters: `<root>/current/bin/tona start --foreground`. That command reads the settings from tona.conf and execs
// tona-server (server_launch), so the unit never changes with a setting or a version, and macOS runs the same start
// from its LaunchAgent.
//
// scripts/tona-service.sh writes the unit of a checkout (the program in work/build/); it keeps the same restart rule:
// no swap, restart on failure at most three times in ten minutes.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tona::install {

struct UnitSpec {
    std::string root;          // install root; the program is <root>/current/bin/tona-server
    std::string model_file;    // first file of the model
    std::string drafter_flag;  // "--mtp" or "--dflash", empty: no drafter
    std::string drafter_file;
    std::string drafter_missing;  // the configured drafter's file when it is not on disk (no flag is set then)
    std::string profile;          // expert profile (TONA_EXPERT_PROFILE)
    std::string prompt_cache;     // folder of the prompt checkpoints (TONA_PROMPT_CACHE)
    std::string api_key_file;     // empty: no key
    std::string host;             // address to listen on; empty: the server default (this PC only)
    int port = 8662;
    int ctx = 262144;
    int seqs = 2;               // 0: not written, the engine offers the model's maximum
    int64_t idle_unload_s = 0;  // TONA_IDLE_UNLOAD_S / --idle-unload; 0: keep weights loaded
    double ram_gb = 0;          // TONA_RAM_GB and, as bytes, MemoryMax
    double vram_gb = 0;
    double prompt_cache_gb = 16;
    bool oea = true;
    bool clock_hold = false;     // TONA_CLOCK_HOLD=1; not set when off
    std::string role_effort;     // empty: off
    std::string priority;        // "work", "balanced", "tona" (TONA_PRIORITY); empty: server default
    std::string backend;         // --backend and TONA_BACKEND of the server; empty: its own choice
    std::string models_catalog;  // optional --models-catalog JSON file listing all installed models for hot-swap
    std::string models_dir;      // --models-dir and TONA_MODELS_DIR so AudioService and hot-swap find models
    int gpu_index = 0;           // discrete GPU index for ROCR_VISIBLE_DEVICES on Linux
    int omp_threads = 6;         // macOS OMP_NUM_THREADS (perf-core count)
};

// The restart rule of the server on every platform: the systemd unit (Restart=on-failure, StartLimitBurst,
// StartLimitIntervalSec, RestartSec) and the supervisor of `tona start --foreground` on macOS and Windows read these
// three numbers. After a crash the server starts again `kRestartDelaySeconds` later; at most `kRestartBurst` starts
// (the first one included) fit into `kRestartWindowSeconds`, then it stays stopped until `tona start`. The pause also
// keeps a GPU that just hung from being reset in a loop.
constexpr int kRestartBurst = 3;
constexpr int kRestartWindowSeconds = 600;
constexpr int kRestartDelaySeconds = 30;

constexpr const char* kUnitName = "tona-server";
constexpr const char* kAgentUnitName = "tona-agent";

// One word of ExecStart or one Environment assignment, quoted where systemd would split or expand it.
// Pass escape_dollar=false for Environment=, where systemd expands % specifiers but not $ variables.
std::string unit_quote(const std::string& s, bool escape_dollar = true);

// Text of ~/.config/systemd/user/tona-server.service for the installation in `root`
std::string render_unit(const std::string& root);

// Text of ~/.config/systemd/user/tona-agent.service for the always-on schedule and notification daemon (#289)
std::string render_agent_unit(const std::string& root);

// How the server is started: the folder, the environment and the argument list (argv[0] is the program)
struct ServerLaunch {
    std::string workdir;
    std::vector<std::pair<std::string, std::string>> env;
    std::vector<std::string> argv;
};

// `macos` picks the platform part of the environment: the GPU selection on Linux, the thread count on a Mac
// `windows`: no ROCm variables, and the program is tona-server.exe
ServerLaunch server_launch(const UnitSpec& u, bool macos, bool windows = false);

// MemoryMax in bytes for a RAM limit in GB (decimal, as TONA_RAM_GB)
long long memory_max_bytes(double ram_gb);

// MemoryHigh in bytes (90% of MemoryMax) so the kernel throttles before the OOM killer fires
long long memory_high_bytes(double ram_gb);

}  // namespace tona::install
