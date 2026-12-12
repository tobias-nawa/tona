// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Command-line option parsing, version detection, and top-level action dispatch for tona-server.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#include "base/net.h"
#include "media/audio/types.h"

namespace tona::server {

// Default cap on non-audio JSON request bodies (32 MiB holds a max-size 20 MiB base64 image plus JSON overhead while
// keeping non-audio routes well below the 256 MiB audio upload cap).
inline constexpr size_t kMaxJsonBodyBytes = size_t(32) << 20;

struct ServerOptions {
    std::string model_path;
    std::string host = "127.0.0.1", dflash_path, mtp_path, api_key;
    int port = tona::kDefaultPort;
    int64_t ctx = 16384;
    bool think_default = false;
    std::string backend;  // --backend, else TONA_BACKEND, else "auto"
    // Vision input: on when the model has a tower (an mmproj file next to it or --mmproj); --no-vision opts out
    std::string mmproj_path;
    std::string profile_path;  // --profile expert profile file
    bool vision = true;
    // Multi-model hot-swap catalog (--models-catalog JSON file or --models-dir scan)
    std::string models_catalog_path;
    std::string models_dir;
    // On-demand lifecycle (#291): 0 = never auto-unload, -1 = never auto-exit
    int64_t idle_unload_s = 0;
    int64_t idle_exit_s = -1;
    bool lazy_load = false;
    bool allow_no_auth = false;
    size_t max_audio_bytes = tona::audio::kMaxUploadBytes;
    size_t max_json_body_bytes = kMaxJsonBodyBytes;
    std::string server_version = "dev";
};

enum class CliAction {
    Run,
    Help,
    Version,
    ListBackends,
    UsageError,
};

// Classifies top-level invocations before option parsing (--help/-h, --version/-V, --list-backends, or missing model).
CliAction classify_cli_action(int argc, const char* const* argv);

// Extracts the installed release version from an executable path (.../versions/<ver>/...), else TONA_BUILD_VERSION or
// "dev".
std::string detect_server_version(const char* argv0);
std::string detect_server_version(const char* argv0, std::string_view fallback);

// Prints the tona-server usage summary to `out`.
void print_server_usage(FILE* out);

// Parses options after argv[1] (the model path) into `opt`, initializing defaults from environment variables first.
// Returns 0 on success or exit code 2 on invalid, incomplete, or unknown options. Writes error messages to `*err`
// when non-null, otherwise to stderr.
int parse_server_options(int argc, const char* const* argv, ServerOptions& opt, std::string* err = nullptr);

}  // namespace tona::server
