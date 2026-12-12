// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/cli/server_cli.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <string_view>

#include "base/env.h"

namespace tona::server {

namespace {

int fail_option(std::string* err, const std::string& msg) {
    if (err) {
        *err = msg;
    } else {
        std::fputs(msg.c_str(), stderr);
    }
    return 2;
}

int read_api_key(const std::string& path, std::string& key, std::string* err) {
    std::ifstream f(path);
    std::getline(f, key);
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
    if (key.size() < 16) return fail_option(err, "Key in " + path + " is missing or shorter than 16 characters\n");
    return 0;
}

template <class T>
bool parse_number(const std::string& text, T& out) {
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc() && r.ptr == text.data() + text.size();
}

int bad_value(std::string_view option, const std::string& value, std::string* err) {
    return fail_option(err, std::string(option) + ": \"" + value + "\" is not a number\n");
}

bool is_value_option(std::string_view a) {
    static constexpr std::string_view kValueFlags[] = {
        "--host",    "--port",           "--ctx",        "--dflash",      "--mtp",       "--backend",  "--mmproj",
        "--profile", "--models-catalog", "--models-dir", "--idle-unload", "--idle-exit", "--thinking", "--api-key-file",
    };
    return std::find(std::begin(kValueFlags), std::end(kValueFlags), a) != std::end(kValueFlags);
}

bool apply_bool_flag(std::string_view a, ServerOptions& opt) {
    if (a == "--no-vision") {
        opt.vision = false;
        return true;
    }
    if (a == "--lazy-load") {
        opt.lazy_load = true;
        return true;
    }
    if (a == "--allow-no-auth") {
        opt.allow_no_auth = true;
        return true;
    }
    return false;
}

bool text_option(std::string_view a, const std::string& v, ServerOptions& opt) {
    struct Entry {
        std::string_view flag;
        std::string* target;
    };
    const Entry map[] = {{"--host", &opt.host},
                         {"--dflash", &opt.dflash_path},
                         {"--mtp", &opt.mtp_path},
                         {"--backend", &opt.backend},
                         {"--mmproj", &opt.mmproj_path},
                         {"--profile", &opt.profile_path},
                         {"--models-catalog", &opt.models_catalog_path},
                         {"--models-dir", &opt.models_dir}};
    for (const Entry& e : map) {
        if (a == e.flag) {
            *e.target = v;
            return true;
        }
    }
    return false;
}

int numeric_option(std::string_view a, const std::string& v, ServerOptions& opt, std::string* err) {
    if (a == "--port") return parse_number(v, opt.port) ? 0 : bad_value(a, v, err);
    if (a == "--ctx") return parse_number(v, opt.ctx) ? 0 : bad_value(a, v, err);
    if (a == "--idle-unload")
        return parse_number(v, opt.idle_unload_s) && opt.idle_unload_s >= 0 ? 0 : bad_value(a, v, err);
    if (a == "--idle-exit") return parse_number(v, opt.idle_exit_s) && opt.idle_exit_s >= -1 ? 0 : bad_value(a, v, err);
    return -1;
}

int apply_option(std::string_view a, const std::string& v, ServerOptions& opt, std::string* err) {
    if (text_option(a, v, opt)) return 0;
    if (const int rc = numeric_option(a, v, opt, err); rc >= 0) return rc;
    if (a == "--thinking") {
        if (v == "on") {
            opt.think_default = true;
            return 0;
        }
        if (v == "off") {
            opt.think_default = false;
            return 0;
        }
        return fail_option(err, R"(--thinking: expected "on" or "off", got ")" + v + "\"\n");
    }
    if (a == "--api-key-file") return read_api_key(v, opt.api_key, err);
    return fail_option(err, "unknown option " + std::string(a) + "\n");
}

void load_env_defaults(ServerOptions& opt) {
    const char* env_backend = tona::env::text("TONA_BACKEND");
    opt.backend = env_backend ? env_backend : "auto";
    if (const char* cat = tona::env::text("TONA_MODELS_CATALOG")) opt.models_catalog_path = cat;
    if (const char* dir = tona::env::text("TONA_MODELS_DIR")) opt.models_dir = dir;
    opt.idle_unload_s = std::max<int64_t>(0, tona::env::integer("TONA_IDLE_UNLOAD_S", 0));
    opt.idle_exit_s = std::max<int64_t>(-1, tona::env::integer("TONA_IDLE_EXIT_S", -1));
    opt.lazy_load = tona::env::flag("TONA_LAZY_LOAD");
}

}  // namespace

CliAction classify_cli_action(int argc, const char* const* argv) {
    if (argc >= 2) {
        const std::string_view arg1 = argv[1];
        if (arg1 == "--help" || arg1 == "-h") return CliAction::Help;
        if (arg1 == "--version" || arg1 == "-V") return CliAction::Version;
        if (argc == 2 && arg1 == "--list-backends") return CliAction::ListBackends;
        return CliAction::Run;
    }
    return CliAction::UsageError;
}

std::string detect_server_version(const char* argv0, std::string_view fallback) {
    if (argv0 && *argv0) {
        std::string g = std::filesystem::path(argv0).generic_string();
        std::replace(g.begin(), g.end(), '\\', '/');
        const std::string marker = "/versions/";
        const size_t at = g.rfind(marker);
        if (at != std::string::npos) {
            const size_t start = at + marker.size(), end = g.find('/', start);
            if (end != std::string::npos && end > start) return g.substr(start, end - start);
        }
    }
    return !fallback.empty() ? std::string(fallback) : std::string("dev");
}

std::string detect_server_version(const char* argv0) {
#if defined(TONA_BUILD_VERSION)
    return detect_server_version(argv0, TONA_BUILD_VERSION);
#else
    return detect_server_version(argv0, "");
#endif
}

void print_server_usage(FILE* out) {
    std::fprintf(out,
                 "Tona. Usage: tona-server [MODEL.gguf] [--dflash DRAFTER.gguf | --mtp MTP.gguf] [--host H] [--port P] "
                 "[--ctx N] [--thinking on|off] [--profile FILE] [--api-key-file FILE] [--backend NAME|auto] [--mmproj "
                 "FILE] [--no-vision] [--models-catalog FILE] [--models-dir DIR] [--lazy-load] [--idle-unload S] "
                 "[--idle-exit S] [--allow-no-auth]\n"
                 "       tona-server --list-backends\n"
                 "       tona-server --version\n"
                 "       tona-server --help\n");
}

int parse_server_options(int argc, const char* const* argv, ServerOptions& opt, std::string* err) {
    load_env_defaults(opt);
    opt.model_path.clear();
    int i = 1;
    if (argc >= 2 && argv[1][0] != '-') {
        opt.model_path = argv[1];
        i = 2;
    }
    for (; i < argc;) {
        const std::string_view a = argv[i];
        if (apply_bool_flag(a, opt)) {
            i++;
            continue;
        }
        if (!is_value_option(a)) return fail_option(err, "unknown option " + std::string(a) + "\n");
        if (i + 1 >= argc) return fail_option(err, "option " + std::string(a) + " requires a value\n");
        if (const int rc = apply_option(a, argv[i + 1], opt, err)) return rc;
        i += 2;
    }
    return 0;
}

}  // namespace tona::server
