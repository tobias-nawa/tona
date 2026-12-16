// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona setup`: guided setup of Tona. Detects the hardware, asks what the user wants to do, recommends one model per
// task with its measured speed, checks packages and fetches models (SHA-256). In a checkout (developers) it then
// builds, measures a trial run and, on request, sets up the service and the command tona. Without a checkout (users)
// it fetches and verifies the signed release, installs it into ~/.local/share/tona and sets up the systemd user unit
// that starts it. Every choice of the pages also works on the command line (headless.cpp).
#include "setup.h"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/cli_args.h"
#include "core/config.h"
#include "core/exit_codes.h"
#include "core/sys.h"
#include "headless.h"
#include "update/config.h"
#include "update/updater.h"

namespace fs = std::filesystem;

int run_tui(const tona::install::Options& o, const tona::install::Target& target);     // tui.cpp
int dump_pages(const tona::install::Options& o, const tona::install::Target& target);  // tui_dump.cpp

namespace tona::install {

std::string find_setup_repo(const std::string& exe_path, const std::string& install_root, bool release_build) {
    if (release_build || exe_path.empty()) return {};
    if (update::install_root_from_exe(exe_path).has_value()) return {};
    if (!install_root.empty()) {
        update::Layout layout;
        layout.root = install_root;
        if (update::Updater::runs_from_release(layout, exe_path)) return {};
    }
    fs::path dir = fs::path(exe_path).parent_path();
    for (int up = 0; !dir.empty() && up < 8; ++up, dir = dir.parent_path()) {
        std::error_code ec;
        if (fs::exists(dir / "justfile", ec) && fs::exists(dir / "engine" / "CMakeLists.txt", ec) &&
            fs::exists(dir / "toolchain" / "models.toml", ec)) {
            return dir.string();
        }
        if (dir == dir.root_path()) break;
    }
    return {};
}

namespace {

// The repository above the binary only; never current_path(), and never in a release build or release install.
std::string find_repo() {
#ifdef TONA_RELEASE_BUILD
    return {};
#else
    return find_setup_repo(self_exe(), update::install_root(), false);
#endif
}

// Checkout (developer) or release installation: a checkout is used only if one is found and --release is not given
Target make_target(const Options& o) {
    if (o.release || o.repo.empty()) {
        Target t = release_target(o.install_dir);
        const Values saved = read_values(o.conf.empty() ? config_dir() + "/tona.conf" : o.conf);
        const auto saved_dir = [&](const char* key) -> std::string {
            const auto it = saved.find(key);
            return it != saved.end() ? it->second : std::string{};
        };
        const std::string mdir = !o.models_dir.empty() ? o.models_dir : saved_dir("TONA_MODELS_DIR");
        const std::string cdir = !o.cache_dir.empty() ? o.cache_dir : saved_dir("TONA_CACHE_DIR");
        t.models_dir = mdir.empty() ? t.root + "/models" : absolute_dir(mdir);
        t.cache_dir = cdir.empty() ? t.root + "/prompt-cache" : absolute_dir(cdir);
        return t;
    }
    Target t;
    t.repo = fs::canonical(o.repo).string();
    return t;
}

bool has_terminal() {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) != 0 && _isatty(_fileno(stdout)) != 0;
#else
    return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
#endif
}

// The folders the options name must exist; returns an exit code, 0 when they do
int check_paths(Options& o) {
    if (o.repo.empty() && !o.release) o.repo = find_repo();
    std::error_code ec;
    if (!o.repo.empty() && !fs::exists(fs::path(o.repo) / "toolchain/models.toml", ec)) {
        std::fprintf(stderr, "Not an engine repository (no toolchain/models.toml): %s\n", o.repo.c_str());
        return kExitUsage;
    }
    if (o.model_from.empty()) return kExitOk;
    if (!fs::is_directory(o.model_from)) {
        std::fprintf(stderr, "--model-from: not a directory: %s\n", o.model_from.c_str());
        return kExitUsage;
    }
    o.model_from = fs::canonical(o.model_from).string();  // steps run in the repo, so the path must be absolute
    return kExitOk;
}

// A models folder that is, holds, or sits in the install would be wiped with it by `tona uninstall`
int check_models_dir(const Target& t) {
    if (!t.release) return kExitOk;
    const std::string bad = models_dir_conflict(t.root, t.models_dir);
    if (bad.empty()) return kExitOk;
    std::fprintf(stderr, "tona setup: %s; choose another --models-dir\n", bad.c_str());
    return kExitUsage;
}

}  // namespace

int run_setup(const std::vector<std::string>& args) {
    std::vector<const char*> argv = {"tona setup"};
    for (const std::string& a : args) argv.push_back(a.c_str());
    Options o;
    std::string error;
    if (!parse_args(static_cast<int>(argv.size()), argv.data(), o, error)) {
        std::fprintf(stderr, "tona setup: %s\n\n%s", error.c_str(), kUsage);
        return kExitUsage;
    }
    if (o.help || o.help_dev) return std::fputs(o.help_dev ? kUsageDev : kUsage, stdout), kExitOk;
    if (const int bad = check_paths(o)) return bad;
    const Target t = make_target(o);
    if (const int bad = check_models_dir(t)) return bad;
    if (o.dump_pages) return dump_pages(o, t);
    // Plans change nothing: --print, --json and --dry-run need no question and no confirmation
    if (o.print || o.json || o.dry) return run_headless(o, t, true);
    if (o.yes || !o.conf.empty()) return run_headless(o, t, false);
    if (!has_terminal()) {
        std::fprintf(stderr,
                     "no terminal: use tona setup --yes (with --task or --models), --dry-run or --config FILE\n");
        return kExitUsage;
    }
    return run_tui(o, t);
}

}  // namespace tona::install
