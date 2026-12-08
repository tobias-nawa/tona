// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/update_notice.h"

#include <algorithm>
#include <ostream>
#include <string_view>

#include "client/commands/manage_cmd.h"
#include "core/sys.h"
#include "update/activate.h"
#include "update/layout.h"
#include "update/manifest.h"
#include "update/state.h"

namespace tona::client {

namespace {

bool is_suppressed_command(std::string_view cmd) {
    static constexpr std::string_view kSkip[] = {
        "update", "uninstall", "completions", "help", "--help", "-h", "--version", "setup", "top",
    };
    return std::any_of(std::begin(kSkip), std::end(kSkip), [&](std::string_view s) { return cmd == s; });
}

bool has_suppressed_flag(const std::vector<std::string>& args) {
    return std::any_of(args.begin(), args.end(), [](const std::string& a) {
        return a == "--json" || a == "--help" || a == "-h" || a == "--foreground" || a == "--detach";
    });
}

std::string resolve_running_version(const update::Layout& layout, const std::string& running_version) {
    if (!running_version.empty()) return running_version;
    std::string exe_ver = version_of_exe(install::self_exe());
    if (update::is_valid_version(exe_ver)) return exe_ver;
    return update::linked_version(layout, "current");
}

}  // namespace

std::string cached_update_notice(const Env& env, const std::string& running_version) {
    if (!env.release || env.root.empty()) return {};
    const update::Layout layout{env.root};
    const update::StateResult st = update::load_state(layout);
    if (!st.ok || !st.state.checks_enabled || st.state.available_version.empty()) return {};
    const std::string current = resolve_running_version(layout, running_version);
    if (!update::is_newer_version(st.state.available_version, current)) return {};
    return "Update available: v" + st.state.available_version + " - run 'tona update'\n";
}

bool should_suppress_update_notice(const std::vector<std::string>& args, bool err_tty) {
    if (!err_tty || args.empty()) return true;
    if (is_suppressed_command(args[0])) return true;
    if (args[0] == "app" && args.size() >= 2 && args[1] == "url") return true;
    return has_suppressed_flag(args);
}

void maybe_emit_update_notice(const std::vector<std::string>& args, const Env& env, std::ostream& err, bool err_tty,
                              const std::string& running_version) {
    if (should_suppress_update_notice(args, err_tty)) return;
    const std::string notice = cached_update_notice(env, running_version);
    if (!notice.empty()) err << notice;
}

}  // namespace tona::client
