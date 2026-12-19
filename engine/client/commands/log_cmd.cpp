// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona log [-n LINES]: the last lines of the server log, from the same source as the log view of the control center
// (log_source: the file of the background server, else the journal of the unit). No follow mode: the journal and the
// file would need two readers, and `tail -f` or `journalctl -f` do it where it is wanted.
#include <charconv>
#include <ostream>

#include "client/commands/commands_internal.h"
#include "client/commands/help.h"
#include "client/server_log.h"

namespace tona::client {

namespace {

constexpr size_t kDefaultLogLines = 40;
constexpr size_t kMaxLogLines = 5000;

bool parse_count(const std::string& text, size_t& n) {
    unsigned long v = 0;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), v);
    if (r.ec != std::errc() || r.ptr != text.data() + text.size() || v < 1 || v > kMaxLogLines) return false;
    n = v;
    return true;
}

}  // namespace

int run_log(const std::vector<std::string>& args, const Env& env, Io& io) {
    size_t n = kDefaultLogLines;
    if (!args.empty()) {
        if (args[0] != "-n" || args.size() > 2)
            return usage_error(*io.err, "log", "unexpected argument '" + args[0] + "'");
        if (args.size() != 2 || !parse_count(args[1], n))
            return usage_error(*io.err, "log", "-n takes a number from 1 to " + std::to_string(kMaxLogLines));
    }
    const std::vector<std::string> lines = read_server_log(env, n);
    if (lines.empty()) {
        *io.err << "tona log: no log lines yet (" << log_source(env) << ")\n";
        return kExitFailed;
    }
    for (const std::string& l : lines) *io.out << l << "\n";
    return kExitOk;
}

}  // namespace tona::client
