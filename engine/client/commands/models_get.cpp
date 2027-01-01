// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona models get <model>: the download of one model without a screen, for scripts and for tona-app
#include <algorithm>
#include <csignal>
#include <ostream>

#include "client/commands/commands.h"
#include "client/commands/commands_internal.h"
#include "client/commands/help.h"
#include "client/views/format.h"
#include "client/views/text.h"
#include "client/views/ui.h"
#include "core/flow.h"
#include "core/release/licence.h"
#include "core/release/model_fetch.h"

namespace tona::client {

using nlohmann::json;

namespace {

bool take_flag(std::vector<std::string>& args, const std::string& flag) {
    const auto it = std::find(args.begin(), args.end(), flag);
    if (it == args.end()) return false;
    args.erase(it);
    return true;
}

bool installed(const std::vector<install::ModelInfo>& catalog, const std::string& id, const std::string& drafter,
               const std::string& mmproj = "") {
    const auto has_entry = [&](const std::string& eid, bool require_model) {
        return std::any_of(catalog.begin(), catalog.end(), [&](const install::ModelInfo& m) {
            return m.id == eid && (!require_model || m.kind == "model") && m.present;
        });
    };
    if (!has_entry(id, true)) return false;
    if (!drafter.empty() && !has_entry(drafter, false)) return false;
    if (!mmproj.empty() && !has_entry(mmproj, false)) return false;
    return true;
}

// One event per line (NDJSON); the flush is explicit because a program reads the progress through a pipe while the
// download is still blocking, and a buffered stream would hold the lines back
void emit(Io& io, const json& event) { *io.out << event.dump() << '\n' << std::flush; }

json licence_json(const ModelCard& c) {
    return {{"name", c.license_name}, {"url", c.license_url}, {"condition", c.license_note}};
}

void print_licence(const ModelCard& c, std::ostream& out) {
    const auto row = [&](const char* label, const std::string& text) {
        if (!text.empty()) out << "  " << tr(label) << ": " << text << "\n";
    };
    out << c.name << ", " << fdec(c.size_gb) << " GB\n";
    row("ask_licence", c.license_name);
    row("ask_licence_text", c.license_url);
    row("ask_licence_condition", c.license_note);
}

// True when the download may start: --yes, or the user said yes. Without either the licence is shown and nothing is
// fetched; the confirmation is the user's decision (installer/core/licence.h).
bool confirmed(const ModelCard& c, bool yes, bool as_json, Io& io) {
    if (as_json) emit(io, {{"event", "licence"}, {"id", c.id}, {"size_gb", c.size_gb}, {"licence", licence_json(c)}});
    if (yes) return true;
    if (!as_json) print_licence(c, *io.out);
    if (!as_json && io.ask) return io.ask(fill(tr("get_ask"), c.name, fdec(c.size_gb)));
    if (!as_json) *io.err << tr("get_need_yes") << "\n";
    return false;
}

// Ctrl+C or a stop request from a program (tona-app) ends the transfer at the next chunk instead of killing the process
// mid-write: the partial file stays and the next `tona models get` resumes it. The handlers are the old ones again
// after the download.
class StopOnSignal {
public:
    StopOnSignal() {
        install::download_stop() = false;
        old_int_ = std::signal(SIGINT, [](int) { install::download_stop() = true; });
        old_term_ = std::signal(SIGTERM, [](int) { install::download_stop() = true; });
    }
    ~StopOnSignal() {
        std::signal(SIGINT, old_int_);
        std::signal(SIGTERM, old_term_);
    }
    StopOnSignal(const StopOnSignal&) = delete;
    StopOnSignal& operator=(const StopOnSignal&) = delete;

private:
    using Handler = void (*)(int);
    Handler old_int_, old_term_;
};

}  // namespace

int run_models_get(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    const bool yes = take_flag(args, "--yes"), as_json = take_flag(args, "--json");
    if (args.size() != 1) return usage_error(*io.err, "models", "get expects one model");
    const Offer offer = svc.offer();
    const std::string id = install::resolve_model(args[0]);
    if (id.empty()) return *io.err << fill(tr("use_unknown"), args[0]) << "\n", kExitUsage;
    const install::Settings s = load_settings(env);
    const std::string drafter = install::drafter_entry_id(install::default_drafter(id, s), id);
    const std::string mmproj = install::mmproj_entry_id(id);
    if (installed(svc.catalog(), id, drafter, mmproj)) {
        if (as_json)
            emit(io, {{"event", "done"}, {"id", id}, {"already_installed", true}});
        else
            *io.out << fill(tr("get_have"), id) << "\n";
        return kExitOk;
    }
    const ModelCard& card = *offer.find(id);
    if (!confirmed(card, yes, as_json, io)) {
        if (as_json)
            emit(io, {{"event", "needs_confirm"}, {"id", id}});
        else
            *io.err << tr("use_cancelled") << "\n";
        return kExitNeedsConfirm;
    }
    const StopOnSignal stop_on_signal;
    const std::string err = svc.control->download(id, drafter, [&](const std::string& line) {
        if (as_json)
            emit(io, {{"event", "progress"}, {"line", install::printable(line)}});
        else
            // Flush: the download blocks, the lines must show while it runs
            *io.out << install::printable(line) << '\n' << std::flush;
    });
    if (!err.empty() && install::download_stop()) {
        if (as_json)
            emit(io, {{"event", "stopped"}, {"id", id}, {"message", tr("get_stopped")}});
        else
            *io.err << tr("get_stopped") << "\n";
        return kExitFailed;
    }
    if (!err.empty()) {
        if (as_json)
            emit(io, {{"event", "error"}, {"id", id}, {"message", err}});
        else
            *io.err << "tona models get: " << err << "\n";
        return kExitFailed;
    }
    if (as_json)
        emit(io, {{"event", "done"}, {"id", id}});
    else
        *io.out << fill(tr("get_done"), id) << "\n";
    return kExitOk;
}

// tona models rm <model>: the same removal as x on the Models page, with the question and the size it frees
int run_models_rm(std::vector<std::string> args, const Env&, Services& svc, Io& io) {
    const bool yes = take_flag(args, "--yes");
    if (args.size() != 1) return usage_error(*io.err, "models", "rm expects one model");
    const std::string id = install::resolve_model(args[0]);
    if (id.empty()) return *io.err << fill(tr("use_unknown"), args[0]) << "\n", kExitUsage;
    const Offer offer = svc.offer();
    const ModelCard& card = *offer.find(id);
    const std::vector<install::ModelInfo> catalog = svc.catalog();
    if (!installed(catalog, id, "")) return *io.out << fill(tr("rm_absent"), card.name) << "\n", kExitOk;
    if (id == model_id_of_file(catalog, svc.status().model_file))
        return *io.err << tr("msg_cannot_remove") << "\n", kExitFailed;
    if (!yes) {
        if (!io.ask) return *io.err << tr("rm_need_yes") << "\n", kExitNeedsConfirm;
        if (!io.ask(fill(tr("rm_ask"), card.name, fdec(card.size_gb)))) {
            *io.err << tr("use_cancelled") << "\n";
            return kExitNeedsConfirm;
        }
    }
    const std::string err = svc.control->remove(id);
    if (!err.empty()) return *io.err << "tona models rm: " << err << "\n", kExitFailed;
    *io.out << fill(tr("rm_done"), card.name, fdec(card.size_gb)) << "\n";
    return kExitOk;
}

}  // namespace tona::client
