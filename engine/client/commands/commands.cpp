// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/commands.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <functional>
#include <ostream>
#include <span>

#include "base/io/httplib_include.h"
#include "base/json_safe.h"
#include "client/agents/agent.h"
#include "client/commands/commands_internal.h"
#include "client/commands/help.h"
#include "client/commands/licence_app.h"
#include "client/commands/update_notice.h"
#include "client/detect_cmd.h"
#include "client/reach_http.h"
#include "client/server_log.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/ui.h"
#include "core/flow.h"
#include "core/policy/use_policy.h"
#include "core/release/licence.h"

namespace tona::client {

using nlohmann::json;

namespace {
constexpr size_t kMaxStatusBodyBytes = size_t(2) << 20;  // 2 MiB cap on /status JSON body
std::string busy_message(int waited_s) {
    return std::format("the server accepts connections but did not answer in {} s: it is busy or loading a model",
                       waited_s);
}

}  // namespace

ServerView fetch_server_view(const std::string& url, const std::string& api_key, int read_s) {
    httplib::Client c(url);
    if (url.contains("//127.0.0.1")) fast_refusal(c);
    c.set_connection_timeout(std::chrono::milliseconds(kConnectTimeoutMs));
    c.set_read_timeout(read_s, 0);
    httplib::Headers headers;
    if (!api_key.empty()) headers.emplace("Authorization", "Bearer " + api_key);
    auto res = c.Get("/status", headers);
    if (!res) {
        // Nothing listens: the connection is refused, which is "not running" (the state line says it; an error line
        // next to it only confuses). A connect that times out is a listener with a full queue: busy.
        const Reach reach = reach_of(res, port_of_url(url));
        if (reach == Reach::Silent) {
            ServerView v = parse_status({}, false, busy_message(read_s));
            v.silent = true;
            return v;
        }
        return parse_status({}, false, reach == Reach::Absent ? "" : httplib::to_string(res.error()));
    }
    if (res->status != 200) return parse_status({}, false, "HTTP " + std::to_string(res->status));
    if (res->body.size() > kMaxStatusBodyBytes) return parse_status({}, false, "status response exceeds size limit");
    const json status = tona::safe_json_parse(res->body);
    if (status.is_discarded()) return parse_status({}, false, "answer is not JSON");
    return parse_status(status, true, "");
}

ServerView fetch_server_view_waiting(const std::string& url, const std::string& api_key, int max_s, int window_s,
                                     const std::function<void(const std::string&)>& say) {
    const auto t0 = std::chrono::steady_clock::now();
    bool said = false;
    for (;;) {
        ServerView v = fetch_server_view(url, api_key, window_s);
        const int waited = static_cast<int>(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count());
        if (!v.silent) return v;
        if (waited + window_s > max_s) {
            v.error = busy_message(std::max(waited, window_s));
            return v;
        }
        if (!said && say)
            say(std::format(
                "the server accepts connections but does not answer yet (busy or loading); waiting up to {} s", max_s));
        said = true;
    }
}

int exit_for_no_answer(const httplib::Result& res, int port) {
    return reach_of(res, port) == Reach::Silent ? kExitFailed : kExitServerDown;
}

std::span<const char* const> command_words() {
    static constexpr const char* kWords[] = {
        "status",     "api", "models", "licence",     "license", "accept", "use",  "config", "doctor", "detect",
        "transcribe", "ocr", "cache",  "completions", "log",     "memory", "help", "--help", "-h",
    };
    return kWords;
}

bool is_command(const std::string& word) {
    const auto words = command_words();
    return std::any_of(words.begin(), words.end(), [&](const char* w) { return word == w; });
}

std::span<const char* const> lifecycle_words() {
    static constexpr const char* kWords[] = {"start", "restart", "stop", "autostart", "update", "uninstall"};
    return kWords;
}

bool is_lifecycle(const std::string& word) {
    const auto words = lifecycle_words();
    return std::any_of(words.begin(), words.end(), [&](const char* w) { return word == w; });
}

std::vector<std::string> dispatch_words() {
    std::vector<std::string> out;
    for (const char* w : command_words())
        if (std::string_view(w) != "help" && w[0] != '-') out.emplace_back(w);
    for (const char* w : lifecycle_words()) out.emplace_back(w);
    for (const char* w : agent_names()) out.emplace_back(w);
    for (const char* w : {"app", "backup", "setup"}) out.emplace_back(w);
    return out;
}

std::string usage_text() {
    return "usage: tona [command]\n"
           "\n"
           "  tona                         the control center (without a terminal: tona status); the guided setup\n"
           "                               when nothing is installed yet\n"
           "  tona app [--browser] [--no-open] [--server-only] [--lan] [url]\n"
           "                               open the local chat and notes app in a native window (--browser: open in\n"
           "                               the web browser; --no-open/--server-only: start headless; --lan: allow\n"
           "                               phones on your LAN; url: print the sign-in link)\n"
           "  tona backup create|verify|restore [flags]\n"
           "                               create, verify, or restore an encrypted or zip workspace backup\n"
           "  tona setup                   the guided setup again: models, tasks, options (tona setup --help)\n"
           "  tona start | stop | restart  the server on, off, stop then start\n"
           "  tona status [--json]         server, model, conversations, memory; exit 3 when the server is down\n"
           "  tona api [--show-key] [--json]\n"
           "                               OpenAI and Anthropic endpoints, active model, masked API key (--show-key\n"
           "                               to reveal) and agent quick-start\n"
           "  tona models [--task ID] [--json]\n"
           "                               the models: installed, to download, coming; a task without a model\n"
           "                               is listed as coming with its note (exit 0, nothing is hidden)\n"
           "  tona models get <model> [--yes] [--json]\n"
           "                               download a model: shows its license and size and asks; --json prints one\n"
           "                               event per line (licence, progress, done, error, needs_confirm)\n"
           "  tona licence [model]         Tona (MIT) and third-party licenses; with <model>: that model's license,\n"
           "                               link, condition and the license text stored next to its files\n"
           "  tona accept <model>          show the use policy of a model with its license and record that you\n"
           "                               accept it; the download of such a model does not start before\n"
           "  tona use <model> [--yes] [--no-restart]\n"
           "                               switch the active model without restarting when only the model changes\n"
           "                               (restarts if context or agents change; --yes cuts running conversations\n"
           "                               on restart)\n"
           "  tona config get|set <key> [value] [--yes] [--no-restart] | tona config list\n"
           "                               setting agents or context restarts the server like use\n"
           "  tona doctor [--json]         checks with the fix for each line; exit 5 when one is not ok\n"
           "  tona log [-n LINES]          the last lines of the server log (default 40)\n"
           "  tona detect [--model FILE] [--first N] [--json] <file|->...\n"
           "                               does a text carry the Tona mark? score, tokens, false-positive rate, "
           "verdict\n"
           "  tona transcribe <file|-> [--model ID] [--language CODE] [--format text|json|verbose_json|srt|vtt] "
           "[--diarize] [--out FILE]\n"
           "                               transcribe speech to text via the local server (optional speaker labels)\n"
           "  tona ocr <file> [--format markdown|text|json] [--out FILE] [--language CODE]\n"
           "                               run local OCR on an image or PDF via the local server\n"
           "  tona cache clear|status [--json]\n"
           "                               inspect or clear Lookback's local session summary cache\n"
           "  tona memory [list|on|off|add|delete|sure|adopt] [--all] [--json]\n"
           "                               project memory of the folder you are in: list, switch on or off, edit\n"
           "  tona claude|opencode|junie|pi [dir]   start an agent against the server (project folder optional)\n"
           "  tona update [--yes]          check for a new release, show version and size, ask, install, restart;\n"
           "                               goes back by itself if the new version does not start (--rollback: on "
           "purpose)\n"
           "  tona autostart on|off|status the server starts at login\n"
           "  tona uninstall [--yes] [--models]\n"
           "                               stop, remove the service and the install directory; app data and models\n"
           "                               stay (pass --models to remove models too)\n"
           "  tona completions bash|zsh|fish|powershell\n"
           "                               print shell tab-completion script to stdout\n"
           "  tona --version               version, platform, backend\n"
           "\n"
           "tona <command> --help prints the options of one command\n"
           "\n"
           "exit codes: 0 ok, 1 failed, 2 usage, 3 server down (status), 4 a question and no terminal to ask on (use, "
           "update, uninstall), 5 doctor warnings\n";
}

namespace {

bool has_flag(std::vector<std::string>& args, const std::string& flag) {
    const auto it = std::find(args.begin(), args.end(), flag);
    if (it == args.end()) return false;
    args.erase(it);
    return true;
}

// Value of `--name X`; removes both; empty if absent
std::string take_option(std::vector<std::string>& args, const std::string& name) {
    const auto it = std::find(args.begin(), args.end(), name);
    if (it == args.end() || it + 1 == args.end()) return {};
    const std::string value = *(it + 1);
    args.erase(it, it + 2);
    return value;
}

json conversation_json(const Conversation& c) {
    return {{"agent", c.agent}, {"project", c.project}, {"role", c.role}, {"state", c.state}, {"tok_s", c.tok_s}};
}

// `start_failed`: nothing answers and the log of the last start ends in an error (the reason is in v.error)
std::string state_word(const ServerView& v, bool start_failed = false) {
    if (!v.up) return start_failed ? "failed" : v.silent ? "busy" : "down";
    // A load that failed leaves no model behind: the server answers "unloaded" for the seconds until it ends
    if (!v.error.empty()) return "failed";
    if (v.unloaded) return "unloaded";
    if (v.loading()) return "loading";
    return "running";
}

json status_json(const Env& env, const ServerView& v, const std::string& model_id, const std::string& model_name,
                 bool start_failed) {
    json conversations = json::array();
    for (const Conversation& c : v.running) conversations.push_back(conversation_json(c));
    return {{"server",
             {{"state", state_word(v, start_failed)}, {"url", env.url()}, {"port", env.port}, {"error", v.error}}},
            {"model", {{"id", model_id}, {"name", model_name}, {"file", v.model_file}}},
            {"conversations", conversations},
            {"decode_tok_s", v.total_tok_s()},
            {"load_fraction", v.load_fraction()},
            {"memory_bytes",
             {{"vram_used", v.mem.vram_used},
              {"vram_total", v.mem.vram_total},
              {"ram_total", v.mem.ram_total},
              {"ram_available", v.mem.ram_available},
              {"ram_tona", v.mem.ram_tona},
              {"unified", v.mem.unified},
              {"tona_gpu", v.mem.tona_gpu}}}};
}

// Unified memory: Tona's share of the RAM. A graphics memory the server could not read (total -1, no sysfs) gets no
// line: "-0.0 of -0 GB" said nothing
std::string memory_line(const Memory& m) {
    if (m.unified) return fill(tr("cmd_memory_unified"), fdec(m.tona_gpu / 1e9), fdec(m.ram_nominal_gb(), 0)) + "\n";
    if (m.vram_total <= 0) return "";
    return fill(tr("cmd_memory"), fdec(m.vram_used / 1e9), fdec(m.vram_nominal_gb(), 0), fnum(m.ram_tona / 1e9)) + "\n";
}

// Same rule as the down page and `tona doctor`: a start error counts only while no server of ours answers
std::string failed_start_reason(const ServerView& v, const Env& env, const Env& shown, const Services& svc) {
    if (v.up || shown.port != env.port || !svc.start_error) return {};
    return shorten_error(svc.start_error(), 0);
}

int cmd_status(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    const bool as_json = has_flag(args, "--json");
    if (!args.empty()) return usage_error(*io.err, "status", "unexpected argument '" + args[0] + "'");
    ServerView v = svc.status();
    const Env shown = following_running_server(env);  // the server of before a saved port change keeps its port
    const std::string start_error = failed_start_reason(v, env, shown, svc);
    if (!start_error.empty()) v.error = start_error;
    const std::string id = model_id_of_file(svc.catalog(), v.model_file);
    const Offer offer = svc.offer();
    const ModelCard* card = offer.find(id);
    if (as_json) {
        *io.out << status_json(shown, v, id, card ? card->name : std::string(), !start_error.empty()).dump(2) << "\n";
    } else {
        *io.out << tr("cmd_server") << ": "
                << tr(start_error.empty() ? "cmd_state_" + state_word(v) : "cmd_state_start_failed") << " ("
                << shown.url() << ")\n";
        if (shown.port != env.port) *io.out << fill(tr("cmd_port_saved"), std::to_string(env.port)) << "\n";
        if (!v.error.empty()) *io.out << tr("cmd_error") << ": " << v.error << "\n";
        if (v.up && !v.model_file.empty())
            *io.out << tr("cmd_model") << ": " << (id.empty() ? model_stem(v.model_file) : model_label(offer, id))
                    << "\n";
        if (v.loading()) *io.out << tr("cmd_loading") << ": " << fnum(100 * v.load_fraction()) << "%\n";
        if (v.ready) {
            *io.out << tr("cmd_conversations") << ": " << v.conversation_count() << " (" << tr("conv_writes") << " "
                    << fnum(v.total_tok_s()) << " " << tr("unit_tok_s") << ")\n";
            *io.out << memory_line(v.mem);
        }
    }
    // A failed load ends the server a few seconds later: for a script it is as unusable as one that is down
    return v.up && v.error.empty() ? kExitOk : kExitServerDown;
}

std::string model_state(const ModelRow& r) {
    if (r.section == ModelRow::Section::Coming) return "coming";
    if (r.loaded) return "loaded";
    return r.section == ModelRow::Section::Installed ? "installed" : "to_download";
}

// The task filter of `tona models --task ID`; false (and a message on err) for an id the offer does not know
bool select_task(UiState& s, const std::string& task, std::ostream& err) {
    const auto it =
        std::find_if(s.offer.tasks.begin(), s.offer.tasks.end(), [&](const Task& t) { return t.id == task; });
    if (it != s.offer.tasks.end()) return s.filter.task = (size_t)(it - s.offer.tasks.begin()) + 1, true;
    std::string all;
    for (const Task& t : s.offer.tasks) all += (all.empty() ? "" : ", ") + t.id;
    err << "tona models: unknown task '" << task << "' (known: " << all << ")\n";
    return false;
}

// A model that does not fit the memory of this machine; unknown memory (no budget) counts every model as fitting
bool too_large(const UiState& s, const ModelCard& c) {
    return !c.coming && c.size_gb > 0 && (s.ram_total_gb > 0 || s.vram_total_gb > 0) &&
           model_fit(s, c) == install::list::Fit::TooLarge;
}

json model_json(const UiState& s, const ModelRow& r) {
    const ModelCard& c = *r.card;
    return {{"id", c.id},
            {"name", c.name},
            {"status", c.coming ? "coming" : "available"},
            {"coming_note", c.coming ? c.note : std::string()},
            {"tasks", c.tasks},
            {"state", model_state(r)},
            {"fits", !too_large(s, c)},
            {"partial_bytes", partial_bytes_of(s, c.id)},
            {"size_gb", c.size_gb},
            {"decode_tok_s", c.decode_tok_s},
            {"decode_tok_s_high", c.decode_tok_s_hi},  // > 0: decode_tok_s .. this is an estimate for this machine
            {"speed_context_tokens", c.speed_context},
            {"speed_basis", basis_word(c.speed_basis)},
            {"strong", c.strong}};
}

void print_model_row(const UiState& s, const ModelRow& r, std::ostream& out) {
    const ModelCard& c = *r.card;
    const std::string fit = too_large(s, c) ? ", " + fill(tr("row_too_large"), model_needs_text(s, c)) : "";
    out << (c.id.empty() ? c.name : c.name + " (" + c.id + ")") << "\t" << tr("row_" + model_state(r)) << fit << "\t"
        << (c.size_gb > 0 ? fdec(c.size_gb) + " GB" : "") << (c.coming ? c.note : std::string())
        << (c.decode_tok_s_hi > 0 ? "\t" + fnum(c.decode_tok_s) + "-" + fnum(c.decode_tok_s_hi) + " tok/s" : "")
        << "\n";
}

int cmd_models(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    if (!args.empty() && args[0] == "get") return run_models_get({args.begin() + 1, args.end()}, env, svc, io);
    if (!args.empty() && args[0] == "rm") return run_models_rm({args.begin() + 1, args.end()}, env, svc, io);
    const bool as_json = has_flag(args, "--json");
    const std::string task = take_option(args, "--task");
    if (!args.empty()) return usage_error(*io.err, "models", "unexpected argument '" + args[0] + "'");
    UiState s;
    s.offer = svc.offer(), s.catalog = svc.catalog();
    s.filter.fits_only = false;  // the list shows everything; the screen filters by fit
    if (svc.budget) {
        const install::HwBudget b = svc.budget();
        s.ram_total_gb = b.ram_gb, s.vram_total_gb = b.vram_gb;
    }
    s.loaded_id = model_id_of_file(s.catalog, svc.status().model_file);
    if (!task.empty() && !select_task(s, task, *io.err)) return kExitUsage;
    json out = json::array();
    for (const ModelRow& r : model_rows(s)) {
        out.push_back(model_json(s, r));
        if (!as_json) print_model_row(s, r, *io.out);
    }
    if (as_json) *io.out << out.dump(2) << "\n";
    return kExitOk;
}

// The id of a model by what the user typed: the same names `tona use` and `tona setup --models` take
std::string model_id_arg(const std::string& arg) {
    const std::string id = install::resolve_model(arg);
    return id.empty() ? arg : id;
}

int cmd_licence(const std::vector<std::string>& args, const Env& env, Io& io) {
    if (args.empty() || (args.size() == 1 && (args[0] == "--app" || args[0] == "tona")))
        return *io.out << app_licence_text(env), kExitOk;
    if (args.size() != 1) return usage_error(*io.err, "licence", "expected one model");
    const install::CatalogEntry* e = install::find_entry(model_id_arg(args[0]));
    if (!e) return *io.err << "tona: unknown model '" << args[0] << "' (tona models lists them)\n", kExitUsage;
    *io.out << top::sanitize_terminal_lines(install::licence_text(env.models_dir, *e));  // text of the model repo
    if (const install::UsePolicy p = install::use_policy_of(*e); !p.url.empty())
        *io.out << "\nUse policy: " << p.name << "\n  " << p.url << "\n  tona accept " << e->id
                << " shows it in full and records your acceptance\n";
    return kExitOk;
}

// tona accept: the use policy of a model, shown in full and recorded on a "yes"; without a terminal nothing is accepted
int cmd_accept(const std::vector<std::string>& args, const Env& env, Services& svc, Io& io) {
    if (args.size() != 1) return usage_error(*io.err, "accept", "expected one model");
    const std::string id = model_id_arg(args[0]);
    const install::CatalogEntry* e = install::find_entry(id);
    if (!e) return *io.err << "tona: unknown model '" << args[0] << "' (tona models lists them)\n", kExitUsage;
    const install::UsePolicy policy = install::use_policy_of(*e);
    if (policy.url.empty()) return *io.out << e->id << " has no use policy: nothing to accept\n", kExitOk;
    std::vector<std::string> limitations;
    const Offer offer = svc.offer();  // a copy that outlives the pointer find() returns
    if (const ModelCard* c = offer.find(id))
        for (const std::string& w : c->weak) limitations.push_back("weaker at " + w);
    const install::AcceptIo ui{[&](const std::string& text) { *io.out << text; }, io.ask};
    const std::string err = install::accept_policy(*e, policy, env.models_dir, install::ModelSource{}, limitations, ui);
    if (!err.empty()) return *io.err << "tona: " << err << "\n", kExitFailed;
    *io.out << "recorded: " << e->id << " accepted " << policy.name << "\n";
    return kExitOk;
}

int dispatch_more(const std::string& word, const std::vector<std::string>& rest, const Env& env, Services& svc,
                  Io& io) {
    if (word == "use") return run_use(rest, env, svc, io);
    if (word == "config") return run_config(rest, env, svc, io);
    if (word == "doctor") return run_doctor(rest, env, svc, io);
    if (word == "detect") return run_detect(env, rest, io);
    if (word == "transcribe") return run_transcribe(rest, env, io);
    if (word == "ocr") return run_ocr(rest, env, io);
    if (word == "cache") return run_cache(rest, env, io);
    if (word == "completions") return run_completions(rest, io);
    if (word == "log") return run_log(rest, env, io);
    if (word == "memory") return run_memory(rest, env, io);
    *io.err << "tona: unknown command '" << word << "'\n" << usage_text();
    return kExitUsage;
}

}  // namespace

int run_command(const std::vector<std::string>& args, const Env& env, Services& svc, Io& io) {
    if (answer_help(args, *io.out)) return kExitOk;  // before any parser: help never acts
    if (args.empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h")
        return *io.out << usage_text(), args.empty() ? kExitUsage : kExitOk;
    const std::string& word = args[0];
    const std::vector<std::string> rest(args.begin() + 1, args.end());
    int rc = kExitUsage;
    if (word == "status")
        rc = cmd_status(rest, env, svc, io);
    else if (word == "api")
        rc = run_api(rest, env, svc, io);
    else if (word == "models")
        rc = cmd_models(rest, env, svc, io);
    else if (word == "licence" || word == "license")
        rc = cmd_licence(rest, env, io);
    else if (word == "accept")
        rc = cmd_accept(rest, env, svc, io);
    else
        rc = dispatch_more(word, rest, env, svc, io);
    if (rc != kExitUsage && io.err) maybe_emit_update_notice(args, env, *io.err, io.err_tty, io.running_version);
    return rc;
}

}  // namespace tona::client
