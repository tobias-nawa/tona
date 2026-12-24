// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Options overlay behind `o` (agents, context, room, directory, server) and advanced engine tuning behind `e`.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <functional>
#include <initializer_list>
#include <string_view>
#include <utility>

#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/describe.h"
#include "core/port.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

std::string gb_text(double v) {
    std::string t = std::format("{:g}", std::round(v * 10) / 10);
    return t + " GB";
}

// One row of the advanced settings: label, help, the value as text, and what the arrows and a typed number do
struct AdvRow {
    std::string label, help, value;
    std::function<void(int)> change;     // dir -1 or +1, or a toggle for 0
    std::function<void(double)> number;  // empty: not a number
};

template <typename T>
void cycle(T& v, const std::vector<T>& options, int dir) {
    const auto at = std::find(options.begin(), options.end(), v);
    const int i = at == options.end() ? 0 : static_cast<int>(at - options.begin());
    v = options[static_cast<size_t>((i + dir + static_cast<int>(options.size())) % static_cast<int>(options.size()))];
}

std::vector<int> context_options(const Settings& s, const Limits& l) {
    std::vector<int> o;
    if (l.auto_context) o.push_back(0);
    const std::vector<int>& sizes = l.contexts.empty() ? context_steps() : l.contexts;
    o.insert(o.end(), sizes.begin(), sizes.end());
    if (!s.ctx_auto && std::find(o.begin(), o.end(), s.ctx) == o.end())
        o.insert(std::upper_bound(o.begin() + (l.auto_context ? 1 : 0), o.end(), s.ctx), s.ctx);
    return o;
}

std::vector<std::string> agent_labels(int max) {
    std::vector<std::string> out;
    for (int i = 1; i <= max; i++) out.push_back(std::to_string(i));
    return out;
}

std::string context_label(int ctx) { return ctx == 0 ? "auto" : context_text(ctx); }

std::vector<std::string> context_labels(const std::vector<int>& options) {
    std::vector<std::string> out(options.size());
    std::transform(options.begin(), options.end(), out.begin(), context_label);
    return out;
}

int context_choice(const Settings& s, const std::vector<int>& options) {
    const int want = s.ctx_auto && options.front() == 0 ? 0 : s.ctx;
    const auto at = std::find(options.begin(), options.end(), want);
    return at == options.end() ? 0 : static_cast<int>(at - options.begin());
}

std::string on_off(bool b) { return b ? ui::box(true) + " on" : ui::box(false) + " off"; }

void change_context(Settings& s, const Limits& l, int dir) {
    const std::vector<int> o = context_options(s, l);
    const int n = static_cast<int>(o.size());
    const int next = o[static_cast<size_t>((context_choice(s, o) + dir + n) % n)];
    s.ctx_auto = next == 0;
    if (next > 0) s.ctx = next;
}

int priority_index(Priority p) { return p == Priority::Work ? 0 : p == Priority::Balanced ? 1 : 2; }

Priority priority_at(int i) { return i == 0 ? Priority::Work : i == 1 ? Priority::Balanced : Priority::Tona; }

}  // namespace

// The RAM limit the room choice (use and priority) would give
double Wizard::planned_ram() const { return room_plan(st_.h, server_only_, priority_, s().vram_gb).tona; }

void Wizard::options_changed() {
    if (!target_.release) s().network = false;  // the checkout's scripts do not read a host
    if (s().network) s().api_key = true;        // security: LAN access always requires an API key
    if (!ram_custom_) {
        apply_room(s(), room_plan(st_.h, server_only_, priority_, s().vram_gb), server_only_, priority_);
    } else {
        s().use = use_id(server_only_);
        s().priority = priority_id(priority_);
    }
    resolve_context(st_.module, s());
}

// Options in display order behind `o`
enum class OptRow { Agents, Context, Room, Directory, Login, IdleUnload, Access, Port, ApiKey };

namespace {

// The agents row only where the model runs more than one conversation: a row with one choice does nothing
std::vector<OptRow> option_rows_order(const Limits& lim) {
    std::vector<OptRow> rows = {OptRow::Agents,     OptRow::Context, OptRow::Room, OptRow::Directory, OptRow::Login,
                                OptRow::IdleUnload, OptRow::Access,  OptRow::Port, OptRow::ApiKey};
    if (lim.max_agents < 2) rows.erase(rows.begin());
    return rows;
}

// What the help of a row needs to know about the machine and the choices
struct HelpContext {
    bool key = false;  // the API key is on (it is always on with Network / LAN)
    bool network = false;
    bool release = false;                 // a release installation: the models folder can be changed
    bool one_memory = false;              // unified memory (Mac): no separate graphics memory
    double ram_gb = 0, ram_total_gb = 0;  // what the engine may use, and what is installed
};

std::string option_help(OptRow row, const HelpContext& c) {
    switch (row) {
        case OptRow::Agents:
            return "Each agent gets its own context; idle sessions park in RAM or SSD automatically.";
        case OptRow::Context:
            return std::string("auto picks the largest context that keeps experts pinned in RAM. ") + kContextNowText;
        case OptRow::Room:
            return std::format(
                "How much memory tona may take (now {} of {} RAM). work first leaves most to your programs, tona "
                "first takes most.",
                gb_text(c.ram_gb), gb_text(c.ram_total_gb));
        case OptRow::Directory:
            return c.release ? "Where the downloaded models go (--models-dir). Enter changes the folder. The install "
                               "folder is set with --install-dir."
                             : "In a checkout the models go to work/models of the checkout.";
        case OptRow::Login:
            return "Off by default; tona and tona app start the server automatically when needed.";
        case OptRow::IdleUnload:
            return c.one_memory ? "Frees the memory of the model after idle. Off keeps the model warm for instant "
                                  "replies."
                                : "Frees VRAM after idle. Off keeps the model warm for instant replies.";
        case OptRow::Access:
            return std::format("{} binds 127.0.0.1. Network / LAN binds 0.0.0.0 and requires an API key.",
                               c.one_memory ? "This Mac" : "This PC");
        case OptRow::Port:
            return "Type digits or use the arrows; default 8662.";
        case OptRow::ApiKey:
            break;
    }
    if (!c.key) return "No key: every program on this PC can use the API. Network / LAN needs a key.";
    if (c.network) return "Required for Network / LAN. The key is saved in ~/.config/tona/api-key.";
    return "Programs need the key saved in ~/.config/tona/api-key. Network / LAN requires it.";
}

PortState cached_port_state(int port) {
    static int last_port = 0;
    static std::chrono::steady_clock::time_point at;
    static PortState state = PortState::Free;
    const auto now = std::chrono::steady_clock::now();
    if (port != last_port || now - at > std::chrono::seconds(1)) state = probe_port(port), last_port = port, at = now;
    return state;
}

Element port_value_el(int port, bool here) {
    const PortState state = cached_port_state(port);
    const std::string num = std::format("{}  ", port);
    const std::string status = port_taken(state)          ? std::format("in use → {}", next_free_port(port + 1))
                               : state == PortState::Ours ? "yours (running)"
                                                          : "free";
    if (here) return ui::plain(num + status);
    return hbox({ui::plain(num), port_taken(state) ? ui::warn(status) : ui::good(status)});
}

bool port_key(const Event& e, bool& editing, std::string& edit, int& port) {
    const bool digit =
        e.is_character() && e.character().find_first_of("0123456789") != std::string::npos && e.character().size() == 1;
    if (!editing && !digit) return false;
    if (!editing) return editing = true, edit = e.character(), true;
    if (e == Event::Escape) return editing = false, true;
    if (e == Event::Backspace) return edit.empty() ? (editing = false, true) : (edit.pop_back(), true);
    if (digit) return edit.size() < 5 ? (edit += e.character(), true) : true;
    if (const long n = std::strtol(edit.c_str(), nullptr, 10); n >= 1024 && n <= 65535) port = static_cast<int>(n);
    editing = false;
    return e == Event::Return;
}

}  // namespace

// The cursor of the Options page is on the models folder: its place depends on whether the agents row is shown
bool Wizard::options_on_folder() const {
    const std::vector<OptRow> rows = option_rows_order(limits_now());
    return models_dir_editable() && cursor_ >= 0 && cursor_ < static_cast<int>(rows.size()) &&
           rows[static_cast<size_t>(cursor_)] == OptRow::Directory;
}

Element Wizard::options_body() {
    const Limits lim = limits_now();
    const std::vector<int> ctx = context_options(s(), lim);
    const std::vector<OptRow> rows = option_rows_order(lim);
    const auto is_at = [&](OptRow id) { return rows[static_cast<size_t>(cursor_)] == id; };
    const auto row_el = [&](OptRow id, const std::string& label, Element val) {
        const bool here = is_at(id);
        return ui::highlight(hbox({ui::plain(ui::cursor(here) + ui::pad(label, 20)), std::move(val)}), here);
    };
    const auto toggle_val = [&](OptRow id, bool on, const std::string& note) {
        const std::string head = on_off(on) + "  ";
        return is_at(id) ? ui::plain(head + note) : hbox({ui::plain(head), ui::dim(note)});
    };
    Elements l = {ui::title("Options (defaults pre-selected, Esc to return)"), ui::blank()};
    l.push_back(lim.max_agents > 1 ? row_el(OptRow::Agents, "Parallel agents",
                                            ui::plain(ui::radios(agent_labels(lim.max_agents), s().seqs - 1)))
                                   : ui::dim("One chat answers at a time; more chats take turns and wait in RAM."));
    l.push_back(row_el(OptRow::Context, "Context per agent",
                       ui::plain(ui::radios(context_labels(ctx), context_choice(s(), ctx)))));
    l.push_back(row_el(OptRow::Room, "Room",
                       ui::plain(ui::radios({"work first", "balanced", "tona first"}, priority_index(priority_)))));
    l.push_back(row_el(OptRow::Directory, "Directory", models_dir_value(is_at(OptRow::Directory))));
    l.push_back(install_dir_line());
    l.push_back(row_el(OptRow::Login, "Start at login", toggle_val(OptRow::Login, s().service, "background service")));
    const bool one_memory = st_.match.budget.one_memory;
    l.push_back(row_el(OptRow::IdleUnload, "Unload when idle",
                       toggle_val(OptRow::IdleUnload, s().idle_unload,
                                  one_memory ? "frees memory after idle" : "frees VRAM after idle")));
    l.push_back(row_el(
        OptRow::Access, "Server access",
        ui::plain(ui::radios({one_memory ? "This Mac (127.0.0.1)" : "This PC (127.0.0.1)", "Network / LAN (0.0.0.0)"},
                             s().network ? 1 : 0))));
    l.push_back(row_el(
        OptRow::Port, "Port",
        editing_ && is_at(OptRow::Port) ? ui::plain(edit_ + "_") : port_value_el(s().port, is_at(OptRow::Port))));
    const bool key = s().api_key || s().network;
    const std::string key_note = !key          ? "none, this PC only"
                                 : s().network ? "required for LAN"
                                               : "saved in ~/.config/tona/api-key";
    l.push_back(row_el(OptRow::ApiKey, "API key", toggle_val(OptRow::ApiKey, key, key_note)));
    l.push_back(ui::blank());
    HelpContext help;
    help.key = key, help.network = s().network, help.release = target_.release, help.one_memory = one_memory;
    help.ram_gb = s().ram_gb, help.ram_total_gb = nominal_ram_gb(st_.h);
    for (Element& e : ui::wrap(option_help(rows[static_cast<size_t>(cursor_)], help), 80)) l.push_back(std::move(e));
    l.push_back(ui::dim("Press e for more engine tuning (RAM, VRAM, drafter, effort)."));
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(l);
}

void Wizard::change_option_row(int dir) {
    message_.clear();
    const Limits lim = limits_now();
    switch (option_rows_order(lim)[static_cast<size_t>(cursor_)]) {
        case OptRow::Agents:
            s().seqs = (s().seqs - 1 + dir + lim.max_agents) % lim.max_agents + 1;
            break;
        case OptRow::Context:
            change_context(s(), lim, dir);
            break;
        case OptRow::Room:
            priority_ = priority_at((priority_index(priority_) + dir + 3) % 3);
            ram_custom_ = false;
            break;
        case OptRow::Directory:
            start_models_dir_edit();
            break;
        case OptRow::Login:
            s().service = !s().service;
            break;
        case OptRow::IdleUnload:
            s().idle_unload = !s().idle_unload;
            break;
        case OptRow::Access:
            if (target_.release) {
                s().network = !s().network;
                if (s().network) s().api_key = true;
            } else {
                message_ = "Network / LAN: only with the installed release, not in a checkout.";
            }
            break;
        case OptRow::Port:
            s().port = std::clamp(s().port + dir, 1024, 65535);
            break;
        case OptRow::ApiKey:
            if (s().network && s().api_key)
                message_ = "API key is required when Network access is enabled.";
            else
                s().api_key = !s().api_key;
            break;
    }
    options_changed();
}

bool Wizard::key_options(const Event& e) {
    const std::vector<OptRow> rows = option_rows_order(limits_now());
    const OptRow here = rows[static_cast<size_t>(cursor_)];
    // the two rows with a text field answer first
    const bool typed = here == OptRow::Directory ? key_models_dir(e)
                       : here == OptRow::Port    ? port_key(e, editing_, edit_, s().port)
                                                 : false;
    if (typed) return true;
    if (ui::is_down(e) && cursor_ + 1 < static_cast<int>(rows.size())) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (ui::is_left(e) || ui::is_right(e) || ui::is_space(e)) return change_option_row(ui::is_left(e) ? -1 : 1), true;
    if (e == Event::Character('e'))
        return before_advanced_ = View::Options, view_ = View::Advanced, adv_cursor_ = 0, true;
    if (e == Event::Return || ui::is_back(e)) return view_ = View::Pages, cursor_ = 0, message_.clear(), true;
    return true;
}

namespace {

std::vector<std::string> drafter_choices(const std::string& model) {
    std::vector<std::string> out;
    if (const CatalogEntry* e = find_entry(model)) {
        if (!e->mtp.empty()) out.emplace_back("mtp");
        if (!e->dflash.empty()) out.emplace_back("dflash");
    }
    out.emplace_back("none");
    return out;
}

// The drafter in plain words, not the switch of the engine ("dflash"): a small helper model that makes the chosen model
// answer faster ("mtp" is the helper the model carries itself)
std::string drafter_label(const std::string& drafter, const std::string& model) {
    if (drafter == "none") return "none";
    const offer::ModelCard* c = offer::model_card(model);
    const std::string name = c ? c->name : "this model";
    return drafter == "mtp" ? "helper built into " + name : "small helper model for " + name;
}

// Why the RAM limit is not what the room choice would give: the file from an earlier setup (or an edit) sets it
std::string ram_help(bool custom, double planned_gb, const Settings& s) {
    constexpr const char* base =
        "How much memory the engine may use, page cache included. From 30 GB all Coder experts are pinned in RAM; more "
        "gains nothing.";
    if (!custom) return base;
    return std::format(
        "{} Set by you or an earlier setup; the room choice ({}) would give {:.0f} GB. Changing the "
        "room choice on the options page resets it.",
        base, s.priority, planned_gb);
}

std::vector<AdvRow> engine_rows(Settings& s, const Limits& lim, bool& ram_custom, bool& drafter_custom,
                                double planned_ram_gb) {
    static const std::vector<std::string> efforts = {"low", "medium", "high"};
    const std::vector<std::string> drafters = drafter_choices(s.model);
    const bool has_drafter = drafters.size() > 1;
    const std::vector<int> ctx = context_options(s, lim);
    std::vector<AdvRow> rows = {
        {"Parallel agents",
         "Every agent has its own context; idle agents park in RAM/SSD automatically.",
         ui::radios(agent_labels(lim.max_agents), s.seqs - 1),
         [&s, max = lim.max_agents](int d) { s.seqs = (s.seqs - 1 + d + max) % max + 1; },
         {}},
        {"Context per agent",
         lim.auto_context ? "auto: the largest context that keeps all experts in RAM (full speed)."
                          : "The size this backend is measured with.",
         ui::radios(context_labels(ctx), context_choice(s, ctx)),
         [&s, &lim](int d) { change_context(s, lim, d); },
         {}},
        {"RAM limit of the engine", ram_help(ram_custom, planned_ram_gb, s),
         gb_text(s.ram_gb) + (ram_custom ? std::format(" ({} would give {:.0f} GB)", s.priority, planned_ram_gb) : ""),
         [&s, &ram_custom](int d) { s.ram_gb = std::max(8.0, s.ram_gb + d), ram_custom = true; },
         [&s, &ram_custom](double v) { s.ram_gb = std::max(8.0, v), ram_custom = true; }},
        {"VRAM limit of the engine", "Untouched, the engine takes the free video memory at its start.",
         s.vram_limit ? gb_text(s.vram_gb) : "none (free memory, decided at the start)",
         [&s](int d) { s.vram_gb = std::max(5.5, s.vram_gb + d * 0.5), s.vram_limit = true; },
         [&s](double v) { s.vram_gb = std::max(5.5, v), s.vram_limit = true; }},
        {"Drafter",
         has_drafter ? "Proposes several tokens at once; the model verifies them in one pass."
                     : "This model runs without a separate drafter file.",
         has_drafter ? drafter_label(s.drafter, s.model) : "none",
         [&s, &drafter_custom](int d) {
             const std::vector<std::string> opts = drafter_choices(s.model);
             if (opts.size() > 1) cycle(s.drafter, opts, d), drafter_custom = true;
         },
         {}},
        {"Default thinking effort",
         "medium solved 21 of 23 tasks in 8 min, high 20 of 23 in 38 min "
         "(research/measurements/2026-10-26-effort.md).",
         s.effort,
         [&s](int d) { cycle(s.effort, efforts, d); },
         {}},
    };
    // Unified memory has no VRAM limit of its own (Limits::vram_limit)
    if (!lim.vram_limit) std::erase_if(rows, [](const AdvRow& r) { return r.label == "VRAM limit of the engine"; });
    if (lim.max_agents < 2) std::erase_if(rows, [](const AdvRow& r) { return r.label == "Parallel agents"; });
    return rows;
}

std::vector<AdvRow> option_rows(Settings& s, bool windows) {
    const auto toggle = [](bool& b) { return [&b](int) { b = !b; }; };
    return {
        {"Shared experts (OEA)",
         "Parallel conversations reuse the expert weights they have in common: +4–8% speed with two conversations, "
         "quality within noise. Off only if every output must be independent.",
         on_off(s.oea),
         toggle(s.oea),
         {}},
        {"Subagents think briefly",
         "Subagents answer faster (subagent=low). What that costs in quality is not measured.",
         on_off(!s.role_effort.empty()),
         [&s](int) { s.role_effort = s.role_effort.empty() ? "subagent=low" : ""; },
         {}},
        {"Keep the GPU clock up",
         "After half a second of pause the GPU clock drops, the next answer starts about 0.1 s later. On costs "
         "about +27 W (40 instead of 13 W idle). Separate from Unload when idle, which frees the model.",
         on_off(s.clock_hold),
         toggle(s.clock_hold),
         {}},
        {"Port", "Where the server listens (Anthropic and OpenAI API).", std::to_string(s.port),
         [&s](int d) { s.port = std::max(1024, s.port + d); },
         [&s](double v) { s.port = std::clamp(static_cast<int>(v), 1024, 65535); }},
        {"API key",
         s.network ? "Required while network (LAN) access is enabled."
                   : "Without a key every process on the machine can use the engine. tona and the service pass it on "
                     "themselves.",
         on_off(s.api_key),
         [&s](int) {
             if (!s.network || !s.api_key) s.api_key = !s.api_key;
         },
         {}},
        {"Checkpoints on the SSD",
         "Conversations that no longer fit in RAM go to the SSD and are back at once after a restart.",
         gb_text(s.prompt_cache_gb), [&s](int d) { s.prompt_cache_gb = std::max(1.0, s.prompt_cache_gb + d * 2); },
         [&s](double v) { s.prompt_cache_gb = std::max(1.0, v); }},
        {"Command tona",
         windows ? R"(Adds %LOCALAPPDATA%\tona\current\bin to PATH.)" : "Links the command tona into ~/.local/bin.",
         on_off(s.shell),
         toggle(s.shell),
         {}},
    };
}

bool edit_key(const Event& e, bool& editing, std::string& edit, const AdvRow& row) {
    if (e == Event::Return) {
        std::replace(edit.begin(), edit.end(), ',', '.');
        if (!edit.empty()) row.number(std::strtod(edit.c_str(), nullptr));
        return editing = false, true;
    }
    if (e == Event::Escape) return editing = false, true;
    if (e == Event::Backspace) return edit.empty() ? (editing = false, true) : (edit.pop_back(), true);
    if (e.is_character() && e.character().find_first_of("0123456789.,") != std::string::npos)
        return edit += e.character(), true;
    return true;
}

bool row_key(const Event& e, const AdvRow& row, bool& editing, std::string& edit) {
    const bool change_key = ui::is_left(e) || ui::is_right(e) || ui::is_space(e);
    if (row.change && change_key) return row.change(ui::is_left(e) ? -1 : 1), true;
    const bool digit = e.is_character() && e.character().find_first_of("0123456789") != std::string::npos;
    if (row.number && digit) return editing = true, edit = e.character(), true;
    return false;
}

}  // namespace

int Wizard::advanced_rows() const { return 13; }

Element Wizard::advanced_body() {
    const Limits lim = limits_now();
    std::vector<AdvRow> rows = engine_rows(s(), lim, ram_custom_, drafter_custom_, planned_ram());
    for (AdvRow& r : option_rows(s(), target_.windows)) rows.push_back(std::move(r));
    Elements l = {ui::title("Advanced")};
    for (size_t i = 0; i < rows.size(); i++) {
        const bool here = static_cast<int>(i) == adv_cursor_;
        const std::string value = here && editing_ ? edit_ + "_" : rows[i].value;
        l.push_back(ui::highlight(ui::plain(ui::cursor(here) + ui::pad(rows[i].label, 28) + value), here));
    }
    l.push_back(ui::blank());
    if (adv_cursor_ < static_cast<int>(rows.size()))
        for (Element& w : ui::wrap(rows[adv_cursor_].help)) l.push_back(std::move(w));
    return vbox(l);
}

bool Wizard::key_advanced(const Event& e) {
    const bool used = key_advanced_row(e);
    resolve_context(st_.module, s());  // RAM limit or agent count moves the context of "auto"
    return used;
}

bool Wizard::key_advanced_row(const Event& e) {
    const Limits lim = limits_now();
    std::vector<AdvRow> rows = engine_rows(s(), lim, ram_custom_, drafter_custom_, planned_ram());
    for (AdvRow& r : option_rows(s(), target_.windows)) rows.push_back(std::move(r));
    if (editing_) return edit_key(e, editing_, edit_, rows[adv_cursor_]);
    if (ui::is_down(e) && adv_cursor_ + 1 < static_cast<int>(rows.size())) return ++adv_cursor_, true;
    if (ui::is_up(e) && adv_cursor_ > 0) return --adv_cursor_, true;
    if (row_key(e, rows[adv_cursor_], editing_, edit_)) return true;
    if (ui::is_back(e) || e == Event::Return) return view_ = before_advanced_, true;
    return true;
}

}  // namespace tona::install
