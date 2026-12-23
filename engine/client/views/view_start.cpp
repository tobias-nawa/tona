// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Start page (Operation View): active conversations with aligned inline average decode rate, memory meters,
// recent requests, and optional loading progress, log tail, or update notice.
#include <algorithm>
#include <format>

#include "client/server_log.h"
#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::client {

namespace {

constexpr int kShownConversations = 3, kShownRecent = 3;
constexpr int kBarWidth = 20;
constexpr int kCol1 = 9, kCol2 = 12, kCol3 = 8;

bool in_view(const UiState& s, const std::string& project) {
    if (s.project_view == 0) return true;
    return (size_t)s.project_view <= s.projects.size() && s.projects[(size_t)s.project_view - 1] == project;
}

double avg_rate(const std::vector<double>& rates) {
    constexpr size_t kWindowPolls = 480;  // two minutes at four polls per second
    const size_t start = rates.size() > kWindowPolls ? rates.size() - kWindowPolls : 0;
    double sum = 0;
    size_t n = 0;
    for (size_t i = start; i < rates.size(); i++)
        if (rates[i] > 0) sum += rates[i], n++;
    return n ? sum / (double)n : 0;
}

std::string conversation_row(const Conversation& c) {
    std::string state, rate;
    if (c.state == "decode") {
        state = paint_ok("writing"), rate = std::format("{} tok/s", fnum(c.tok_s));
    } else if (c.state == "prefill") {
        state = paint_info("reading");
        rate = std::format("{:.0f}% · {} tok/s", 100 * c.prefill_fraction, fnum(c.prefill_tok_s));
    } else if (c.state == "parked") {
        state = dim("parked");
    } else {
        state = dim("waiting");
    }
    const std::string who = c.agent.empty() ? (c.role.empty() ? "–" : c.role) : c.agent;
    const std::string role = c.role == "auxiliary" || c.role == "subagent" ? " · " + c.role : "";
    return "   " + cell(who, kCol1) + "  " + cell(project_label(c.project) + role, kCol2) + "  " +
           top::fit(state, kCol3) + "  " + rate;
}

void active_rows(const UiState& s, Lines& out) {
    const std::string title = s.project_view == 0 ? "Active" : "Active · " + s.projects[(size_t)s.project_view - 1];
    const double avg = avg_rate(s.rates);
    const std::string right = avg > 0 ? dim("avg " + fnum(avg) + " tok/s") : "";
    out.push_back(lr_line(section_row(title), right, s.width));
    int shown = 0, hidden = 0;
    for (const Conversation& c : s.server.running) {
        if (!in_view(s, c.project)) continue;
        if (shown++ < kShownConversations)
            out.push_back(conversation_row(c));
        else
            hidden++;
    }
    if (shown == 0) out.push_back("   " + dim(tr("now_idle")));
    if (hidden > 0) out.push_back("   " + dim(fill(tr("now_more"), fnum(hidden))));
}

void loading_rows(const UiState& s, Lines& out) {
    out.push_back(section_row(tr("sec_loading")));
    for (const LoadPhase& p : s.server.phases) {
        const std::string mark = p.done ? paint_ok("✓") : paint_info("▸");
        out.push_back("   " + mark + " " + cell(p.name, 26) + "  " + meter(p.fraction, kBarWidth) +
                      std::format("  {:>3.0f}%", 100 * p.fraction));
    }
    if (s.server.phases.empty()) out.push_back("   " + dim(tr("loading_starting")));
}

std::string priority_label(const UiState& s) {
    const std::string prio = s.server.kv_pool.present && !s.server.kv_pool.priority.empty()
                                 ? s.server.kv_pool.priority
                                 : get_value(s.config, "priority");
    if (prio.empty()) return "";
    return "priority " + (prio == "tona" ? std::string("tona") : tr("priority_" + prio));
}

void memory_rows(const UiState& s, Lines& out) {
    const Memory& m = s.server.mem;
    const double gb = 1e9;
    const std::string prio = priority_label(s);
    out.push_back(lr_line(section_row(tr("sec_memory")), prio.empty() ? "" : dim(prio), s.width));
    // A graphics memory the server could not read (no sysfs) gets no row; on unified memory (Apple silicon) the one
    // memory row counts the model's weights and GPU buffers as tona's.
    if (!m.unified && m.vram_total > 0)
        out.push_back("   " + cell("VRAM", kCol1) + "  " + meter(m.vram_used / m.vram_total, kBarWidth) + "    " +
                      std::format("{} / {} GB", fdec(m.vram_used / gb), fdec(m.vram_nominal_gb(), 0)));
    const double tona = m.unified ? m.tona_gpu : m.ram_tona;
    const double used = m.ram_total - m.ram_available, other = std::max(0.0, used - tona);
    out.push_back(
        "   " + cell(m.unified ? "Shared" : "RAM", kCol1) + "  " +
        meter2(m.ram_total > 0 ? tona / m.ram_total : 0, m.ram_total > 0 ? other / m.ram_total : 0, kBarWidth) +
        "    " +
        std::format("tona {} · other {} · free {} GB", fnum(tona / gb), fnum(other / gb), fnum(m.ram_available / gb)));
    const int slots = std::max(s.server.slots, 1);
    // One slot figure: the conversations that run, and the ones the KV pool keeps cold or parked, on this line only
    std::string slots_txt = std::format("{} / {} active", fnum(s.server.conversation_count()), fnum(slots));
    const KvPoolView& kp = s.server.kv_pool;
    if (kp.present) slots_txt += " · " + fill(tr("mem_kv_slots"), fnum(kp.slots_cold), fnum(kp.slots_parked));
    out.push_back("   " + cell("Slots", kCol1) + "  " +
                  meter((double)s.server.conversation_count() / slots, kBarWidth) + "    " + slots_txt);
    if (kp.present)
        out.push_back("   " + cell(tr("mem_kv"), kCol1) + "  " +
                      fill(tr("mem_kv_summary"), fnum(kp.vram_kv_mb), fnum(kp.gtt_kv_mb)));
}

std::string recent_row(const RecentRequest& r) {
    // An unknown agent leaves its own column empty; the project stays in the project column
    const std::string who = r.agent.empty() ? "–" : r.agent;
    const std::string proj = project_label(r.project);
    const std::string toks = std::format("{:>5} tokens", fnum(r.out_tokens));
    const std::string rate = std::format("{:>3} tok/s", fnum(r.tok_s));
    return "   " + dim(clock_hm(r.time)) + "      " + cell(who, kCol2) + "  " + dim(cell(proj, kCol3)) + "  " + toks +
           dim(" · ") + rate;
}

void recent_rows(const UiState& s, Lines& out) {
    out.push_back(section_row(tr("sec_recent")));
    int shown = 0;
    for (auto it = s.server.recent.rbegin(); it != s.server.recent.rend() && shown < kShownRecent; ++it) {
        if (!in_view(s, it->project)) continue;
        out.push_back(recent_row(*it));
        shown++;
    }
    if (shown == 0) out.push_back("   " + dim(tr("recent_none")));
}

void log_rows(const UiState& s, Lines& out, int room) {
    out.push_back(section_row(log_title(s)));
    for (std::string& l : log_tail_rows(s.log, std::max(room - 1, 1), s.width - 3)) out.push_back(std::move(l));
    if (s.log.empty()) out.push_back("   " + dim(tr("log_none")));
}

std::string update_hint(const UpdateInfo& u) {
    if (u.downloading) return fill(tr("update_loading"), u.version, std::format("{:.0f}", 100 * u.fraction));
    if (u.available) return fill(tr(u.security ? "update_ready_security" : "update_ready"), u.version);
    if (u.checking) return tr("update_checking");
    if (!u.message.empty()) {
        if (!u.failed) return u.message;
        return u.message + (u.message.ends_with('.') ? " " : ". ") + tr("update_failed_next");
    }
    return "";
}

void hint_rows(const UiState& s, Lines& out) {
    Lines hints;
    const auto add = [&](const std::string& text, bool bad) {
        for (const std::string& l : wrap_lines(text, s.width - 3)) hints.push_back(bad ? paint_bad(l) : paint_info(l));
    };
    if (s.update.enabled)
        if (const std::string h = update_hint(s.update); !h.empty()) add(h, s.update.failed);
    if (!s.job.empty()) add(s.job, false);
    if (hints.empty()) return;
    out.emplace_back();
    for (const std::string& h : hints) out.push_back(" " + h);
}

}  // namespace

Lines view_start(const UiState& s, int rows) {
    Lines out;
    if (s.server.loading())
        loading_rows(s, out);
    else if (!s.server.error.empty()) {
        // Wrapped, not cut: the end of a refusal says what helps
        for (const std::string& l : wrap_lines(fill(tr("load_failed"), s.server.error), std::max(s.width - 3, 20)))
            out.push_back(" " + paint_bad(l));
        // Not in the log, which it points at. A smaller model helps only against too little memory.
        if (!s.show_log)
            out.push_back(" " + tr(is_memory_error(s.server.error) ? "load_failed_next" : "load_failed_log"));
    } else
        active_rows(s, out);
    out.emplace_back();
    memory_rows(s, out);
    out.emplace_back();
    if (s.show_log) {
        log_rows(s, out, rows - (int)out.size() - 1);
        return out;
    }
    recent_rows(s, out);
    hint_rows(s, out);
    return out;
}

}  // namespace tona::client
