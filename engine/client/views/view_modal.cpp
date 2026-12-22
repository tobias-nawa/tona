// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The dialogs drawn over a page: ask before switching, restarting or updating (and say which conversations are
// affected), and the Close dialog
#include <algorithm>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"
#include "core/policy/use_policy.h"

namespace tona::client {

namespace {

constexpr int kDialogInner = 66;

std::string conversation_line(const Conversation& c) {
    const std::string who = c.agent.empty() ? "–" : c.agent;
    const std::string what = c.state == "decode" ? tr("conv_writes_now") : tr("conv_reads");
    return "  " + cell(who, 10) + " " + cell(project_label(c.project), 16) + " " + what;
}

std::string title_for(const UiState& s) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    switch (s.ask) {
        case Ask::SwitchModel:
            return fill(tr("ask_switch_title"), c ? c->name : s.ask_arg);
        case Ask::Restart:
            return tr("ask_restart_title");
        case Ask::Update:
            return fill(tr("ask_update_title"), s.update.version);
        case Ask::Remove:
            return fill(tr("ask_remove_title"), c ? c->name : s.ask_arg);
        case Ask::StopServer:
            return tr("ask_stop_title");
        case Ask::Download:
            return fill(tr("ask_download_title"), c ? c->name : s.ask_arg);
        case Ask::Recommendation:
            return tr("ask_rec_title");
        case Ask::LeaveSettings:
            return tr("ask_leave_title");
        case Ask::None:
            break;
    }
    return "";
}

// What the target needs, in the words of its row and detail pane: the size, and where it sits on this machine
std::string switch_memory_line(const UiState& s) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    if (!c || c->size_gb <= 0) return "";
    const install::list::Fit fit = model_fit(s, *c);
    const std::string where = fit == install::list::Fit::TooLarge
                                  ? fill(tr("ask_switch_toolarge"), model_needs_text(s, *c))
                                  : install::list::fit_words(fit);
    return fill(tr("ask_switch_memory"), fdec(c->size_gb), where);
}

std::string effect_for(const UiState& s) {
    switch (s.ask) {
        case Ask::SwitchModel:
            return s.loaded_id.empty() ? tr("ask_switch_effect_none") : fill(tr("ask_switch_effect"), loaded_name(s));
        case Ask::Restart:
            return tr("ask_restart_effect");
        case Ask::Update:
            return tr("ask_update_effect");
        case Ask::StopServer:
            return tr("ask_stop_effect");
        case Ask::Remove: {
            const ModelCard* c = s.offer.find(s.ask_arg);
            return fill(tr("ask_remove_effect"), fdec(c ? c->size_gb : 0));
        }
        case Ask::Download: {
            const ModelCard* c = s.offer.find(s.ask_arg);
            return fill(tr("ask_download_effect"), fdec(c ? c->size_gb : 0));
        }
        case Ask::Recommendation:
            return tr("ask_rec_effect");
        case Ask::LeaveSettings:
            return tr("ask_leave_effect");
        case Ask::None:
            break;
    }
    return "";
}

// The release notes: control characters replaced (the text is drawn into a terminal), each line wrapped to the dialog
// width (box_lines would cut it), at most `max_rows` rows; "…" marks what is left out
Lines changelog_lines(const std::string& text, size_t max_rows) {
    Lines rows;
    bool cut = false;
    std::string line;
    const auto flush = [&] {
        // Blank lines of the Markdown source would only use up the few rows
        for (std::string& w : wrap_lines(line, kDialogInner - 4)) {
            if (w.empty()) continue;
            if (rows.size() < max_rows)
                rows.push_back("  " + w);
            else
                cut = true;
        }
        line.clear();
    };
    for (const char c : text) {
        if (c == '\n')
            flush();
        else
            line += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    if (!line.empty()) flush();
    if (cut) rows.emplace_back("  …");
    return rows;
}

// What the server holds (its weights and buffers, the main memory of its config) and, apart from it, what is in use on
// the card as a whole: the rest of the used graphics memory belongs to other programs and stays when the server stops.
// On shared memory (Apple silicon) the one figure the model holds there (view_start.cpp, memory_rows).
Lines close_memory_lines(const Memory& m) {
    if (m.unified) return {fill(tr("close_memory_unified"), fdec(m.tona_gpu / 1e9))};
    Lines out{fill(tr("close_memory"), fdec(m.tona_gpu / 1e9), fdec(m.ram_tona / 1e9))};
    if (m.vram_total > 0)
        out.push_back(fill(tr("close_in_use"), fdec(m.vram_used / 1e9), fdec(m.vram_nominal_gb(), 0)));
    return out;
}

bool affects_conversations(Ask ask) {
    return ask != Ask::Remove && ask != Ask::Download && ask != Ask::None && ask != Ask::Recommendation &&
           ask != Ask::LeaveSettings;
}

// The five values key z proposes, each as "now -> proposed" when it changes
Lines recommendation_lines(const UiState& s) {
    const Config proposed = with_recommendation(s.config, s.recommendation);
    Lines out;
    for (const std::string& key : recommendation_keys()) {
        const SettingSpec* spec = find_setting(key);
        const std::string unit = spec && !spec->unit.empty() ? " " + spec->unit : "";
        const std::string now = get_value(s.config, key), next = get_value(proposed, key);
        std::string line = "  " + cell(tr("set_" + key), 18);
        if (now != next) line += now + " → ";
        line += next;
        if (next != "auto") line += unit;  // "auto GB" is not a value
        out.push_back(std::move(line));
    }
    return out;
}

// Licence name, link and the one line of a condition, before the download starts. Enter on this dialog is the user's
// confirmation: the licences Tona offers need no separate acceptance click (installer/core/licence.cpp).
Lines licence_dialog_lines(const UiState& s) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    Lines out;
    if (!c || c->license_name.empty()) return out;
    const auto add = [&](const char* label, const std::string& text) {
        if (text.empty()) return;
        const Lines w = wrap_lines(text, kDialogInner - 15);  // 2 indent, 11 label, 1 border
        for (size_t i = 0; i < w.size(); i++) out.push_back("  " + cell(i ? "" : tr(label), 11) + w[i]);
    };
    add("ask_licence", c->license_name);
    add("ask_licence_text", c->license_url);
    add("ask_licence_condition", c->license_note);
    add("ask_policy", c->policy_name);
    add("ask_policy_text", c->policy_url);
    add("ask_policy_accept", c->policy_url.empty() ? "" : "tona accept " + c->id);
    return out;
}

}  // namespace

Lines dialog_confirm(const UiState& s) {
    Lines body{""};
    const std::vector<Conversation> running = running_conversations(s);
    if (affects_conversations(s.ask) && !running.empty()) {
        body.push_back(tr("ask_running"));
        for (const Conversation& c : running) body.push_back(conversation_line(c));
        body.emplace_back("");
    } else if (affects_conversations(s.ask)) {
        body.push_back(tr("ask_none_running"));
    }
    if (s.ask == Ask::Update) {
        body.push_back(fill(tr("ask_update_size"), fdec(s.update.download_mb)));
        for (std::string& l : changelog_lines(s.update.changelog, 8)) body.push_back(std::move(l));
    }
    for (std::string& l : wrap_lines(effect_for(s), kDialogInner - 2)) body.push_back(std::move(l));
    if (s.ask == Ask::SwitchModel) {
        for (std::string& l : wrap_lines(switch_memory_line(s), kDialogInner - 2)) body.push_back(std::move(l));
    }
    if (s.ask == Ask::Download) {
        body.emplace_back("");
        for (std::string& l : licence_dialog_lines(s)) body.push_back(std::move(l));
    }
    if (s.ask == Ask::Recommendation) {
        body.emplace_back("");
        for (std::string& l : recommendation_lines(s)) body.push_back(std::move(l));
    }
    body.emplace_back("");
    if (s.ask == Ask::LeaveSettings) {
        std::string keys = bold("Enter") + " " + tr("k_save_leave") + "   ";
        keys += bold("d") + " " + tr("k_leave") + "   " + bold("Esc") + " " + tr("k_stay");
        body.push_back(keys);
    } else
        body.push_back(bold("Enter") + " " + tr("k_do") + "   " + bold("Esc") + " " + tr("k_cancel"));
    return box_lines(title_for(s), body, kDialogInner);
}

Lines policy_lines(const UiState& s) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    Lines out;
    if (!c) return out;
    std::vector<std::string> limits;
    limits.reserve(c->weak.size());
    for (const std::string& w : c->weak) limits.push_back("weaker at " + w);
    std::vector<std::string> paragraphs = install::policy_notice({c->policy_name, c->policy_url, "", ""}, limits);
    paragraphs.emplace_back("");
    switch (s.policy.state) {
        case PolicyView::State::Loading:
            paragraphs.push_back(tr("policy_loading"));
            break;
        case PolicyView::State::Failed:
            paragraphs.push_back(tr("policy_failed"));
            break;
        case PolicyView::State::Ready:
            if (s.policy.changed)
                paragraphs.push_back(fill(tr("policy_changed"), c->policy_read)), paragraphs.emplace_back("");
            paragraphs.push_back(s.policy.text);
            break;
    }
    for (const std::string& para : paragraphs) {
        if (para.empty()) out.emplace_back("");
        for (std::string& w : para.empty() ? Lines{} : wrap_lines(para, kDialogInner - 4)) out.push_back(std::move(w));
    }
    return out;
}

Lines dialog_policy(const UiState& s) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    const Lines all = policy_lines(s);
    const int first = std::clamp(s.policy_scroll, 0, std::max(0, (int)all.size() - kPolicyRows));
    const int shown = std::min(kPolicyRows, (int)all.size() - first);
    Lines body{""};
    for (int i = 0; i < kPolicyRows; i++)
        body.push_back(i < shown ? " " + all[static_cast<size_t>(first) + static_cast<size_t>(i)] : "");
    body.emplace_back("");
    body.push_back(fill(tr("policy_position"), std::to_string(first + 1), std::to_string(first + shown),
                        std::to_string(all.size())));
    body.push_back(bold("Enter") + " " + tr("k_accept") + "   " + bold("Esc") + " " + tr("k_decline"));
    return box_lines(fill(tr("policy_title"), c ? c->policy_name : "", c ? c->name : s.ask_arg), body, kDialogInner);
}

Lines dialog_close(const UiState& s) {
    const std::vector<int> options = close_options(s);
    const int n = (int)running_conversations(s).size();
    Lines body{"", tr("close_explain"), tr("close_explain2")};
    for (const std::string& line : close_memory_lines(s.server.mem)) body.push_back(line);
    body.emplace_back("");
    for (size_t i = 0; i < options.size(); i++) {
        const bool on = (int)i == s.modal_cursor;
        static const char* text[] = {"close_keep", "close_stop", "close_cancel"};
        // Enter runs the highlighted row, so it is printed there; the other rows show their own key
        static const char* key[] = {"q", "s", "Esc"};
        const std::string line =
            std::string(on ? "▸ " : "  ") + cell(tr(text[options[i]]), 52) + (on ? "Enter" : key[options[i]]);
        body.push_back(on ? paint_selected(line, kDialogInner + 4) : line);
        if (options[i] == 1 && n > 0) body.push_back("    " + paint_warn(fill(tr("close_cut"), fnum(n))));
    }
    body.emplace_back("");
    body.push_back(std::string(s.remember_choice ? "[x] " : "[ ] ") + tr("close_remember") + dim("  (Space)"));
    body.push_back("    " + dim(tr("close_remember_where")));
    return box_lines(tr("close_title"), body, kDialogInner + 6);
}

}  // namespace tona::client
