// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The dialogs drawn over a page: compact single-sentence confirmation dialogs, the Close dialog, and the use-policy
// viewer.
#include <algorithm>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"
#include "core/policy/use_policy.h"

namespace tona::client {

namespace {

constexpr int kDialogInner = 66;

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

std::string confirm_verb(Ask ask) {
    switch (ask) {
        case Ask::SwitchModel:
            return tr("k_switch_to");
        case Ask::Restart:
            return tr("k_restart");
        case Ask::Update:
            return tr("k_update");
        case Ask::Remove:
            return tr("k_remove");
        case Ask::StopServer:
            return tr("k_stop");
        case Ask::Download:
            return tr("k_download");
        case Ask::Recommendation:
            return tr("k_reset");
        case Ask::LeaveSettings:
            return tr("k_save");
        case Ask::None:
            break;
    }
    return tr("k_do");
}

std::string active_warning(size_t count) {
    if (count == 0) return "";
    return count == 1 ? tr("ask_active_one") : fill(tr("ask_active_many"), fnum(static_cast<double>(count)));
}

std::string update_sentence(const UiState& s, size_t running) {
    const std::string mb = fdec(s.update.download_mb);
    if (running == 0) return fill(tr("ask_update_effect"), mb);
    return running == 1 ? fill(tr("ask_update_active_one"), mb)
                        : fill(tr("ask_update_active_many"), mb, fnum(static_cast<double>(running)));
}

std::string download_sentence(const ModelCard* c) {
    const std::string sz = fdec(c ? c->size_gb : 0);
    return c && !c->license_name.empty() ? fill(tr("ask_download_effect_license"), sz, c->license_name)
                                         : fill(tr("ask_download_effect"), sz);
}

std::string body_sentence(const UiState& s, size_t running) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    switch (s.ask) {
        case Ask::SwitchModel:
        case Ask::Restart:
            return active_warning(running);
        case Ask::StopServer:
            return running > 0 ? active_warning(running) : tr("ask_stop_effect");
        case Ask::Update:
            return update_sentence(s, running);
        case Ask::Remove:
            return fill(tr("ask_remove_effect"), fdec(c ? c->size_gb : 0));
        case Ask::Download:
            return download_sentence(c);
        case Ask::Recommendation:
            return tr("ask_rec_effect");
        case Ask::LeaveSettings:
            return tr("ask_leave_effect");
        case Ask::None:
            break;
    }
    return "";
}

// Keep the publisher's license URL visible before downloading so legal disclosure remains intact.
Lines download_links(const UiState& s) {
    const ModelCard* c = s.offer.find(s.ask_arg);
    Lines out;
    if (!c) return out;
    const auto add = [&](const char* label, const std::string& url) {
        if (url.empty()) return;
        const Lines w = wrap_lines(url, kDialogInner - 13);
        for (size_t i = 0; i < w.size(); i++) out.push_back("  " + cell(i ? "" : tr(label), 9) + w[i]);
    };
    add("ask_licence_text", c->license_url);
    add("ask_policy_text", c->policy_url);
    return out;
}

}  // namespace

Lines dialog_confirm(const UiState& s) {
    Lines body{""};
    const size_t running = running_conversations(s).size();
    if (const std::string line = body_sentence(s, running); !line.empty()) {
        for (std::string& w : wrap_lines(line, kDialogInner - 2)) body.push_back(std::move(w));
    }
    if (s.ask == Ask::Download) {
        for (std::string& l : download_links(s)) body.push_back(std::move(l));
    }
    if (body.size() > 1) body.emplace_back("");
    if (s.ask == Ask::LeaveSettings) {
        const std::string keys = bold("Enter") + " " + tr("k_save") + "   " + bold("d") + " " + tr("k_discard") +
                                 "   " + bold("Esc") + " " + tr("k_cancel");
        body.push_back(keys);
    } else {
        body.push_back(bold("Enter") + " " + confirm_verb(s.ask) + "   " + bold("Esc") + " " + tr("k_cancel"));
    }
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
    const size_t n = running_conversations(s).size();
    const std::string prompt = n == 0   ? tr("close_idle")
                               : n == 1 ? tr("close_active_one")
                                        : fill(tr("close_active_many"), fnum(static_cast<double>(n)));
    Lines body{"", prompt, ""};
    for (size_t i = 0; i < options.size(); i++) {
        const bool on = (int)i == s.modal_cursor;
        static const char* text[] = {"close_keep", "close_stop", "close_cancel"};
        // Enter runs the highlighted row, so it is printed there; the other rows show their own key
        static const char* key[] = {"q", "s", "Esc"};
        const std::string line =
            std::string(on ? "▸ " : "  ") + cell(tr(text[options[i]]), 52) + (on ? "Enter" : key[options[i]]);
        body.push_back(on ? paint_selected(line, kDialogInner - 2) : line);
    }
    body.emplace_back("");
    body.push_back(std::string(s.remember_choice ? "[x] " : "[ ] ") + tr("close_remember") + dim(" (Space)"));
    return box_lines(tr("close_title"), body, kDialogInner);
}

}  // namespace tona::client
