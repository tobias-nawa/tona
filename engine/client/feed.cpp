// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/feed.h"

namespace tona::client {

UpdateInfo update_info_of(const update::UpdateView& v) {
    UpdateInfo u;
    u.switching = v.phase == update::UpdateView::Phase::Switching;
    u.enabled = v.enabled, u.checks_on = v.checks_on, u.available = v.available, u.security = v.security;
    u.checking = v.phase == update::UpdateView::Phase::Checking;
    u.downloading = v.phase == update::UpdateView::Phase::Downloading;
    u.fraction = v.download_bytes ? (double)v.done_bytes / (double)v.download_bytes : 0;
    u.version = top::sanitize_terminal_text(v.version);
    u.message = top::sanitize_terminal_text(v.message);
    u.failed = v.failed;
    u.changelog = top::sanitize_terminal_text(v.changelog);
    u.download_mb = (double)v.download_bytes / 1e6;
    return u;
}

void fill_from_feed(UiState& ui, top::Shared& sh) {
    std::lock_guard lk(sh.mu);
    ui.server = parse_status(sh.status, sh.up, sh.error);
    ui.projects = sh.projects;
    if (ui.project_view > (int)ui.projects.size()) ui.project_view = 0;  // a project cannot disappear, but be safe
    ui.rates.clear();
    for (const auto& parts : sh.rate) {
        double sum = 0;
        for (const auto& [project, rate] : parts)
            if (ui.project_view == 0 || project == ui.project_view - 1) sum += rate;
        ui.rates.push_back(sum);
    }
    ui.log = sh.log;
}

}  // namespace tona::client
