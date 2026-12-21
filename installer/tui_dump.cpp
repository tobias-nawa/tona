// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Every page and state of the guided setup as text at 80 x 24 (tona setup --dump-pages): for the documentation and
// for a look at the pages without a terminal. The states that need a special machine are staged on the real one.
#include <cstdio>

#include "tui.h"
#include "tui_widgets.h"

namespace tona::install {

// The second model is downloading: the release, links, settings and the first model are done, the rest waits. The
// sizes are those of the plan, so the page shows what the plan says.
void Wizard::stage_second_download() {
    const std::string dir = models_dir_of(target_);
    size_t running = 0, seen = 0;
    uint64_t base = 0, step = 0;
    for (size_t i = 0; i < plan_.size() && !running; i++) {
        const std::string id = model_of_step_title(plan_[i].title);
        if (id.empty()) continue;
        if (++seen == 2)
            running = i, step = model_split(id, dir).download;
        else
            base += model_split(id, dir).download;
    }
    std::lock_guard lk(log_mu_);
    state_.assign(plan_.size(), StepState::Waiting);
    for (size_t i = 0; i < plan_.size(); i++)
        if (i < running) state_[i] = StepState::Done;
    if (running < state_.size()) state_[running] = StepState::Running;
    installing_ = true, has_progress_ = true, progress_ = {Phase::Download, step / 2, step};
    dl_total_ = load_split(s(), dir).download, dl_base_ = base, dl_step_total_ = step;
    for (int t = 0; t <= 4; t++) {
        meters_[0].add(t, static_cast<uint64_t>(t) * 45'200'000);  // 45.2 MB/s
        total_meter_.add(t, dl_base_ + progress_.done - static_cast<uint64_t>(4 - t) * 45'200'000);
    }
}

std::string Wizard::dump_all() {
    std::string out;
    const auto shot = [&](const std::string& name) {
        out += "=== " + name + "\n" + ui::render_text(frame(body(), keys_element()), cols_, rows_) + "\n";
    };
    enter_page(Page::Machine), shot(page_name(Page::Machine));
    enter_page(Page::Tasks), shot(page_name(Page::Tasks));
    toggle_coding_chip(st_.selection, 0, st_.match.budget);  // Python
    toggle_coding_chip(st_.selection, 2, st_.match.budget);  // Rust
    s() = apply_selection(s(), st_.selection);
    enter_page(Page::Review), shot(page_name(Page::Review));
    if (!recs_.empty()) list_.cursor_id = recs_.front().model_id;
    before_details_ = View::Pages, view_ = View::Details, shot("Model details (i)");
    view_ = View::Plan, shot("Steps (w)");
    options_changed(), cursor_ = 0, view_ = View::Options, shot("Options (o)");
    before_advanced_ = View::Options, adv_cursor_ = 0, view_ = View::Advanced, shot("Options (e)");
    view_ = View::Pages, cursor_ = 0;
    // the second model is downloading: the release, links, settings and the first model are done, the rest waits
    stage_second_download();
    shot(page_name(Page::Review) + " (running)");
    {
        std::lock_guard lk(log_mu_);
        if (!state_.empty()) state_.back() = StepState::Failed;
        has_progress_ = false;
    }
    fetch_failed_ = true, installing_ = false;
    const int64_t free_real = st_.h.disk_free;
    st_.h.disk_free = 20'000'000'000;
    view_ = View::Pages, check_space(), shot("not enough space");
    st_.h.disk_free = free_real;
    failure_ = FailureKind::Network, view_ = View::Failed, enter_failed();
    installing_ = true, finished_ = true, shot("download failed");
    installing_ = false;
    view_ = View::Help, shot("help");
    out += "=== too small (52 x 12)\n" + ui::render_text(too_small(52, 12), 52, 12);
    Gpu nvidia;
    nvidia.vendor = "NVIDIA", nvidia.name = "GeForce GTX 1060", nvidia.arch = "sm61", nvidia.vram_total = 6'442'450'944;
    st_.h.gpus = {nvidia}, st_.module = nullptr, view_ = View::NoGpu;
    shot("no suitable graphics card");
    return out;
}

}  // namespace tona::install

int dump_pages(const tona::install::Options& o, const tona::install::Target& target) {
    using namespace tona::install;
    Start st;
    FlowError err;
    if (!make_start(o, target, true, st, err)) {
        std::fprintf(stderr, "tona setup: %s\n", err.text.c_str());
        return err.code;
    }
    st.selection = default_selection(st.match.budget);
    for (Gpu& g : st.h.gpus)
        if (g.vram_used > 4'000'000'000) g.vram_used = 1'600'000'000;
    if (st.module) st.recommended = st.module->recommend(st.h);
    st.settings = apply_selection(st.recommended, st.selection);
    Wizard w(std::move(st), o, release_target(""));
    std::fputs(w.dump_all().c_str(), stdout);
    return 0;
}
