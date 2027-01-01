// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The first start of the center, nothing installed: which model "Download the recommendation" takes
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/ui.h"
#include "core/catalog.h"

using namespace tona::client;
using namespace tona::test;

namespace {

std::string g_data;  // tests/data/client, the first argument

Key code(KeyCode c) { return {c, 0}; }

// The recommendation of the first start: a model that fits this machine, and the download that stopped half-way first
void test_first_start_recommendation_fits_and_resumes() {
    UiState s = test_state("status-decode.json", g_data);
    s.loaded_id.clear();
    for (auto& m : s.catalog) m.present = false;
    s.ram_total_gb = 64, s.vram_total_gb = 16;
    std::vector<const ModelCard*> usable;
    for (const ModelCard& c : s.offer.cards)
        if (!c.coming && !c.id.empty() && !tona::install::is_audio_model(c.id)) usable.push_back(&c);
    EXPECT(usable.size() >= 2);
    const ModelCard* rec = recommended_card(s);
    EXPECT(rec && model_fit(s, *rec) != tona::install::list::Fit::TooLarge);
    // A memory too small for every model leaves the installer as the way
    s.ram_total_gb = 1, s.vram_total_gb = 1;
    EXPECT(recommended_card(s) == nullptr);
    s.ram_total_gb = 64, s.vram_total_gb = 16;
    // A stopped download of the user's own choice comes first, and the row says how much is there
    const ModelCard& other = *usable.back();
    for (auto& m : s.catalog)
        if (m.id == other.id && m.kind == "model") m.partial_bytes = 3'000'000'000;
    EXPECT(recommended_card(s) == &other && partial_bytes_of(s, other.id) == 3'000'000'000);
    s.start_cursor = 1;
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::None && s.ask_arg == other.id);
    s.modal = Modal::None, s.width = 100, s.height = 30;
    EXPECT(has(plain(render(s)), "3.0 GB there already"));
}

}  // namespace

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_first_start", [] { test_first_start_recommendation_fits_and_resumes(); });
}
