// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for RAM- and language-automatic speech-to-text model selection in `tona setup`.
#include <algorithm>
#include <string>
#include <vector>

#include "core/flow.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/setup/recommend.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

bool has_rec(const std::vector<in::SetupRec>& recs, const std::string& id, bool preselected) {
    return std::any_of(recs.begin(), recs.end(),
                       [&](const in::SetupRec& r) { return r.model_id == id && r.preselected == preselected; });
}

// The ranking reads the numbers of the card, not the words of its remarks: with every remark rewritten it ranks the
// same
void test_ranking_does_not_read_the_remark_text() {
    const in::HwBudget pc32{16.0, 32.0, false, true};
    std::vector<tona::offer::ModelCard> cards = tona::offer::model_cards();
    for (tona::offer::ModelCard& c : cards)
        for (tona::offer::Remark& r : c.strengths) r.text = "text for the page only";
    const in::TaskTable before = in::rank_task("transcription", {"de", "en"}, pc32, tona::offer::model_cards());
    const in::TaskTable after = in::rank_task("transcription", {"de", "en"}, pc32, cards);
    EXPECT(before.rows.size() == 2 && after.rows.size() == before.rows.size());
    for (size_t i = 0; i < before.rows.size() && i < after.rows.size(); ++i)
        EXPECT(before.rows[i].card->id == after.rows[i].card->id &&
               before.rows[i].recommended == after.rows[i].recommended);
    EXPECT(before.rows[0].card->word_error_pct.size() == 2 && !before.rows[0].tests.empty());
}

void test_recommend_for_setup_and_explicit_override() {
    const in::HwBudget pc16{12.0, 16.0, false, true};
    const in::HwBudget pc32{16.0, 32.0, false, true};

    // DE and EN are tested: the lowest word error rate wins on every machine, speed weighs only 0.1
    in::Selection s16;
    s16.tasks = {"transcription"};
    s16.knowledge_languages = {"de"};
    const auto r16 = in::recommend_for_setup(s16, pc16);
    EXPECT(r16.size() == 1 && has_rec(r16, "cohere-transcribe-2.0", true));

    in::Selection s32;
    s32.tasks = {"transcription"};
    s32.knowledge_languages = {"en", "de"};
    const auto r32 = in::recommend_for_setup(s32, pc32);
    EXPECT(r32.size() == 1 && has_rec(r32, "cohere-transcribe-2.0", true));

    // No chosen language has a test: the speed factor and the room decide, the speaker-label model never competes
    in::Selection s_none;
    s_none.tasks = {"transcription"};
    s_none.knowledge_languages = {"sv"};
    const auto r_none = in::recommend_for_setup(s_none, pc32);
    EXPECT(r_none.size() == 1 && has_rec(r_none, "parakeet-ultra", true));
    // A chosen language the maker does not list never picks the model, even where it wins the other language
    in::Selection s_sv;
    s_sv.tasks = {"transcription"};
    s_sv.knowledge_languages = {"sv", "de"};
    const auto r_sv = in::recommend_for_setup(s_sv, pc32);
    EXPECT(r_sv.size() == 1 && has_rec(r_sv, "parakeet-ultra", true));
    const in::TaskTable table = in::rank_task("transcription", {"de", "en"}, pc32, tona::offer::model_cards());
    EXPECT(table.rows.size() == 2);
    EXPECT(in::speaker_label_model() && in::speaker_label_model()->id == "nemotron-3-diarization");

    // toggle_task and selection_from_names pick the ranked model; explicit --models overrides stay possible
    in::Selection tog;
    tog.knowledge_languages = {"en", "cs"};
    EXPECT(in::toggle_task(tog, "transcription", pc32));
    EXPECT(tog.models == std::vector<std::string>{"parakeet-ultra"});  // Czech is outside Cohere's 14 languages

    in::Selection cli_default;
    in::FlowError err;
    EXPECT(in::selection_from_names({{"transcription"}, {}, {}}, pc32, cli_default, err));
    EXPECT(cli_default.models == std::vector<std::string>{"cohere-transcribe-2.0"});
    EXPECT(in::selection_from_names({{"transcription"}, {}, {}}, pc16, cli_default, err));
    EXPECT(cli_default.models == std::vector<std::string>{"cohere-transcribe-2.0"});

    // Both ASR models and speaker diarization remain explicitly selectable via --models regardless of RAM
    in::Selection explicit_parakeet;
    EXPECT(in::selection_from_names({{}, {}, {"parakeet-ultra"}}, pc32, explicit_parakeet, err));
    EXPECT(explicit_parakeet.models == std::vector<std::string>{"parakeet-ultra"});
    in::Selection explicit_cohere;
    EXPECT(in::selection_from_names({{}, {}, {"cohere-transcribe-2.0"}}, pc16, explicit_cohere, err));
    EXPECT(explicit_cohere.models == std::vector<std::string>{"cohere-transcribe-2.0"});
    EXPECT(in::resolve_model("nemotron-3-diarization") == "nemotron-3-diarization");
    in::Selection explicit_diar;
    EXPECT(in::selection_from_names({{}, {}, {"nemotron-3-diarization"}}, pc16, explicit_diar, err));
    EXPECT(explicit_diar.models == std::vector<std::string>{"nemotron-3-diarization"});
}

void test_audio_only_vram_and_hdd_checks() {
    in::Settings s;
    s.model.clear();
    s.models = {"parakeet-ultra"};
    s.vram_gb = 4.0;
    s.ram_gb = 12.0;
    s.seqs = 2;
    s.ctx = 262144;
    EXPECT(in::model_memory_of(s).vram_min_gb(s.seqs) == 0.0);
    EXPECT(in::model_memory_of(s).experts_gb == 0.0);

    in::Hardware h_hip;
    h_hip.os = "linux";
    h_hip.avx2 = true;
    h_hip.avx512 = true;
    h_hip.avx512_vnni = true;
    h_hip.kfd_access = true;
    h_hip.ram_total = 16'000'000'000LL;
    h_hip.disk_speed.measured = true;
    h_hip.disk_speed.seq_mb_s = 120.0;
    in::Gpu amd;
    amd.vendor = "AMD";
    amd.name = "RX 9060 XT";
    amd.arch = "gfx1200";
    amd.vram_total = 8'000'000'000LL;
    h_hip.gpus.push_back(amd);
    const auto hip_notes = in::hip_gfx1200_module().check(h_hip, s);
    EXPECT(hip_notes.empty());
    EXPECT(in::hip_gfx1200_module().auto_context(s) == 262144);

    in::Hardware h_cuda;
    h_cuda.os = "linux";
    h_cuda.avx2 = true;
    h_cuda.ram_total = 16'000'000'000LL;
    h_cuda.disk_speed.measured = true;
    h_cuda.disk_speed.seq_mb_s = 120.0;
    in::Gpu nv;
    nv.vendor = "NVIDIA";
    nv.name = "RTX 4060";
    nv.arch = "sm89";
    nv.vram_total = 8'000'000'000LL;
    h_cuda.gpus.push_back(nv);
    const auto cuda_notes = in::cuda_nvidia_module().check(h_cuda, s);
    EXPECT(cuda_notes.empty());
    EXPECT(in::cuda_nvidia_module().auto_context(s) == 262144);
}

}  // namespace

int main() {
    return run("audio_recommend", [] {
        test_recommend_for_setup_and_explicit_override();
        test_ranking_does_not_read_the_remark_text();
        test_audio_only_vram_and_hdd_checks();
        return 0;
    });
}
