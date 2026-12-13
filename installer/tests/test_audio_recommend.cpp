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

void test_ram_and_language_rules() {
    const in::HwBudget pc16{12.0, 16.0, false, true};
    const in::HwBudget mac16{12.0, 16.0, true, true};
    const in::HwBudget pc21{12.0, 21.9, false, true};
    const in::HwBudget pc24_reported{16.0, 23.2, false, true};  // 24 GB PC after firmware/kernel reservation
    const in::HwBudget pc24{16.0, 24.0, false, true};
    const in::HwBudget pc32{16.0, 32.0, false, true};
    const in::HwBudget mac32 = in::budget_for_class("mac-32gb");

    // (a) 16 GB RAM (and below 22.0 GB slack floor) + DE -> parakeet-ultra
    EXPECT(in::recommend_audio_model({"de"}, pc16) == "parakeet-ultra");
    EXPECT(in::recommend_audio_model({"en", "de"}, pc16) == "parakeet-ultra");
    EXPECT(in::recommend_audio_model({"de"}, mac16) == "parakeet-ultra");
    EXPECT(in::recommend_audio_model({"de"}, pc21) == "parakeet-ultra");

    // (b) 24+ GB RAM (including 23.2 GiB reported on physical 24 GB PCs) + Cohere languages -> cohere-transcribe-2.0
    EXPECT(in::recommend_audio_model({"de"}, pc24_reported) == "cohere-transcribe-2.0");
    EXPECT(in::recommend_audio_model({"de"}, pc24) == "cohere-transcribe-2.0");
    EXPECT(in::recommend_audio_model({"en", "de"}, pc32) == "cohere-transcribe-2.0");
    EXPECT(in::recommend_audio_model({"DE", "en_US.UTF-8"}, mac32) == "cohere-transcribe-2.0");
    const std::vector<std::string> all_cohere = {
        "de", "en", "fr", "es", "it", "pt", "nl", "pl", "ja", "ko", "zh", "ar", "vi", "el",
    };
    EXPECT(in::recommend_audio_model(all_cohere, pc32) == "cohere-transcribe-2.0");
    EXPECT(in::recommend_audio_model({}, pc32) == "cohere-transcribe-2.0");
    EXPECT(in::recommend_audio_model({}, pc16) == "parakeet-ultra");

    // (c) 32 GB RAM + non-Cohere European language (sv, cs, uk, tr) -> parakeet-ultra
    EXPECT(in::recommend_audio_model({"sv"}, pc32) == "parakeet-ultra");
    EXPECT(in::recommend_audio_model({"en", "cs"}, pc32) == "parakeet-ultra");
    EXPECT(in::recommend_audio_model({"de", "sv"}, mac32) == "parakeet-ultra");
    EXPECT(in::recommend_audio_model({"uk"}, pc32) == "parakeet-ultra");
}

void test_recommend_for_setup_and_explicit_override() {
    const in::HwBudget pc16{12.0, 16.0, false, true};
    const in::HwBudget pc32{16.0, 32.0, false, true};

    // 16 GB + DE -> parakeet-ultra only
    in::Selection s16;
    s16.tasks = {"transcription"};
    s16.knowledge_languages = {"de"};
    const auto r16 = in::recommend_for_setup(s16, pc16);
    EXPECT(r16.size() == 1 && has_rec(r16, "parakeet-ultra", true));

    // 32 GB + DE/EN -> cohere-transcribe-2.0 only
    in::Selection s32;
    s32.tasks = {"transcription"};
    s32.knowledge_languages = {"en", "de"};
    const auto r32 = in::recommend_for_setup(s32, pc32);
    EXPECT(r32.size() == 1 && has_rec(r32, "cohere-transcribe-2.0", true));

    // 32 GB + Swedish/Czech -> parakeet-ultra only
    in::Selection s_eu;
    s_eu.tasks = {"transcription"};
    s_eu.knowledge_languages = {"en", "sv"};
    const auto r_eu = in::recommend_for_setup(s_eu, pc32);
    EXPECT(r_eu.size() == 1 && has_rec(r_eu, "parakeet-ultra", true));

    // toggle_task and selection_from_names respect RAM/language defaults and explicit --models overrides
    in::Selection tog;
    tog.knowledge_languages = {"en", "cs"};
    EXPECT(in::toggle_task(tog, "transcription", pc32));
    EXPECT(tog.models == std::vector<std::string>{"parakeet-ultra"});

    in::Selection cli_default;
    in::FlowError err;
    EXPECT(in::selection_from_names({{"transcription"}, {}, {}}, pc32, cli_default, err));
    EXPECT(cli_default.models == std::vector<std::string>{"cohere-transcribe-2.0"});
    EXPECT(in::selection_from_names({{"transcription"}, {}, {}}, pc16, cli_default, err));
    EXPECT(cli_default.models == std::vector<std::string>{"parakeet-ultra"});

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
        test_ram_and_language_rules();
        test_recommend_for_setup_and_explicit_override();
        test_audio_only_vram_and_hdd_checks();
        return 0;
    });
}
