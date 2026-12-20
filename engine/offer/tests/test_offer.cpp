// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The offer data (data/modeldb/offer.json as embedded by tools/gen_offer_data.py): lookups and the invariants the UI
// relies on. The values checked here are the facts of the three models of the first release; a change of the data that
// breaks one of them is a decision, not a refactor.
#include <cstdio>
#include <exception>
#include <string>

#include "offer/offer.h"

using namespace tona::offer;

namespace {

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}

constexpr const char* kClass = "pc-16gb-vram-64gb-ram";

void test_tasks() {
    expect(tasks().size() == 4, "four tasks");
    const Task* coding = find_task("coding");
    expect(coding && coding->available, "coding is available");
    expect(coding && coding->label == "Coding with agents", "label");
    const Task* knowledge = find_task("knowledge");
    expect(knowledge && knowledge->available, "knowledge is available");
    const Task* transcription = find_task("transcription");
    expect(transcription && transcription->available, "transcription is available");
    const Task* documents = find_task("documents");
    expect(documents && documents->available, "documents is available");
    const Offer* reader = offer_for("documents", kClass);
    expect(reader && reader->recommended == "mineru-2.5-pro" && reader->alternative.empty(), "one document reader");
    expect(find_task("speech") == nullptr && find_task("images") == nullptr, "dropped tasks are gone");
    expect(find_task("nonsense") == nullptr, "unknown task");
}

void test_cuda_classes() {
    for (const char* cls : {"pc-12gb-vram-32gb-ram", "pc-24gb-vram-64gb-ram", "pc-32gb-vram-64gb-ram"}) {
        const HwClass* c = find_hw_class(cls);
        expect(c && c->measured, "12/24/32 GB CUDA classes are measured");
        expect(offer_for("coding", cls) && offer_for("knowledge", cls) && offer_for("transcription", cls),
               "measured class has coding, knowledge, and transcription");
    }
}

void test_offers() {
    const Offer* coding = offer_for("coding", kClass);
    expect(coding && coding->recommended == "inkling-2-mini-iq3_s", "coding recommends Inkling Mini (64/78)");
    expect(coding && coding->alternative == "coder-iq1_m", "coding offers Coder as C# alternative on 64 GB");
    const Offer* knowledge = offer_for("knowledge", kClass);
    expect(knowledge && knowledge->recommended == "ornith-1.5-35b-a3b", "knowledge recommends Ornith");
    expect(knowledge && knowledge->alternative == "qwen4-35b-a3b",
           "knowledge offers Qwen4 35B as the 5-language Apache-2.0 alternative on 64 GB");
    expect(offer_for("coding", "no-such-class") == nullptr, "unknown class has no offer");
    const HwClass* hw = find_hw_class(kClass);
    expect(hw && hw->measured, "the reference class is measured");
    constexpr const char* kClass32 = "pc-16gb-vram-32gb-ram";
    const HwClass* hw32 = find_hw_class(kClass32);
    expect(hw32 && hw32->measured, "the 32 GB RAM PC class is measured (emulated on the reference)");
    const Offer* coding32 = offer_for("coding", kClass32);
    expect(coding32 && coding32->recommended == "inkling-2-mini-iq3_s" && coding32->alternative == "qwen4-35b-a3b",
           "32 GB coding offers Inkling Mini and Qwen4 35B");
    const Offer* knowledge32 = offer_for("knowledge", kClass32);
    expect(knowledge32 && knowledge32->recommended == "ornith-1.5-35b-a3b" &&
               knowledge32->alternative == "bienenelfe-1.1-iq2_xs",
           "32 GB knowledge offers Ornith and Bienenelfe 1.1 IQ2_XS");
    test_cuda_classes();
    for (const Offer& o : offers()) {
        expect(model_card(o.recommended) != nullptr, "the recommended model has a card");
        expect(o.alternative.empty() || (o.alternative != o.recommended && model_card(o.alternative)),
               "the alternative is another model with a card");
    }
}

void test_v1_cards() {
    const ModelCard* mini = model_card("inkling-2-mini-iq3_s");
    expect(mini && mini->listed && !mini->rates.empty(), "Inkling Mini is listed with measured rates");
    expect(mini && mini->license.policy_url == "https://thinkingmachines.ai/model-acceptable-use-policy/" &&
               mini->license.policy_sha256.size() == 64 && mini->license.policy_read == "2026-11-30",
           "its use policy carries the hash of the text a reviewer read and the day");
    const ModelCard* bienenelfe = model_card("bienenelfe-1.1-iq2_xs");
    expect(bienenelfe && bienenelfe->listed && bienenelfe->name == "Bienenelfe 1.1" &&
               bienenelfe->size_bytes == 21336904128ULL,
           "Bienenelfe 1.1 IQ2_XS card and size");
    const ModelCard* ministral = model_card("ministral-3-14b");
    expect(ministral && ministral->listed && ministral->name == "Ministral 3 14B" &&
               ministral->size_bytes == 8239593024ULL,
           "Ministral 3 14B card and size");
    const ModelCard* qwen4 = model_card("qwen4-35b-a3b");
    expect(qwen4 && qwen4->listed && qwen4->name == "Qwen4 35B" &&
               qwen4->size_bytes == 10948032ULL + 27989660224ULL + 4897230240ULL,
           "Qwen4 35B-A3B card and size");
}

void test_audio_cards() {
    const ModelCard* parakeet = model_card("parakeet-ultra");
    expect(parakeet && parakeet->listed && parakeet->name == "Moondream Parakeet Ultra" &&
               parakeet->size_bytes == 740363168ULL,
           "Parakeet Ultra card and size");
    const ModelCard* cohere = model_card("cohere-transcribe-2.0");
    expect(cohere && cohere->listed && cohere->name == "Cohere Transcribe 2.0" && cohere->size_bytes == 2352361856ULL,
           "Cohere ASR 2.0 card and size");
    const ModelCard* diar = model_card("nemotron-3-diarization");
    expect(diar && diar->listed && diar->name == "Nemotron 3 Diarization" && diar->size_bytes == 108664384ULL,
           "Nemotron-3-Diarization card and size");
}

void test_document_cards() {
    const ModelCard* mineru = model_card("mineru-2.5-pro");
    expect(mineru && mineru->listed && mineru->size_bytes == 531066976ULL + 1325099840ULL && mineru->rates.empty() &&
               !mineru->page_rate && mineru->tasks == std::vector<std::string>{"documents"},
           "MinerU 2.5 Pro card, size of both files, no page rate until measured");
    expect(mineru && mineru->char_error_pct && *mineru->char_error_pct == 1.0,
           "the measured share of wrong characters");
}

void test_cards() {
    size_t listed = 0;
    for (const ModelCard& c : model_cards()) listed += c.listed;
    expect(listed == 11 && model_cards().size() == 11,
           "eleven listed cards (seven LLM + two speech-to-text + one speaker diarization + one document reader)");
    test_document_cards();
    test_v1_cards();
    test_audio_cards();
    expect(model_card("nonsense") == nullptr, "unknown model");
    const ModelCard* coder = model_card("coder-iq1_m");
    const ModelCard* ornith = model_card("ornith-1.5-35b-a3b");
    const ModelCard* bolt = model_card("nemotron-bolt-74b-a9b-24gb");
    const ModelCard* mini = model_card("inkling-2-mini-iq3_s");
    expect(coder && ornith && bolt && mini, "cards of all coding/knowledge models");
    if (!coder || !ornith || !bolt || !mini) return;
    expect(coder->name == "Qwen3.8 Flash Next Coder" && ornith->name == "Ornith 1.5 35B" &&
               bolt->name == "Nemotron 3.5 Bolt 74B",
           "display names");
    expect(coder->answers_to("coder") && bolt->answers_to("bolt") && mini->answers_to("inkling mini") &&
               !coder->answers_to("qwen4"),
           "old short names stay accepted");
    expect(coder->size_bytes == 29608446496ULL + 28800138432ULL, "Coder size is the sum of its two shards");
    expect(ornith->size_bytes == 21713463040ULL, "Ornith size");
    expect(bolt->size_bytes == 22018326528ULL, "Bolt size");
    expect(coder->verdict("rust")->level == Level::Weak, "the Coder is weak at Rust");
    expect(mini->verdict("rust")->level == Level::Strong, "Inkling Mini is strong at Rust");
    expect(coder->verdict("csharp")->level == Level::Strong, "the Coder is strong at C#");
    expect(coder->verdict("cobol") == nullptr, "unknown language");
}

void test_thinking_on_data_and_maker() {
    const ModelCard* ornith = model_card("ornith-1.5-35b-a3b");
    const ModelCard* coder = model_card("coder-iq1_m");
    const ModelCard* bolt = model_card("nemotron-bolt-74b-a9b-24gb");
    expect(ornith && coder && bolt, "cards exist");
    if (!ornith || !coder || !bolt) return;
    const LanguageVerdict* ornith_go = ornith->verdict("go");
    const LanguageVerdict* coder_go = coder->verdict("go");
    expect(ornith_go && coder_go, "both have a Go result");
    if (!ornith_go || !coder_go) return;
    expect(ornith_go->level == Level::Strong && ornith_go->detail.starts_with("7 of 10"),
           "Ornith's Go comes from the thinking-on run");
    expect(coder_go->level == Level::Weak, "the Coder is weak at Go");
    expect(ornith->maker == "ornith-ai" && bolt->maker == "NVIDIA", "the maker is the vendor of the record");
}

void test_invariants() {
    for (const ModelCard& c : model_cards()) {
        expect(c.languages.size() == languages().size(), "a verdict for every language");
        for (size_t i = 0; i < c.languages.size() && i < languages().size(); i++) {
            const LanguageVerdict& v = c.languages[i];
            expect(v.language == languages()[i].id, "verdicts follow the language list");
            expect(!v.source.empty() && !v.detail.empty(), "verdict has source and detail");
            expect((v.level == Level::Open) == (v.basis == Basis::None || v.basis == Basis::Provisional),
                   "open claims no basis, a verdict names one");
        }
        expect((!c.rates.empty() || !c.listed || c.tasks == std::vector<std::string>{"documents"}) &&
                   !c.strengths.empty() && !c.weaknesses.empty(),
               "card is filled");
        for (const Rate& r : c.rates)
            expect((r.decode_tps || r.prefill_tps) && !r.source.empty(), "a rate has a number and a source");
        expect(!c.license.text.empty() && !c.license.source.empty(), "license line with source");
    }
}

void test_rate_at() {
    const ModelCard* ornith = model_card("ornith-1.5-35b-a3b");
    if (!ornith) return expect(false, "Ornith card");
    expect(ornith->rate_at(4096)->context_tokens == 4096, "exact context");
    expect(ornith->rate_at(20000)->context_tokens == 16000, "the largest context not above");
    expect(ornith->rate_at(1)->context_tokens == 4096, "below all: the smallest");
    const std::optional<double> decode = ornith->rate_at(4096)->decode_tps;
    expect(decode.has_value() && decode.value() > 100, "Ornith decodes above 100");
    // Multi-agent rates (agents > 1) are ignored by rate_at() when single-agent rates exist
    ModelCard synth = *ornith;
    synth.rates = {
        {4096, 26.6, std::nullopt, Basis::Measured, "4 agents", "x", 4},
        {4096, 75.3, std::nullopt, Basis::Measured, "1 agent", "x", 1},
    };
    const Rate* single = synth.rate_at(4096);
    expect(single && single->agents == 1 && single->decode_tps.has_value() && single->decode_tps.value() == 75.3,
           "rate_at prefers single-agent rate over multi-agent rate");
    synth.rates = {{4096, 26.6, std::nullopt, Basis::Measured, "4 agents", "x", 4}};
    const Rate* multi = synth.rate_at(4096);
    expect(multi && multi->agents == 4, "rate_at falls back when only multi-agent rates exist");
}

void test_words() {
    expect(basis_word(Basis::Measured) == "measured", "measured");
    expect(basis_word(Basis::Vendor) == "vendor", "vendor");
}

int run() {
    test_tasks();
    test_offers();
    test_cards();
    test_thinking_on_data_and_maker();
    test_invariants();
    test_rate_at();
    test_words();
    if (fails) return 1;
    std::puts("offer: all passed");
    return 0;
}

}  // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
}
