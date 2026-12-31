// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The reader on memory lent by the engine that owns the card (gpu_host.h), without a GPU: parts are built in the lent
// range on first use and again after the host took it back; a card that is busy at the start of a call moves the page
// to the CPU and keeps it there until the page ends; a batch that loses the card halfway is read again on the CPU with
// the text the CPU path gives.
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gguf/gguf.h"
#include "models/mineru/engine.h"
#include "models/mineru/generate.h"
#include "models/mineru/gpu_host.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/hparams.h"
#include "models/mineru/image_prep.h"
#include "models/mineru/mineru_model.h"
#include "models/mineru/tests/mini_mineru_fixture.h"
#include "models/mineru/tests/test_images.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace fx = tona::mineru::test;
using namespace tona::mineru;

namespace {

// A tower and a text model that answer with fixed numbers and count their calls
struct Counts {
    int builds = 0, encodes = 0, forwards = 0;
};

class FixedTower final : public GpuTower {
public:
    FixedTower(Counts& c, const VisionHparams& v) : c_(c), v_(v) {}
    std::vector<float> encode(const std::vector<TowerImage>& images, const std::atomic<bool>* stop) override {
        ++c_.encodes;
        if ((stop && stop->load()) || (yield_ && yield_->load())) return {};
        size_t rows = 0;
        for (const TowerImage& im : images) rows += static_cast<size_t>(im.grid_h / v_.merge * (im.grid_w / v_.merge));
        return std::vector<float>(rows * static_cast<size_t>(v_.proj_dim), 0.1f);
    }

    void set_yield(const std::atomic<bool>* y) override { yield_ = y; }

private:
    Counts& c_;
    VisionHparams v_;
    const std::atomic<bool>* yield_ = nullptr;
};

class FixedText final : public GpuText {
public:
    FixedText(Counts& c, size_t vocab) : c_(c), logits_(vocab, 0.0f) { logits_[0] = 1.0f; }
    int max_seqs() const override { return 4; }
    size_t n_vocab() const override { return logits_.size(); }
    void reset(int) override {}
    std::vector<const float*> forward(const std::vector<SeqChunk>& chunks) override {
        ++c_.forwards;
        return std::vector<const float*>(chunks.size(), logits_.data());
    }

private:
    Counts& c_;
    std::vector<float> logits_;
};

// The owner of a card that a test can make busy, or that goes busy after a number of calls
class FakeHost final : public GpuHost {
public:
    std::atomic<bool> busy{false};
    std::atomic<bool> chat_flag{false};
    size_t capacity = size_t(1) << 40;  // the most one lend gives
    int busy_after = -1;                // calls that run before the card is taken; -1: never
    int lends = 0, waits = 0;
    bool run(const std::function<void(CardCtx&)>& fn) override {
        if (busy || loading || (busy_after >= 0 && calls_++ >= busy_after)) return false;
        Ctx ctx{*this};
        fn(ctx);
        return true;
    }
    void on_take_back(std::function<void()> drop) override { drop_ = std::move(drop); }
    bool wait_free(std::chrono::milliseconds) override { return ++waits, !busy && !chat_flag && !loading; }
    std::atomic<bool> loading{false};  // a chat model loads: nothing runs, and the page waits or reads on the CPU
    double remaining_ms = -1;
    std::atomic<int> load_waits{0};
    HostLoad load_state() override { return {loading.load(), remaining_ms}; }
    bool wait_loaded(std::chrono::milliseconds) override {
        load_waits.fetch_add(1, std::memory_order_release);
        load_waits.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return !loading;
    }
    double return_ms() const override { return return_cost_ms; }
    double return_cost_ms = 0;  // what the last return of the range took
    void take_back() {          // a chat arrives
        if (drop_) drop_();
    }

private:
    struct Ctx final : CardCtx {
        explicit Ctx(FakeHost& h) : h_(h) {}
        GpuArena lend(size_t bytes) override {
            if (bytes > h_.capacity) return {};
            return ++h_.lends, GpuArena{h_.buf_, bytes};
        }
        size_t lendable() const override { return h_.capacity; }
        const std::atomic<bool>* yield_flag() const override { return &h_.chat_flag; }
        FakeHost& h_;
    };
    char buf_[8] = {};
    int calls_ = 0;
    std::function<void()> drop_;
};

struct Fixture {
    fs::path dir = fs::temp_directory_path() / "tona_mineru_leased_test";
    std::string text, vision;
    Fixture() {
        fs::create_directories(dir);
        text = (dir / "t.gguf").string();
        vision = (dir / "v.gguf").string();
        fx::write_text(text, {});
        fx::write_vision(vision, {});
    }
    ~Fixture() { fs::remove_all(dir); }
};

GenerateRequest request(const std::vector<uint8_t>& px) {
    GenerateRequest r;
    r.image = {px.data(), 280, 196};
    r.prompt = "\nText Recognition:";
    r.max_tokens = 5;
    return r;
}

std::unique_ptr<Model> leased_model(const Fixture& f, const std::shared_ptr<FakeHost>& host, Counts& counts) {
    auto offer = std::make_shared<GpuOffer>();
    offer->host = host;
    offer->build = [&counts](const ReaderBuild& b) {
        ++counts.builds;
        GpuParts p;
        p.tower = std::make_unique<FixedTower>(counts, *b.vision);
        p.text = std::make_unique<FixedText>(counts, static_cast<size_t>(b.text->n_vocab));
        return p;
    };
    // a range of 1000 bytes per sequence, the resident tower another 1000
    offer->bytes = [](const ReaderBuild& b) {
        return size_t{1000} * static_cast<size_t>(b.limits.max_seqs) +
               (b.placement == GpuPlacement::Resident ? size_t{1000} : size_t{0});
    };
    LoadOptions opts;
    opts.n_threads = 2;
    opts.gpu = offer;
    return Model::load(f.text, f.vision, opts);
}

void test_leased_lifecycle(const Fixture& f) {
    LoadOptions plain;
    plain.n_threads = 2;
    const auto cpu = Model::load(f.text, f.vision, plain);
    const auto px = fx::page_like(280, 196);
    const GenerateRequest req = request(px);
    const GenerateResult want = cpu->generate(req);

    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    model->begin_page();
    EXPECT(model->batch_size() == 16);
    const GenerateResult on_card = model->generate(req);
    EXPECT(on_card.new_tokens > 0);  // the card's logits reach the sampler (the CPU engine reports no vocabulary)
    EXPECT(counts.builds == 1 && host->lends == 1 && counts.encodes == 1 && counts.forwards > 0);
    model->generate(req);
    EXPECT(counts.builds == 1);  // the parts stay while nobody takes the range back

    host->take_back();  // a chat arrives: the parts go with the range
    model->generate(req);
    EXPECT(counts.builds == 2 && host->lends == 2);

    // The card is busy at the start of a page: the page reads on the CPU, and stays there when the card frees up
    host->busy = true;
    model->begin_page();
    EXPECT(model->generate(req).text == want.text);
    EXPECT(model->batch_size() == 1);
    host->busy = false;
    const int builds = counts.builds;
    EXPECT(model->generate(req).text == want.text && counts.builds == builds);
    model->begin_page();  // the next page tries the card again
    EXPECT(model->batch_size() == 16);
    model->generate(req);
    EXPECT(counts.builds == builds);  // the parts built before are still in the lent range
    (void)on_card;
}

void test_batch_loses_the_card(const Fixture& f) {
    LoadOptions plain;
    plain.n_threads = 2;
    const auto cpu = Model::load(f.text, f.vision, plain);
    const auto px = fx::page_like(280, 196);
    const GenerateRequest req = request(px);
    const GenerateResult want = cpu->generate(req);

    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    model->begin_page();
    host->busy_after = 3;  // the encode, the reset and the prompt pass run; the first decode step finds the card taken
    const GenerateResult got = model->generate(req);
    EXPECT(got.text == want.text && got.new_tokens == want.new_tokens);  // read again on the CPU path
    EXPECT(model->batch_size() == 1);
}

// A chat that arrives during the tower stops it; with no wait that pays, the page reads on the CPU. A lent range that
// holds fewer sequences gives a smaller batch; one that holds none leaves the CPU.
void test_yield_and_smaller_shapes(const Fixture& f) {
    LoadOptions plain;
    plain.n_threads = 2;
    const auto cpu = Model::load(f.text, f.vision, plain);
    const auto px = fx::page_like(280, 196);
    const GenerateRequest req = request(px);
    const GenerateResult want = cpu->generate(req);

    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    host->chat_flag = true;  // the tower sees a chat at its first layer
    model->begin_page();
    EXPECT(model->generate(req).text == want.text);
    EXPECT(model->batch_size() == 1 && counts.encodes == 1);
    host->chat_flag = false;

    // The user cancels the page: the tower stops, no chat is there, and nothing falls back to the CPU
    {
        FakeHost h;
        Counts c;
        const auto m = leased_model(f, std::shared_ptr<FakeHost>(&h, [](FakeHost*) {}), c);
        std::atomic<bool> stop{true};
        GenerateRequest cancelled = req;
        cancelled.cancel = &stop;
        m->begin_page();
        EXPECT(m->generate(cancelled).finish == FinishReason::Cancelled);
        EXPECT(c.encodes == 1 && c.forwards == 0 && m->batch_size() == 16);  // still on the card for the next page
    }

    // 1000 bytes per sequence: the largest count that fits is built
    for (const auto& [capacity, seqs] : {std::pair<size_t, int>{6500, 4}, {3500, 2}, {1500, 1}}) {
        FakeHost h;
        h.capacity = capacity;
        Counts c;
        const auto m = leased_model(f, std::shared_ptr<FakeHost>(&h, [](FakeHost*) {}), c);
        m->begin_page();
        EXPECT(m->batch_size() == seqs && c.builds == 1);
    }
    FakeHost none;
    none.capacity = 500;  // nothing fits: the CPU, and the page still reads
    Counts c;
    const auto m = leased_model(f, std::shared_ptr<FakeHost>(&none, [](FakeHost*) {}), c);
    m->begin_page();
    EXPECT(m->batch_size() == 1 && c.builds == 0 && m->generate(req).text == want.text);
}

// A page whose chat comes and goes between groups: the card is asked for again when no chat runs and the groups left
// pay for the lend and the return; a group is never split, so a chat that arrives during one leaves it on the CPU
void test_back_to_the_card(const Fixture& f) {
    LoadOptions plain;
    plain.n_threads = 2;
    const auto cpu = Model::load(f.text, f.vision, plain);
    const auto px = fx::page_like(280, 196);
    const GenerateRequest req = request(px);
    const GenerateResult want = cpu->generate(req);

    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    host->busy = true;  // a chat is there when the page starts
    model->begin_page();
    EXPECT(model->batch_size() == 1 && counts.builds == 0);
    model->generate(req);  // the layout call, on the CPU
    model->begin_region(3);
    EXPECT(model->generate(req).text == want.text);  // group 1: the CPU time is measured
    host->busy = false;                              // the chat ends
    model->begin_region(2);
    EXPECT(model->batch_size() == 16 && counts.builds == 1);  // back on the card for the groups left
    EXPECT(model->generate(req).new_tokens > 0 && counts.encodes == 1);
    host->busy = true;  // a chat again, before group 3: it reads on the CPU
    model->begin_region(1);
    EXPECT(model->generate(req).text == want.text && counts.encodes == 1);
    host->busy = false;
    host->return_cost_ms = 1e9;  // one short group left: a lend and return that long is never worth it
    model->begin_region(1);
    EXPECT(model->batch_size() == 1 && counts.builds == 1);
    host->return_cost_ms = 0;
    model->begin_region(4);  // more groups left: worth it again
    EXPECT(model->batch_size() == 16);
}

// The text of a page that ran wholly on the card (the fake tower and text model) and wholly on the CPU
GenerateResult page_text(const Fixture& f, bool card, int* encodes) {
    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    host->busy = !card;
    const auto px = fx::page_like(280, 196);
    model->begin_page();
    GenerateResult r = model->generate(request(px));
    *encodes = counts.encodes;
    return r;
}

// The first read of a page, on the CPU because a chat was there, starts over on the card when the chat ends meanwhile.
// The result is one of the two complete texts, with the encodes that belong to it: none on the card for the CPU text,
// one for the card text
void test_cpu_read_watched(const Fixture& f) {
    int card_encodes = 0, cpu_encodes = 0;
    const GenerateResult on_card = page_text(f, true, &card_encodes);
    const GenerateResult on_cpu = page_text(f, false, &cpu_encodes);
    EXPECT(card_encodes == 1 && cpu_encodes == 0 && on_card.text != on_cpu.text);
    const auto px = fx::page_like(280, 196);
    for (int round = 0; round < 5; ++round) {
        Counts counts;
        const auto host = std::make_shared<FakeHost>();
        const auto model = leased_model(f, host, counts);
        host->busy = true;
        model->begin_page();
        std::thread chat_ends([&] { host->busy = false; });
        const GenerateResult got = model->generate(request(px));
        chat_ends.join();
        EXPECT((got.text == on_card.text && counts.encodes == 1) || (got.text == on_cpu.text && counts.encodes == 0));
    }
    // A chat that never ends: the CPU text, nothing on the card
    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    host->busy = true;
    model->begin_page();
    EXPECT(model->generate(request(px)).text == on_cpu.text && counts.encodes == 0 && counts.builds == 0);
}

// A CPU engine whose read throws while the watcher runs: the error reaches the caller (the watcher is joined, no
// terminate), and the next page reads on the card
class ThrowingCpu final : public Engine {
public:
    explicit ThrowingCpu(size_t vocab) : logits_(vocab, 0.0f) {}
    std::vector<float> encode_image(const PreparedImage&, const std::atomic<bool>*) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));  // the watcher polls meanwhile
        throw std::runtime_error("the CPU read failed");
    }
    void reset() override {}
    void embed(int32_t, float*) const override {}
    const std::vector<float>& forward(const float*, int, const Pos3*) override { return logits_; }
    int context_length() const override { return 16; }

private:
    std::vector<float> logits_;
};

void test_throwing_cpu_read(const Fixture& f) {
    const tona::Gguf gv(f.vision);
    const VisionHparams vh = read_vision_hparams(gv);
    const auto px = fx::page_like(280, 196);
    const PreparedImage img = prepare_image({px.data(), 280, 196}, vh);
    Counts counts;
    LeasedPlan plan;
    plan.make = [&](const GpuArena&, const ReaderShape&) {
        ++counts.builds;
        GpuParts p;
        p.tower = std::make_unique<FixedTower>(counts, vh);
        return p;
    };
    plan.bytes = [](const ReaderShape&) { return size_t{1000}; };
    plan.n_vocab = 8;
    const auto host = std::make_shared<FakeHost>();
    const auto engine = make_leased_engine(std::make_unique<ThrowingCpu>(8), host, plan, vh);
    host->busy = true;
    engine->begin_page();
    bool threw = false;
    try {
        engine->encode_images({&img}, nullptr);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "the CPU read failed";
    }
    EXPECT(threw && counts.encodes == 0);
    host->busy = false;
    engine->begin_page();  // the next page
    const auto rows = engine->encode_images({&img}, nullptr);
    EXPECT(rows.size() == 1 && !rows[0].empty() && counts.encodes == 1 && counts.builds == 1);
}

// A page that starts while a chat model loads waits for the end of the load and then starts on the card
void test_waits_for_the_load(const Fixture& f) {
    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    host->loading = true;
    std::thread ends([&] {
        host->load_waits.wait(0, std::memory_order_acquire);
        host->loading = false;
    });
    model->begin_page();
    EXPECT(!host->loading && host->load_waits > 0);
    EXPECT(model->batch_size() == 16 && counts.builds == 1);
    ends.join();
}

// The CPU is certain to be sooner when the load needs longer than a page took on the CPU before: the page starts on
// the CPU without waiting, and asks for the card again at its first group, before any time of the CPU is measured
void test_cpu_sooner_then_back(const Fixture& f) {
    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    const auto px = fx::page_like(280, 196);
    const GenerateRequest req = request(px);
    host->busy = true;  // one page read wholly on the CPU: its time is known
    model->begin_page();
    model->generate(req);
    host->busy = false;
    host->loading = true;
    host->remaining_ms = 1e12;
    model->begin_page();
    EXPECT(host->load_waits == 0 && model->batch_size() == 1 && counts.builds == 0);
    host->loading = false;  // the load ends, and a chat holds the card during the layout call
    host->busy = true;
    model->generate(req);
    host->busy = false;
    model->begin_region(3);  // the CPU time of a group is not known yet: the card is asked all the same
    EXPECT(model->batch_size() == 16 && counts.builds == 1);
}

// With nothing known about the load, the page waits
void test_waits_when_nothing_is_known(const Fixture& f) {
    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    const auto px = fx::page_like(280, 196);
    host->busy = true;
    model->begin_page();
    model->generate(request(px));
    host->busy = false;
    host->loading = true;  // remaining time unknown (-1)
    std::thread ends([&] {
        host->load_waits.wait(0, std::memory_order_acquire);
        host->loading = false;
    });
    model->begin_page();
    EXPECT(host->load_waits > 0 && model->batch_size() == 16);
    ends.join();
}

// Regression test (P1-3): begin_page(cancel) stops waiting for a loading model immediately and falls back to CPU.
void test_wait_for_load_cancelled(const Fixture& f) {
    Counts counts;
    const auto host = std::make_shared<FakeHost>();
    const auto model = leased_model(f, host, counts);
    host->loading = true;
    std::atomic<bool> cancel{true};
    model->begin_page(&cancel);
    EXPECT(host->load_waits == 0 && model->batch_size() == 1);
}

// Regression test (P1-4): StreamGate suppresses already-emitted pieces on retry.
void test_stream_gate_dedups_retry() {
    std::vector<std::string> got;
    auto gate = std::make_shared<StreamGate>(StreamGate{[&](std::string_view p) { got.emplace_back(p); }});
    gate->emit("A");
    gate->emit("B");
    gate->reset_attempt();
    gate->emit("A");
    gate->emit("B");
    gate->emit("C");
    EXPECT(got.size() == 3 && got[0] == "A" && got[1] == "B" && got[2] == "C");
}

}  // namespace

int main() {
    return tona::test::run("test_mineru_leased", [&] {
        const Fixture f;
        test_leased_lifecycle(f);
        test_batch_loses_the_card(f);
        test_yield_and_smaller_shapes(f);
        test_back_to_the_card(f);
        test_cpu_read_watched(f);
        test_throwing_cpu_read(f);
        test_waits_for_the_load(f);
        test_cpu_sooner_then_back(f);
        test_waits_when_nothing_is_known(f);
        test_wait_for_load_cancelled(f);
        test_stream_gate_dedups_retry();
    });
}
