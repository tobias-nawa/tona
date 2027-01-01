// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared by the client tests: an offer and a catalog like the real ones (Coder, Ornith, Bolt and one model that is
// coming), recorded-shape /status documents, and a UI state built from them. No terminal, no server.
#pragma once

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "client/commands/service_cmd.h"
#include "client/views/text.h"
#include "client/views/ui.h"
#include "client/views/view.h"
#include "offer/offer.h"
#include "testing/test_support.h"

namespace tona::test {

namespace cl = tona::client;
namespace in = tona::install;

// The tasks of the offer data plus one that is coming: the data has none now, and the "coming" paths still need tests.
// Use it with offer::ScopedTaskFixture.
inline std::vector<tona::offer::Task> tasks_with_a_coming_one() {
    std::vector<tona::offer::Task> tasks = tona::offer::tasks();
    tasks.push_back({"speech", "Speech", "talk to the engine", false, "Speech is coming in a later release."});
    return tasks;
}

// `tona start` asks the server for its first sign of life: tests answer for it (no network, a port of a real server
// may be in use), and the wait is a few milliseconds. The default answer is a server that is alive and does not
// answer; a test replaces `status` and `ended` through start_watch().
struct QuickStartWatch {
    QuickStartWatch() {
        cl::StartWatch& w = cl::start_watch();
        w = {};
        w.status = [](const cl::Env&) { return cl::parse_status({}, false, ""); };
        w.ended = [](const cl::Env&) { return false; };
        w.wait = std::chrono::milliseconds(30), w.step = std::chrono::milliseconds(10);
    }
    ~QuickStartWatch() { cl::start_watch() = {}; }
    QuickStartWatch(const QuickStartWatch&) = delete;
    QuickStartWatch& operator=(const QuickStartWatch&) = delete;
};

inline std::string read_text(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline bool has(const std::string& text, const std::string& part) { return text.contains(part); }

inline std::string joined(const cl::Lines& lines) {
    std::string s;
    for (const std::string& l : lines) s += l + "\n";
    return s;
}

inline cl::ModelCard card(const std::string& id, const std::string& name, double gb, std::vector<std::string> strong) {
    cl::ModelCard c;
    c.id = id, c.name = name, c.size_gb = gb, c.strong = std::move(strong), c.tasks = {"coding"};
    c.license = "MIT", c.license_checked = false;
    return c;
}

inline cl::Offer test_offer() {
    cl::Offer o;
    o.tasks = {{"coding", "Coding", false}, {"knowledge", "Knowledge", false}};
    cl::ModelCard coder = card("coder-iq1_m", "Coder", 55, {"Python", "JavaScript", "C#"});
    coder.recommended_for = {"coding"};
    coder.decode_tok_s = 96, coder.speed_context = 16000, coder.speed_basis = cl::Basis::Measured;
    cl::ModelCard ornith = card("ornith-1.5-35b-a3b", "Ornith", 21, {"Rust", "Go"});
    ornith.alternative_for = {"coding"};
    ornith.decode_tok_s = 120, ornith.speed_context = 16000, ornith.speed_basis = cl::Basis::Measured,
    ornith.weak_note = "measurement running";
    cl::ModelCard bolt = card("nemotron-bolt-74b-a9b-24gb", "Bolt", 41, {});
    bolt.tasks = {"knowledge"}, bolt.recommended_for = {"knowledge"};
    cl::ModelCard coming;
    coming.name = "Qwen3.8 27B", coming.coming = true, coming.note = "vendor says strong, being built in";
    coming.tasks = {"coding"};
    o.cards = {coder, ornith, bolt, coming};
    return o;
}

inline in::ModelInfo info(const std::string& id, const std::string& file, bool present,
                          const std::string& kind = "model") {
    in::ModelInfo m;
    m.id = id, m.title = id, m.kind = kind, m.first_file = file, m.present = present, m.tested = true;
    return m;
}

inline std::vector<in::ModelInfo> test_catalog() {
    return {info("coder-iq1_m", "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf", true),
            info("ornith-1.5-35b-a3b", "Ornith-1.5-35B-Q4_K_M.gguf", true),
            info("nemotron-bolt-74b-a9b-24gb", "bolt.gguf", false),
            info("mtp-q8_0", "mtp.gguf", true, "drafter"),
            info("coder-iq1_m-mmproj", "mmproj-Qwen3.8-Flash-Next-BF16.gguf", true, "mmproj"),
            info("ornith-1.5-35b-a3b-mmproj", "mmproj-Ornith-1.5-35B-BF16.gguf", true, "mmproj")};
}

// A state like the Start page of the design: Ornith running with two conversations
inline cl::UiState test_state(const std::string& status_file, const std::string& dir) {
    cl::UiState s;
    s.offer = test_offer(), s.catalog = test_catalog();
    const nlohmann::json status = nlohmann::json::parse(read_text(dir + "/" + status_file));
    s.server = cl::parse_status(status, true, "");
    s.loaded_id = "coder-iq1_m";
    s.ram_total_gb = 64, s.vram_total_gb = 16;
    s.rates = {0, 114, 116, 116, 118, 116, 116, 117, 115, 116};
    s.projects = {"api-core", "shop"};
    s.now = 1763925000;
    return s;
}

}  // namespace tona::test
