// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <filesystem>
#include <fstream>
#include <string>

#include "core/catalog.h"
#include "core/config.h"
#include "core/flow.h"
#include "core/model_memory.h"
#include "core/port.h"
#include "core/release_steps.h"
#include "core/start.h"
#include "core/unit.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

void test_unit_quote_strips_control_newlines() {
    EXPECT(in::unit_quote("/home/u\nExecStartPre=/bin/evil") == "/home/uExecStartPre=/bin/evil");
    EXPECT(in::unit_quote("/home/u\r\n[Service]\nUser=root") == "/home/u[Service]User=root");
    EXPECT(in::unit_quote("/home/u with space\nExecStartPre=/bin/evil") ==
           "\"/home/u with spaceExecStartPre=/bin/evil\"");
    const std::string with_nul("/home/u\0hidden", 14);
    EXPECT(in::unit_quote(with_nul) == "/home/uhidden");
    EXPECT(in::unit_quote("\r\n") == "\"\"");

    const std::string rendered = in::render_unit("/home/u\nExecStartPre=/bin/evil");
    EXPECT(!rendered.contains("\nExecStartPre="));
    const std::string agent = in::render_agent_unit("/home/u\r\nUser=root");
    EXPECT(!agent.contains("\nUser=root"));
}

void test_make_start_port_autoselect() {
    TempDir dir("start-port");
    in::Target t;
    t.release = true;
    t.root = (dir.path() / "root").string();
    t.models_dir = (dir.path() / "models").string();
    t.cache_dir = (dir.path() / "cache").string();
    fs::create_directories(t.root);

    // Default port 8662 busy -> auto-selects 8663
    in::set_port_probe([](int p) { return p == 8662 ? in::PortState::Busy : in::PortState::Free; });
    in::Options o;
    o.backend = "cpu";
    in::Start st;
    in::FlowError err;
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8663);

    // Own server already listening on 8662 -> keeps 8662
    in::set_port_probe([](int p) { return p == 8662 ? in::PortState::Ours : in::PortState::Free; });
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8662);

    // Explicit --port is preserved even when busy
    in::set_port_probe([](int) { return in::PortState::Busy; });
    o.port = "8662";
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8662);

    // Existing config port is preserved even when busy
    o.port.clear();
    const fs::path conf = dir.path() / "tona.conf";
    std::ofstream(conf) << "TONA_PORT=8664\n";
    o.conf = conf.string();
    EXPECT(in::make_start(o, t, false, st, err) && st.had_conf && st.settings.port == 8664);

    in::set_port_probe({});
}

void test_models_dir_and_conf_persistence() {
    TempDir dir("models-dir-conf");
    in::Settings s;
    s.model = "coder-iq1_m";
    s.models_dir = (dir.path() / "custom-models").string();
    s.cache_dir = (dir.path() / "custom-cache").string();

    const std::string conf_text = in::render_release_conf(s);
    EXPECT(conf_text.contains("TONA_MODELS_DIR=" + s.models_dir));
    EXPECT(conf_text.contains("TONA_CACHE_DIR=" + s.cache_dir));

    const fs::path conf_file = dir.path() / "tona.conf";
    std::ofstream(conf_file) << conf_text;
    const in::Settings loaded = in::load(conf_file.string(), in::Settings{});
    EXPECT(loaded.models_dir == s.models_dir && loaded.cache_dir == s.cache_dir);

    const in::Target def_target = in::release_target((dir.path() / "root").string());
    const in::UnitSpec spec = in::unit_spec(loaded, def_target);
    EXPECT(spec.models_dir == s.models_dir && spec.prompt_cache == s.cache_dir);
    EXPECT(spec.model_file.starts_with(s.models_dir));

    const in::ServerLaunch launch = in::server_launch(spec, false);
    bool has_flag = false, has_env = false;
    for (size_t i = 0; i + 1 < launch.argv.size(); ++i)
        if (launch.argv[i] == "--models-dir" && launch.argv[i + 1] == s.models_dir) has_flag = true;
    for (const auto& [k, v] : launch.env)
        if (k == "TONA_MODELS_DIR" && v == s.models_dir) has_env = true;
    EXPECT(has_flag && has_env);
}

void test_audio_models_excluded_from_llm_primary_and_memory() {
    EXPECT(in::is_audio_model("parakeet-ultra"));
    EXPECT(in::is_audio_model("cohere-transcribe-2.0"));
    EXPECT(in::is_audio_model("nemotron-3-diarization"));
    EXPECT(!in::is_audio_model("coder-iq1_m"));

    in::Selection audio_only;
    audio_only.tasks = {"transcription"};
    audio_only.models = {"cohere-transcribe-2.0"};
    EXPECT(in::primary_model(audio_only).empty());
    const in::Settings s_audio = in::apply_selection(in::Settings{}, audio_only);
    EXPECT(s_audio.model.empty());
    EXPECT(in::models_of(s_audio) == std::vector<std::string>{"cohere-transcribe-2.0"});

    in::Selection mixed;
    mixed.tasks = {"transcription", "coding"};
    mixed.models = {"cohere-transcribe-2.0", "coder-iq1_m"};
    EXPECT(in::primary_model(mixed) == "coder-iq1_m");

    in::Settings bad;
    bad.model = "parakeet-ultra";
    EXPECT(in::render_release_conf(bad).contains("TONA_MODEL_ID=\n"));

    for (const char* id : {"parakeet-ultra", "cohere-transcribe-2.0", "nemotron-3-diarization"}) {
        const auto& mem = in::model_memory_of(id);
        EXPECT(mem.vram_min_gb(1) == 0.0 && mem.pin_all_gb() > 0.0 && mem.pin_all_gb() <= 3.0);
    }
}

}  // namespace

int main() {
    return tona::test::guard("unit", [&] {
        return run("unit", [&] {
            test_unit_quote_strips_control_newlines();
            test_make_start_port_autoselect();
            test_models_dir_and_conf_persistence();
            test_audio_models_excluded_from_llm_primary_and_memory();
        });
    });
}
