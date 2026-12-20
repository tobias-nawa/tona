// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What goes wrong: the release page and the model hub misbehave, a download breaks and goes on, an old config, an
// install that was there before, a developer build. Each ends on a screen that names what failed and one next action.
#include "core/port.h"
#include "tests/port_guard.h"
#include "tests/walk/walk_screens.h"

namespace tona::walk {

namespace {

// The wizard installs against a server that does `net` and the run ends
Screen failing(const std::string& path, Net net, const std::vector<std::string>& what, const std::string& keys = "") {
    return {path,
            [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb(), net);
                rig->keys("enter space down space enter");  // Ornith instead of Inkling: its terms would ask first
                rig->finish();
                if (!keys.empty()) rig->keys(keys).finish();
                return rig;
            },
            keys != "?", what};
}

// An old tona.conf: limits of 0 GB, as an earlier test run wrote them
constexpr const char* kOldConf =
    "TONA_PORT=8662\nTONA_RAM_GB='0'\nTONA_VRAM_GB='0'\nTONA_CTX=65536\nTONA_SEQS=1\nTONA_PRIORITY=balanced\n";

Screen with_conf(const std::string& path, const std::string& keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb(), Net::Ok, kOldConf);
                rig->keys(keys);
                return rig;
            }};
}

Screen existing(const std::string& path, bool dev, const std::string& keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb());
                if (dev)
                    rig->dev_install();
                else
                    rig->preinstall();
                rig->keys(keys);
                rig->finish();
                return rig;
            }};
}

std::string downs(int n) {
    std::string keys;
    for (int i = 0; i < n; i++) keys += " down";
    return keys;
}

// A second run: an earlier setup chose these models (settings of its tona.conf) and they are on disk
Screen second_run(const std::string& path, const std::string& keys, const std::string& after = "") {
    return {path, [=](World& w) {
                const std::vector<std::string> ids = {"ornith-1.5-35b-a3b", "cohere-transcribe-2.0",
                                                      "nemotron-3-diarization"};
                auto rig =
                    std::make_unique<Rig>(w, pc_16gb(), Net::Ok,
                                          "TONA_PORT=8662\nTONA_MODELS='ornith-1.5-35b-a3b,cohere-transcribe-2.0,"
                                          "nemotron-3-diarization'\n");
                rig->preinstall();  // first: it makes the install root, which only its owner may open
                rig->models_on_disk(ids);
                rig->keys(keys);
                rig->finish();
                if (!after.empty()) rig->keys(after);
                return rig;
            }};
}

// What a first run chose: English, no coding language ("None"), the text-to-audio model, speaker labels unticked
constexpr const char* kChosenConf =
    "TONA_PORT=8662\nTONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b,cohere-transcribe-2.0'\nTONA_"
    "LANGS=\nTONA_KNOWLEDGE_LANGS=en\n";

// A second run of that setup, its models on disk
Screen after_full_run(const std::string& path, const std::string& keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb(), Net::Ok, kChosenConf);
                rig->preinstall();
                rig->models_on_disk({"ornith-1.5-35b-a3b", "cohere-transcribe-2.0"});
                rig->keys(keys);
                rig->finish();
                return rig;
            }};
}

// A second run while the server of the first runs: it answers on the port of the file, and the plan of the run gives
// another context than the file
Screen after_run_with_server(const std::string& path, const std::string& keys) {
    return {path, [=](World& w) {
                in::set_port_probe([](int port) { return port == 8662 ? in::PortState::Ours : in::PortState::Free; });
                auto rig = std::make_unique<Rig>(w, pc_16gb(), Net::Ok,
                                                 std::string(kChosenConf) + "TONA_CTX=65536\nTONA_CTX_AUTO=1\n");
                tona::test::use_test_port_probe();
                rig->preinstall();
                rig->models_on_disk({"ornith-1.5-35b-a3b", "cohere-transcribe-2.0"});
                rig->keys(keys);
                rig->finish();
                rig->keys("enter");  // the Finish page
                return rig;
            }};
}

// A second run after a setup that stopped before it wrote tona.conf: only its marker is there
Screen after_stopped_run(const std::string& path, const std::string& keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb(), Net::Ok, "", kChosenConf);
                rig->keys(keys);
                rig->finish();
                return rig;
            }};
}

}  // namespace

std::vector<Screen> fault_screens() {
    std::vector<Screen> v;
    v.push_back(failing("fault/release-404", Net::NotFound, {"404", "manifest.json"}));
    v.push_back(failing("fault/release-404-log", Net::NotFound, {"404", "manifest.json"}, "l"));
    v.push_back(failing("fault/no-network", Net::Down, {"127.0.0.1"}));
    v.push_back(failing("fault/slow-network", Net::Slow, {"manifest.json"}));
    v.push_back(failing("fault/bad-signature", Net::BadSignature, {"signature"}));
    v.push_back(failing("fault/wrong-hash", Net::WrongAsset, {"does not match"}));
    v.push_back(failing("fault/developer-build", Net::DevBuild, {"developer build"}));
    v.push_back(failing("fault/model-wrong-bytes", Net::ModelBytes, {"published checksum"}));
    v.push_back(failing("fault/model-wrong-bytes-log", Net::ModelBytes, {"SHA-256"}, "l"));
    v.push_back(failing("fault/model-disk-full", Net::ModelFull, {"Not enough free space"}));
    v.push_back(failing("fault/model-no-permission", Net::ModelDenied, {"not allowed to write"}));
    v.push_back(failing("fault/model-gated", Net::ModelGated, {"huggingface"}));
    v.push_back(failing("fault/model-interrupted", Net::ModelCut, {"connection broke off"}));
    v.push_back(failing("fault/model-interrupted-help", Net::ModelCut, {"connection broke off"}, "?"));
    v.push_back(failing("fault/model-resumed", Net::ModelCut, {}, "enter"));
    v.push_back(with_conf("old-config/models", "enter"));
    v.push_back(with_conf("old-config/options", "enter o"));
    v.push_back(with_conf("old-config/advanced", "enter e"));
    v.push_back(with_conf("old-config/welcome", ""));
    v.push_back(existing("second-run/models", false, "enter"));
    v.push_back(existing("second-run/done", false, "enter enter"));
    v.push_back(second_run("second-run/models-on-disk", "enter"));
    v.push_back(second_run("second-run/done-kept", "enter" + downs(12) + " space enter enter", "enter"));
    v.push_back(after_full_run("second-run/choices-welcome", ""));
    v.push_back(after_full_run("second-run/choices-models", "enter"));
    v.push_back(after_run_with_server("second-run/server-running", "enter enter"));
    v.push_back(after_stopped_run("second-run/stopped-welcome", ""));
    v.push_back(after_stopped_run("second-run/stopped-models", "enter"));
    v.push_back(existing("dev-install/done", true, "enter enter"));
    return v;
}

}  // namespace tona::walk
