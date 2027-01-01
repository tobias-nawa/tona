// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Drives the wizard of `tona setup` with keys, as a person at the terminal would, and reads the screen as text. The
// keys are the ones of scripts/screenshot-tui.py: enter tab btab esc space backspace up down left right, ctrl-<letter>,
// text:<characters>, or one character. In-process: no terminal, no thread but the installation's own.
#pragma once

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/catalog.h"
#include "core/flow.h"
#include "core/module.h"
#include "testing/test_support.h"
#include "tests/port_guard.h"
#include "tests/sized_file.h"
#include "tui.h"

namespace tona::test::tui {

namespace in = tona::install;

// A machine the tests can reason about: 64 GB, 16 GB card, 500 GB free
inline in::Hardware amd_pc(const std::string& os = "linux") {
    in::Hardware h;
    h.os = os, h.distro = os == "linux" ? "fedora" : "", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD";
    h.cpu_family = 26, h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.cores = 16, h.threads = 32, h.ram_total = int64_t{64} << 30, h.ram_avail = static_cast<int64_t>(50e9);
    h.ram_gbs = 72;
    h.kfd_access = true, h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = 0x7590, g.vendor = "AMD", g.arch = "gfx1200";
    g.name = "AMD Radeon RX 9070 XT", g.vram_total = int64_t{16} << 30, g.vram_used = static_cast<int64_t>(1.6e9);
    h.gpus = {g};
    return h;
}

// The files of a model and of its companions (drafter, vision tower) in `models_dir`, with the pinned sizes: a second
// run sees the model as on disk. Sparse on every system (see sized_file.h), so a 20 GB model takes no space.
inline void put_model_files(const std::string& models_dir, const std::string& id) {
    const std::string drafter = in::drafter_entry_id(in::default_drafter(id), id);
    const std::string mmproj = in::mmproj_entry_id(id);
    for (const std::string& entry : {id, drafter, mmproj}) {
        const in::CatalogEntry* e = entry.empty() ? nullptr : in::find_entry(entry);
        if (!e) continue;
        const std::filesystem::path dir = in::model_dir(models_dir, *e);
        std::filesystem::create_directories(dir);
        for (const in::ModelFile& f : e->files) {
            make_sized_file(dir / f.name(), f.size);
        }
    }
}

inline in::Hardware mac_pc() {
    in::Hardware h = amd_pc("macos");
    h.distro_name = "macOS 15", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple",
    h.disk_path = "/Users/x/.local/share/tona";
    // the 32 GB M1 Max: the GPU may wire 78% of the memory (the working set macOS reports)
    h.cores = h.threads = 10, h.ram_total = int64_t{32} << 30, h.ram_avail = static_cast<int64_t>(20e9);
    h.cpu_family = 0, h.avx2 = h.avx512 = h.avx512_vnni = false, h.ram_gbs = 400;
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max";
    g.vram_total = static_cast<int64_t>(static_cast<double>(h.ram_total) * 0.78);
    h.gpus = {g};
    return h;
}

inline in::Hardware nvidia_pc() {
    in::Hardware h = amd_pc();
    in::Gpu g;
    g.vendor = "NVIDIA", g.name = "GeForce RTX 3060", g.vram_total = 12'884'901'888;
    h.gpus = {g};
    return h;
}

inline std::vector<ftxui::Event> parse_keys(const std::string& keys) {
    using ftxui::Event;
    static const std::map<std::string, Event> named = {
        {"enter", Event::Return},         {"tab", Event::Tab},
        {"btab", Event::TabReverse},      {"esc", Event::Escape},
        {"space", Event::Character(' ')}, {"backspace", Event::Backspace},
        {"up", Event::ArrowUp},           {"down", Event::ArrowDown},
        {"left", Event::ArrowLeft},       {"right", Event::ArrowRight}};
    std::vector<Event> out;
    std::istringstream is(keys);
    for (std::string k; is >> k;) {
        if (const auto it = named.find(k); it != named.end()) {
            out.push_back(it->second);
        } else if (k.starts_with("ctrl-") && k.size() == 6) {
            out.push_back(Event::Special(std::string(1, static_cast<char>(k[5] & 0x1f))));
        } else if (k.starts_with("text:")) {
            for (char c : k.substr(5)) out.push_back(Event::Character(c));
        } else if (k.size() == 1) {
            out.push_back(Event::Character(k[0]));
        } else {
            check(false, __FILE__, __LINE__, ("unknown key: " + k).c_str());
        }
    }
    return out;
}

// The wizard on `h`, installing below `dir`; no step downloads or installs anything
inline std::unique_ptr<in::Wizard> make_wizard(in::Hardware h, const std::filesystem::path& dir,
                                               in::Options opts = {}) {
    in::Start st;
    st.h = std::move(h);
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    if (st.module) st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    auto w = std::make_unique<in::Wizard>(std::move(st), std::move(opts), in::release_target((dir / "root").string()));
    in::PathEnv env;
    env.home = dir.string(), env.shell = "/bin/zsh", env.path = "/usr/bin";
    w->set_path_env(env);
    w->set_step_runner([](const in::Step&, const std::string&, const in::LineFn& l) {
        l("(test)");
        return 0;
    });
    return w;
}

// One run of the wizard: keys in, screens out
class Session {
public:
    // The install root and the home (profiles, state) are below one temporary folder, so Enter on the Finish page
    // writes nothing of this machine
    explicit Session(in::Hardware h, const char* name = "tui-flow", in::Options opts = {})
        : dir_(name), w_(make_wizard(std::move(h), dir_.path(), std::move(opts))) {}
    ~Session() { w_->wait_installed(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Session& keys(const std::string& k) {
        for (const ftxui::Event& e : parse_keys(k)) w_->press(e);
        return *this;
    }
    std::string screen() { return w_->screen_text(); }
    in::Wizard& wizard() { return *w_; }
    const std::filesystem::path& home() const { return dir_.path(); }

private:
    TempDir dir_;
    std::unique_ptr<in::Wizard> w_;
};

// The text of the screen contains `what`; on a miss the screen is printed, so the failure can be read without a rerun
inline void expect_screen(Session& s, const std::string& what, const char* file, int line) {
    const std::string text = s.screen();
    if (text.contains(what)) return;
    std::fprintf(stderr, "screen does not contain \"%s\":\n%s\n", what.c_str(), text.c_str());
    check(false, file, line, what.c_str());
}
inline void expect_no_screen(Session& s, const std::string& what, const char* file, int line) {
    const std::string text = s.screen();
    if (!text.contains(what)) return;
    std::fprintf(stderr, "screen contains \"%s\":\n%s\n", what.c_str(), text.c_str());
    check(false, file, line, what.c_str());
}

#define SEE(s, what) ::tona::test::tui::expect_screen(s, what, __FILE__, __LINE__)
#define NOT_SEE(s, what) ::tona::test::tui::expect_no_screen(s, what, __FILE__, __LINE__)

}  // namespace tona::test::tui
