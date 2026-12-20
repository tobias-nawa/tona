// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The labels of the run page are fixed when the plan is made: a model that the install itself just put on the disk
// still reads "Download and verify", not "(already here)". Also the key hint of the last page.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>

#include "core/catalog.h"
#include "tests/tui_driver.h"

// After the project headers: windows.h defines `far` and `near` as macros, which are member names there
#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#endif

using namespace tona::test;
using namespace tona::test::tui;

namespace {

// The files of one catalog entry at their pinned sizes, sparse so that no disk is used
void put_model_files(const std::filesystem::path& models, const std::string& id) {
    const in::CatalogEntry* e = in::find_entry(id);
    if (!e) return;
    for (const in::ModelFile& f : e->files) {
        std::filesystem::create_directories(models / id);
        const std::filesystem::path p = models / id / f.name();
        std::ofstream(p).close();
#ifdef _WIN32
        HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD bytes = 0;
            DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes, nullptr);
            CloseHandle(h);
        }
#endif
        std::filesystem::resize_file(p, f.size);
    }
}

void test_model_label_stays_after_the_step() {
    Session s(amd_pc());
    const std::filesystem::path models = s.home() / "root" / "models";
    std::promise<void> go;
    std::shared_future<void> wait = go.get_future().share();
    s.wizard().set_step_runner([&models, wait](const in::Step& st, const std::string&, const in::LineFn& l) {
        l("(test)");
        if (st.title.starts_with("Expert profile ")) wait.wait();  // runs after the model steps
        // "Fetch and verify <id> (SHA-256)"
        const std::string prefix = "Fetch and verify ";
        if (!st.title.starts_with(prefix)) return 0;
        const size_t from = prefix.size();
        const std::string id = st.title.substr(from, st.title.find(' ', from) - from);
        put_model_files(models, id);
        return 0;
    });
    s.keys("enter space down space enter");  // Inkling off, Ornith on: Inkling's terms would ask for a licence page
    SEE(s, "Setting up Tona");
    for (int i = 0; i < 200 && !s.screen().contains("▸  Expert profile"); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    SEE(s, "✓  Download and verify: Ornith 1.5 35B");
    NOT_SEE(s, "(already here)");
    NOT_SEE(s, "Verify: ");
    go.set_value();
    s.wizard().wait_installed();
}

// The last page offers [k] only where there is a key to show (the case without a key is a stored screen: ready/no-key)
void test_key_hint_with_a_key() {
    Session s(amd_pc());
    s.keys("enter space enter");  // Inkling off: its terms would ask for a licence page first
    s.wizard().wait_installed();
    s.keys("enter");
    SEE(s, "Tona is ready");
    SEE(s, "k key");
    SEE(s, "[k] reveal");
}

}  // namespace

int main() {
    return run("tui_labels", [] {
        test_model_label_stays_after_the_step();
        test_key_hint_with_a_key();
    });
}
