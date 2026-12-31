// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The failed-download page: the first choice follows the kind of failure the fetch step reported, never the wording
// of its message.
#include <string>

#include "tests/tui/tui_driver.h"
#include "tui.h"

using namespace tona::test;
using namespace tona::test::tui;
namespace in = tona::install;

namespace {

using K = in::FailureKind;
using C = in::FailChoice;

void test_plan_per_kind() {
    const auto first = [](K k, bool fits = false) { return in::failed_plan(k, fits).choices.front(); };
    EXPECT(first(K::Network) == C::Resume);
    EXPECT(first(K::Other) == C::Resume);
    EXPECT(first(K::None) == C::Resume);
    EXPECT(first(K::HashMismatch) == C::DownloadAgain);  // the partial file is gone: nothing to resume
    EXPECT(first(K::Gated) == C::QuitSetToken);
    EXPECT(first(K::NoPermission) == C::QuitFixPermissions);
    EXPECT(first(K::DiskFull, false) == C::FreeSpace);
    EXPECT(first(K::DiskFull, true) == C::Resume);  // only after the free space, read again, holds the rest
    for (K k : {K::Gated, K::DiskFull, K::NoPermission, K::Network, K::HashMismatch, K::Other})
        EXPECT(in::failed_plan(k, false).preselect == 0);
    // a retry that cannot work is not offered at all for a gated model; the way out is another selection
    const auto gated = in::failed_plan(K::Gated, true);
    for (C c : gated.choices) EXPECT(c != C::Resume && c != C::DownloadAgain);
    const auto full = in::failed_plan(K::DiskFull, false);
    for (C c : full.choices) EXPECT(c != C::Resume);
}

// The sentence about kept files is said only when bytes are on disk
void test_files_sentence() {
    EXPECT(in::failed_files_sentence(K::Gated, false).empty());
    EXPECT(in::failed_files_sentence(K::Network, false).empty());
    EXPECT(in::failed_files_sentence(K::Network, true).contains("stays"));
    EXPECT(in::failed_files_sentence(K::HashMismatch, false).contains("removed"));  // true with or without bytes
}

// A run whose model download stops with `kind` and a message that says nothing a reader of text could use
Session& fail_with(Session& s, K kind) {
    s.wizard().set_step_runner([kind](const in::Step& st, const std::string&, const in::LineFn& l) {
        if (!st.title.starts_with("Fetch and verify")) return 0;
        l("Failed: raw words of a library");
        if (st.failure) *st.failure = {kind, "One plain sentence for every kind."};
        return 1;
    });
    s.keys("enter enter y");  // the default selection has a model with its own terms: the Licenses page asks first
    s.wizard().wait_installed();
    return s;
}

void test_page_per_kind() {
    {
        Session s(amd_pc());
        SEE(fail_with(s, K::Network), "Download failed");
        SEE(s, "One plain sentence for every kind.");
        NOT_SEE(s, "raw words of a library");  // the raw text is in the log only
        s.keys("l");
        SEE(s, "raw words of a library");
        s.keys("l");
        SEE(s, "Step ");
        SEE(s, "▸ Resume");
        NOT_SEE(s, "Here we go");
        NOT_SEE(s, "Step failed (status");  // the step said why already
    }
    {
        Session s(amd_pc());
        SEE(fail_with(s, K::Gated), "▸ Quit, set HF_TOKEN, then run tona setup again");
        SEE(s, "Go back and untick this model");
        NOT_SEE(s, "Resume");
        NOT_SEE(s, "What was downloaded so far");  // a refused repository downloaded nothing
    }
    {
        Session s(amd_pc());
        SEE(fail_with(s, K::NoPermission), "▸ Quit, fix the permissions of the models folder");
        SEE(s, "Resume");
    }
    {
        Session s(amd_pc());
        SEE(fail_with(s, K::HashMismatch), "▸ Download again");
        SEE(s, "removed");
    }
}

void test_disk_full_rereads_the_free_space() {
    for (const bool freed : {false, true}) {
        Session s(amd_pc());
        s.wizard().set_free_disk_probe([freed] { return freed ? int64_t{900'000'000'000} : int64_t{1'000'000'000}; },
                                       std::chrono::milliseconds(5000));
        fail_with(s, K::DiskFull);
        if (freed) {
            SEE(s, "▸ Resume");
            NOT_SEE(s, "Free space or choose another folder");
        } else {
            SEE(s, "▸ Free space or choose another folder");
            NOT_SEE(s, "Resume");
        }
    }
}

void test_untick_returns_to_the_models() {
    Session s(amd_pc());
    fail_with(s, K::Gated).keys("down enter");
    NOT_SEE(s, "Download failed");
    SEE(s, "Untick the model that could not be downloaded");
}

}  // namespace

int main() {
    return run("tui_failed", [] {
        test_plan_per_kind();
        test_files_sentence();
        test_page_per_kind();
        test_disk_full_rereads_the_free_space();
        test_untick_returns_to_the_models();
    });
}
