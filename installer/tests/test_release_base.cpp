// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which release `tona setup` fetches: its own version, never "latest" (GitHub's latest skips prereleases).
#include <filesystem>
#include <string>

#include "core/release/release_base.h"
#include "core/release/release_steps.h"
#include "testing/test_support.h"
#include "update/activate.h"
#include "update/tests/update_testkit.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

void test_release_build_pins_its_version() {
    unset_env("TONA_UPDATE_BASE");
    std::string error;
    const auto base = in::setup_release_base("1.0.0-rc.3", error);
    EXPECT(base.has_value() && error.empty());
    if (!base) return;
    EXPECT(base->manifest_url() == "https://github.com/tobias-nawa/tona/releases/download/v1.0.0-rc.3/manifest.json");
    EXPECT(base->signature_url() == base->manifest_url() + ".minisig");
    EXPECT(base->asset_url("1.0.0-rc.3", "a.bin") ==
           "https://github.com/tobias-nawa/tona/releases/download/v1.0.0-rc.3/a.bin");
}

void test_developer_build_stops_early() {
    unset_env("TONA_UPDATE_BASE");
    std::string error;
    EXPECT(!in::setup_release_base("", error).has_value());
    EXPECT(error.contains("developer build") && error.contains("tona-install"));
#ifndef _WIN32
    EXPECT(error.contains("just install"));
#else
    EXPECT(!error.contains("just install"));
#endif
}

void test_override_changes_the_server_not_the_version() {
    set_env("TONA_UPDATE_BASE", "http://127.0.0.1:9/r");
    std::string error;
    auto base = in::setup_release_base("1.0.0", error);
    EXPECT(base && base->allow_http_loopback);
    EXPECT(base && base->manifest_url() == "http://127.0.0.1:9/r/download/v1.0.0/manifest.json");
    base = in::setup_release_base("", error);  // a developer build with a test server: its latest
    EXPECT(base && base->manifest_url() == "http://127.0.0.1:9/r/latest/download/manifest.json");
    set_env("TONA_UPDATE_BASE", "http://evil.example/r");
    EXPECT(!in::setup_release_base("1.0.0", error).has_value() && error.contains("TONA_UPDATE_BASE"));
    unset_env("TONA_UPDATE_BASE");
}

void test_updater_base_stays_latest() {
    const auto base = tona::update::parse_base("https://example.org/r");
    EXPECT(base && base->manifest_url() == "https://example.org/r/latest/download/manifest.json");
}

void test_pinned_install_and_errors(const fs::path& dir) {
    const FakeRelease r = make_release("0.3.0", 3);
    TestServer srv;
    srv.set("/releases/download/v0.3.0/manifest.json", Route(r.manifest_text));
    srv.set("/releases/download/v0.3.0/manifest.json.minisig", Route(r.signature));
    for (const auto& [asset, content] : r.assets) srv.set("/releases/download/v0.3.0/" + asset, Route(content));
    in::ReleaseSources src;
    src.update = make_env(srv, dir / "ok");
    src.update->base.pinned_version = "0.3.0";
    in::Target t = in::release_target(src.update->layout.root.string());
    t.unit_dir = (dir / "units").string(), t.bin_dir = (dir / "bin").string();
    EXPECT(tona::update::check_for_update(*src.update).kind != tona::update::CheckOutcome::Kind::Failed);
    EXPECT(in::pinned_mismatch(src.update->base, "0.3.0").empty());
    EXPECT(in::pinned_mismatch(src.update->base, "0.2.0").contains("not 0.3.0"));

    // Nothing at the pinned address: the error names the address
    src.update = make_env(srv, dir / "missing");
    src.update->base.pinned_version = "9.9.9";
    const auto check = tona::update::check_for_update(*src.update);
    EXPECT(check.kind == tona::update::CheckOutcome::Kind::Failed);
    EXPECT(check.error.contains(srv.base() + "/download/v9.9.9/manifest.json.minisig") && check.error.contains("404"));

    // The signature is there, the manifest is not
    srv.set("/releases/download/v8.8.8/manifest.json.minisig", Route(r.signature));
    src.update = make_env(srv, dir / "nomanifest");
    src.update->base.pinned_version = "8.8.8";
    const auto half = tona::update::check_for_update(*src.update);
    EXPECT(half.error.contains("manifest download failed (" + srv.base() + "/download/v8.8.8/manifest.json)"));

    // The step says what the 404 means and what to do, not only the address
    src.update = make_env(srv, dir / "unpublished");
    src.update->base.pinned_version = "9.9.9";
    t = in::release_target(src.update->layout.root.string());
    std::string text;
    EXPECT(in::plan_release_steps({}, {}, t, src)[0].action([&](const std::string& l) { text += l + "\n"; }) != 0);
    EXPECT(text.contains("Nothing installed:") && text.contains("No such release is published") &&
           text.contains("just install"));
}

void test_developer_install_skips_the_download(const fs::path& dir) {
    unset_env("TONA_UPDATE_BASE");
    const fs::path root = dir / "dev-root";
    fs::create_directories(root / "versions/dev/bin");
    in::Target t = in::release_target(root.string());
    const std::vector<in::Step> before = in::plan_release_steps({}, {}, t, {});
    EXPECT(before[0].title.starts_with("Fetch the signed release") && !before[0].done);
    std::vector<std::string> lines;
    EXPECT(before[0].action([&](const std::string& l) { lines.push_back(l); }) != 0);
    EXPECT(!lines.empty() && lines.back().contains("developer build"));  // a developer build that is not installed

    const tona::update::Layout layout{t.root};
    tona::update::activate_version(layout, "dev");  // the link `current` -> versions/dev, made as the updater makes it
    EXPECT(in::is_developer_install("", layout) && !in::is_developer_install("1.0.0", layout));
    const std::vector<in::Step> after = in::plan_release_steps({}, {}, t, {});
    EXPECT(after[0].title == "Program: developer build from this checkout (not signed)" && after[0].done);
    EXPECT(after[0].action([](const std::string&) {}) == 0);
    EXPECT(after.size() == before.size());  // every other step stays
}

}  // namespace

int main() {
    return run("release_base", [] {
        TempDir dir("release-base");
        test_release_build_pins_its_version(), test_developer_build_stops_early(),
            test_override_changes_the_server_not_the_version();
        test_updater_base_stays_latest(), test_pinned_install_and_errors(dir.path()),
            test_developer_install_skips_the_download(dir.path());
    });
}
