// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "tests/walk/walk_world.h"

#include <cstdlib>

#include "core/catalog.h"
#include "core/model_fetch.h"
#include "core/policy/use_policy.h"
#include "core/progress.h"
#include "core/sys.h"

namespace tona::walk {

namespace fs = std::filesystem;
using tona::test::Route;

namespace {

constexpr const char* kManifest = "/releases/latest/download/manifest.json";

// A manifest that names the files of `platform` (the walker runs on every OS; the wizard asks for its own platform).
// The host's files and those of `platform` swap places: on a macOS host the "other platform" file of make_release is
// a Linux one, and renaming only the host's files would give Linux two bin/tona-server entries.
tona::test::FakeRelease for_platform(tona::test::FakeRelease r, const std::string& platform) {
    const std::string host(update::kPlatform);
    for (nlohmann::json& f : r.manifest["files"])
        if (f["platform"] == host)
            f["platform"] = platform;
        else if (f["platform"] == platform)
            f["platform"] = host;
    r.manifest["runtime_locks"] = {{platform, r.manifest["runtime_locks"][std::string(update::kPlatform)]}};
    r.sign(tona::test::main_key());
    return r;
}

}  // namespace

World::World(std::string shims) : release_(tona::test::make_release("1.0.0", 7)), shims_(std::move(shims)) {
    // The service managers of the machine stay out of reach: the shims log and fail. Nothing else is on the path, so
    // the coding agents and tools of the machine do not show on the last page.
    tona::test::set_env("PATH", shims_.c_str());
    terms_.set("/terms", Route(kTermsPage));
    in::set_policy_source([this](const in::CatalogEntry& e) {
        const Terms t = terms_mode.load();
        if ((t == Terms::Reachable || t == Terms::Slow) && e.id == "inkling-2-mini-iq3_s")
            return in::UsePolicy{"Model Acceptable Use Policy", terms_url(), in::policy_hash(kTermsText), "2026-11-30"};
        if (t == Terms::Unreachable && e.id == "ornith-1.5-35b-a3b")
            return in::UsePolicy{"Model Acceptable Use Policy", "http://127.0.0.1:1/terms", "", "2026-11-30"};
        return in::UsePolicy{};
    });
}

World::~World() { in::set_policy_source({}); }

std::string World::terms_url() const { return "http://127.0.0.1:" + std::to_string(terms_.port()) + "/terms"; }

void World::serve(Net net) {
    releases_.serve_latest(release_);
    if (net == Net::NotFound) {
        Route gone;
        gone.status = 404;
        releases_.set(kManifest, gone);
    } else if (net == Net::Slow) {
        Route late(release_.manifest_text);
        late.delay_ms = 2500;
        releases_.set(kManifest, late);
    } else if (net == Net::BadSignature) {
        tona::test::FakeRelease other = release_;
        other.sign(tona::test::other_key());
        releases_.set(std::string(kManifest) + ".minisig", Route(other.signature));
    } else if (net == Net::WrongAsset) {
        for (const auto& [asset, content] : release_.assets) {
            std::string bytes = content;
            bytes[0] = bytes[0] == 'z' ? 'y' : 'z';
            releases_.set("/releases/download/v" + release_.version + "/" + asset, Route(bytes));
        }
    }
}

in::ReleaseSources World::sources(Net net, const fs::path& root, const std::string& platform) {
    serve(net);
    const tona::test::FakeRelease r = for_platform(release_, platform);
    if (net == Net::Ok) {
        releases_.set(kManifest, Route(r.manifest_text));
        releases_.set(std::string(kManifest) + ".minisig", Route(r.signature));
    }
    in::ReleaseSources src;
    src.update = tona::test::make_env(releases_, root.parent_path());
    src.update->layout.root = root;
    src.update->platform = platform;
    src.update->fetch.read_seconds = net == Net::Slow ? 1 : 5;
    if (net == Net::Down)
        src.update->base = update::parse_base("http://127.0.0.1:1/releases").value_or(src.update->base);
    src.models.base = "http://127.0.0.1:" + std::to_string(models_.port());
    src.models.fetch.allow_http_loopback = true;
    src.models.fetch.connect_seconds = 3;
    src.models.fetch.read_seconds = 5;
    src.models.attempts = 1;
    return src;
}

in::CatalogEntry World::small_entry(const std::string& id) const {
    const in::CatalogEntry* real = in::find_entry(id);
    in::CatalogEntry e = *real;
    const std::string body = small_body();
    update::Sha256 h;
    h.update(body.data(), body.size());
    const auto d = h.finish();
    e.files = {real->files.front()};
    e.files[0].size = body.size(), e.files[0].sha256 = update::to_hex(d.data(), d.size());
    e.files[0].repo.clear(), e.files[0].revision.clear();
    return e;
}

std::string World::model_path(const in::CatalogEntry& e) const {
    return "/" + e.repo + "/resolve/" + e.revision + "/" + e.files[0].path;
}

}  // namespace tona::walk
