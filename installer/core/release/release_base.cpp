// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/release/release_base.h"

#include "base/env.h"
#include "core/sys.h"
#include "update/activate.h"

namespace tona::install {

std::string_view own_version() {
#if defined(TONA_BUILD_VERSION)
    return TONA_BUILD_VERSION;
#else
    return {};
#endif
}

std::optional<update::UpdateBase> setup_release_base(std::string_view build_version, std::string& error) {
    const bool overridden = tona::env::text("TONA_UPDATE_BASE") != nullptr;
    if (!overridden && build_version.empty()) {
#ifdef _WIN32  // `just install` is a bash script that makes symbolic links: it is not an installation path on Windows
        error =
            "This tona setup is a developer build and cannot install a signed release. Download tona-install from "
            "the release page.";
#else
        error =
            "This tona setup is a developer build and is not installed, so it cannot install a signed release. Run "
            "`just install` first and then `tona setup`, or download tona-install from the release page.";
#endif
        return std::nullopt;
    }
    std::optional<update::UpdateBase> base = update::resolve_base(error);
    if (base) base->pinned_version = std::string(build_version);
    return base;
}

bool is_developer_install(std::string_view build_version, const update::Layout& layout) {
    return build_version.empty() && update::linked_version(layout, "current") == "dev";
}

Step developer_install_step(const Target& t) {
    return {"Program: developer build from this checkout (not signed)",
            "(installed by just install into " + native_path(t.root) + "; nothing to fetch)", true,
            [](const LineFn&) { return 0; }};
}

// A 404 on the signature or manifest means the server holds no such release: a build that was made before its release,
// or one from a checkout. The raw answer alone sends the person searching for a network fault.
std::string hinted(const std::string& error) {
    if (!error.contains("HTTP 404")) return error;
    return error +
           "\nNo such release is published. Download tona-install from the release page, or run `just install` in a "
           "checkout.";
}

std::string pinned_mismatch(const update::UpdateBase& base, const std::string& manifest_version) {
    if (base.pinned_version.empty() || base.pinned_version == manifest_version) return "";
    return "the manifest at " + base.manifest_url() + " is for version " + manifest_version + ", not " +
           base.pinned_version;
}

}  // namespace tona::install
