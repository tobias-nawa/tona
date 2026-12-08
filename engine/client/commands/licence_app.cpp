// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/licence_app.h"

#include <filesystem>
#include <optional>
#include <vector>

#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

std::optional<fs::path> find_licenses_file(const Env& env, const std::string& exe_path) {
    std::vector<fs::path> candidates;
    const std::string exe = exe_path.empty() ? install::self_exe() : exe_path;
    if (!exe.empty()) {
        const fs::path dir = fs::path(exe).parent_path();
        candidates.push_back(dir / "tona-LICENSES.txt");
        if (dir.has_parent_path()) {
            const fs::path parent = dir.parent_path();
            candidates.push_back(parent / "tona-LICENSES.txt");
            candidates.push_back(parent / "lib" / "tona-LICENSES.txt");
        }
    }
    if (!env.root.empty()) {
        const fs::path root(env.root);
        candidates.push_back(root / "current" / "tona-LICENSES.txt");
        candidates.push_back(root / "current" / "bin" / "tona-LICENSES.txt");
        candidates.push_back(root / "current" / "lib" / "tona-LICENSES.txt");
        candidates.push_back(root / "tona-LICENSES.txt");
    }
    std::error_code ec;
    for (const fs::path& p : candidates) {
        if (fs::is_regular_file(p, ec)) return p;
        ec.clear();
    }
    return std::nullopt;
}

std::string checkout_licence_tail(const fs::path& repo) {
    std::string out;
    std::error_code ec;
    const fs::path lic = repo / "LICENSE";
    if (fs::is_regular_file(lic, ec)) {
        const std::string body = install::read_file(lic.string());
        if (!body.empty()) {
            out += "\nFull license (" + install::native_path(lic.string()) + "):\n\n" + body;
            if (!out.ends_with('\n')) out.push_back('\n');
        }
    }
    ec.clear();
    const fs::path third_party = repo / "docs" / "contribute" / "licenses.md";
    if (fs::is_regular_file(third_party, ec))
        out += "\nThird-party dependency licenses: " + install::native_path(third_party.string()) + "\n";
    else
        out += "\nThird-party dependency licenses: docs/contribute/licenses.md\n";
    return out;
}

}  // namespace

std::string app_licence_text(const Env& env, const std::string& exe_path) {
    std::string out =
        "Tona\n"
        "License: MIT License\n"
        "Copyright (c) 2026 Tobias Nawa and the Tona contributors.\n"
        "Permission is hereby granted, free of charge, to use, copy, modify, merge, publish,\n"
        "distribute, sublicense, and/or sell copies of this software under the MIT License.\n";
    if (const std::optional<fs::path> bundled = find_licenses_file(env, exe_path)) {
        const std::string body = install::read_file(bundled->string());
        if (!body.empty()) {
            out +=
                "\nThird-party and shipped component licenses (" + install::native_path(bundled->string()) + "):\n\n";
            out += body;
            if (!out.ends_with('\n')) out.push_back('\n');
            return out;
        }
    }
    if (!env.repo.empty()) return out + checkout_licence_tail(fs::path(env.repo));
    out +=
        "\nThird-party licenses: tona-LICENSES.txt not found in this installation "
        "(see docs/contribute/licenses.md in the source repository).\n";
    return out;
}

}  // namespace tona::client
