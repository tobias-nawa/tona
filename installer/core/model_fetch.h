// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fetching a model at its pinned revision, with the same checks as tools/get_model.py: every file has the size and the
// SHA-256 of the signed catalog (catalog.h), a download is resumed from its .part file, a file is hashed once and then
// carries a verification mark next to it (same JSON as get_model.py, so both tools accept each other's files).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

#include "core/catalog.h"
#include "core/steps.h"
#include "update/fetch.h"

namespace tona::install {

// The access token the user set for the hub (HF_TOKEN), empty when none is set. Tona never creates or asks for one: a
// gated repository needs the user's own acceptance on the hub (licence.h, gated_message).
std::string hf_token_from_env();

// The hub address; a build for the end-to-end test (TONA_E2E_PUBLIC_KEY) reads TONA_E2E_MODEL_BASE instead
std::string default_model_base();
// Plain http to 127.0.0.1 only for such a base, never otherwise
update::FetchConfig default_model_fetch();

struct ModelSource {
    std::string base = default_model_base();
    std::string token = hf_token_from_env();            // sent to the first address only (update/fetch.h)
    update::FetchConfig fetch = default_model_fetch();  // tests allow loopback http here
    int attempts = 5;                                   // each continues where the last one stopped
};

std::string model_url(const ModelSource& src, const CatalogEntry& e, const ModelFile& f);

// SHA-256 of a whole file as hex; empty if it cannot be read
// `on_bytes` gets the bytes hashed so far, once per chunk
std::string sha256_of_file(const std::filesystem::path& file, const std::function<void(uint64_t)>& on_bytes = {});

// The mark says: this file (size, mtime) has this SHA-256. No hashing.
bool file_marked_verified(const std::filesystem::path& file, const ModelFile& want);

// Fetches all files of `e` into <models_dir>/<id>/ and verifies them. Files found in `from_dir` (may be empty) are
// verified and linked instead. Returns an error text, empty on success. A refusal of a gated repository (401, 403)
// returns the steps the user takes on the hub (licence.h) and is not retried. Before the first file the licence of the
// model is stored next to the files (licence.h, store_licence). Nothing but a complete, verified file ever has its
// final name.
std::string fetch_model(const CatalogEntry& e, const std::string& models_dir, const ModelSource& src,
                        const std::string& from_dir, const LineFn& out);

}  // namespace tona::install
