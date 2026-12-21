// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fetching a model at its pinned revision, with the same checks as tools/get_model.py: every file has the size and the
// SHA-256 of the signed catalog (catalog.h), a download is resumed from its .part file, a file is hashed once and then
// carries a verification mark next to it (same JSON as get_model.py, so both tools accept each other's files).
#pragma once

#include <atomic>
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

// One flag for every model download of this process. Setting it ends the transfer at its next chunk; the partial file
// stays and the next run resumes it. A signal handler may set it (std::atomic<bool> is lock-free).
std::atomic<bool>& download_stop();
// The line setup prints after a stopped download, ending in a newline
std::string download_stopped_text();

struct ModelSource {
    std::string base = default_model_base();
    std::string token = hf_token_from_env();            // sent to the first address only (update/fetch.h)
    update::FetchConfig fetch = default_model_fetch();  // tests allow loopback http here
    int attempts = 5;                                   // each continues where the last one stopped
    // Free bytes below a folder; tests replace it to make a drive full. Unset: the real drive. Negative: unknown.
    std::function<int64_t(const std::filesystem::path&)> free_bytes;
};

std::string model_url(const ModelSource& src, const CatalogEntry& e, const ModelFile& f);

// Bytes of this model already in its folder: finished files and partial (.part) files, not the licence text
uint64_t bytes_on_disk(const CatalogEntry& e, const std::string& models_dir);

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

// The same, with the reason the fetch stopped as a kind (steps.h) next to the text; kind is None on success
struct FetchOutcome {
    std::string error;  // the raw text, for the log
    FailureKind kind = FailureKind::None;
    std::string plain;  // one sentence a user understands, for the page
};
FetchOutcome fetch_model_outcome(const CatalogEntry& e, const std::string& models_dir, const ModelSource& src,
                                 const std::string& from_dir, const LineFn& out);

// What a plan step does: fetches, says "Failed: <reason>" on failure, stores the kind; returns the step's status
int fetch_model_step(const CatalogEntry& e, const std::string& models_dir, const ModelSource& src,
                     const std::string& from_dir, const LineFn& out, StepFailure& failure);

// Kind of a failed write or create: a full drive, a refused write, or anything else
FailureKind failure_of_errno(int err);

}  // namespace tona::install
