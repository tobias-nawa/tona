// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A use policy that a publisher sets beside the licence of a model and that binds on download or use (Inkling: the
// Model Acceptable Use Policy). The licence needs no click of its own (licence.h); a policy does: the download does not
// start before the user has read its text and accepted it, and the acceptance is recorded next to the model files.
// The weights come from the publisher via Hugging Face and Tona does not host them: the policy binds the user directly.
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/release/model_fetch.h"

namespace tona::install {

struct UsePolicy {
    std::string name;    // "Model Acceptable Use Policy"
    std::string url;     // the publisher's page; empty: the model has no policy
    std::string sha256;  // of the normalized text a reviewer read (offer data); no text of the publisher is kept here
    std::string read;    // the day it was read (YYYY-MM-DD)
};

// Next to the model files: when, which policy text (URL and SHA-256), for which model, repository and revision
inline constexpr const char* kPolicyFile = "TONA-POLICY-ACCEPTED.json";

// The policy of a model from the offer data; empty url: none
UsePolicy use_policy_of(const CatalogEntry& e);

// Tests only: policies of this process come from `source` instead of the offer data (no card carries one yet, and
// the callers of use_policy_of - control centre, start gate, `tona accept` - are tested with a synthetic policy).
// An empty function restores the offer data. Set it before any thread that reads policies starts.
using PolicySource = std::function<UsePolicy(const CatalogEntry&)>;
void set_policy_source(PolicySource source);

// Text of a policy page without its page frame: scripts, styles, navigation, header and footer blocks, tags and
// comments dropped, entities decoded, control characters removed, every run of white space one space. Plain text passes
// unchanged apart from the white space. What is hashed and compared is always this form, so a changed page layout or
// a cookie banner does not count as a changed policy.
std::string normalize_policy(const std::string& raw);

// SHA-256 (hex) of normalize_policy(text)
std::string policy_hash(const std::string& text);

// The policy text as the publisher serves it right now; `ok` false: the server did not answer or sent nothing
struct PolicyText {
    bool ok = false;
    std::string text;    // normalized
    std::string sha256;  // of `text`
};
PolicyText fetch_policy(const ModelSource& src, const UsePolicy& p);

enum class PolicyState {
    NoPolicy,     // the model has none
    Accepted,     // accepted, and the text is still the one accepted
    NotAccepted,  // never accepted, or accepted for another policy URL
    Changed,      // accepted before, the text is another one now: ask again
    Unreachable,  // never accepted and the page does not answer: nothing to show, so nothing to accept
};

// `now` is the live text the user has to accept; an acceptance holds while the page cannot be reached
struct PolicyCheck {
    PolicyState state = PolicyState::NoPolicy;
    PolicyText now;
    bool changed_since_read = false;  // the live hash differs from the one in the offer data (read on UsePolicy::read)
};
PolicyCheck check_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                         const ModelSource& src);

// The statements the user reads with the policy text, then the known limitations of the model
std::vector<std::string> policy_notice(const UsePolicy& p, const std::vector<std::string>& limitations);

// Now as ISO 8601 UTC, the format of the record
std::string now_utc();

// Writes the acceptance of `text` for `e`. Returns an error text, empty on success. `when`: ISO 8601 UTC.
std::string record_acceptance(const CatalogEntry& e, const UsePolicy& p, const PolicyText& text,
                              const std::string& models_dir, const std::string& when);

// The stored SHA-256 of the accepted text; empty when nothing is recorded for this policy URL
std::string accepted_hash(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir);

// The same without the network, for the start of a server: the acceptance against the last live hash that a check
// stored (TONA-POLICY-ACCEPTED.json, last_seen_sha256). "" when the server may start.
std::string policy_start_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir);

// What may keep a model from starting, for every caller that starts a server: the model's files first, because the
// acceptance record lives in the model folder and a missing folder would read as "not accepted". A model with a use
// policy whose files are not there gets the missing-files text; one with its files gets policy_start_gate. A model
// without a policy gets "" (the server reports its own load error).
std::string start_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir);

// "" when the download may start (no policy, or accepted and unchanged); else the text that says why not and what
// to do. Called by fetch_model before the first byte of the model.
std::string policy_gate(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                        const ModelSource& src);

// `tona accept <model>`: shows the notice and the policy text through `io.show`, asks through `io.ask` and records the
// acceptance. Returns an error text, empty on success; "declined" leaves nothing recorded.
struct AcceptIo {
    std::function<void(const std::string&)> show;
    std::function<bool(const std::string&)> ask;  // empty: no terminal, so no acceptance
};
std::string accept_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                          const ModelSource& src, const std::vector<std::string>& limitations, const AcceptIo& io);

}  // namespace tona::install
