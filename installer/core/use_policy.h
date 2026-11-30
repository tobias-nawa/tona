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
#include "core/model_fetch.h"

namespace tona::install {

struct UsePolicy {
    std::string name;  // "Model Acceptable Use Policy"
    std::string url;   // the text; empty: the model has no policy
};

// Next to the model files: when, which policy text (URL and SHA-256), for which model, repository and revision
inline constexpr const char* kPolicyFile = "TONA-POLICY-ACCEPTED.json";

// The policy of a model from the offer data; empty url: none
UsePolicy use_policy_of(const CatalogEntry& e);

// The policy text as the publisher serves it right now; `ok` false: the server did not answer or sent nothing
struct PolicyText {
    bool ok = false;
    std::string text;    // control characters removed (it is drawn in a terminal)
    std::string sha256;  // of the bytes received
};
PolicyText fetch_policy(const ModelSource& src, const UsePolicy& p);

enum class PolicyState {
    NoPolicy,     // the model has none
    Accepted,     // accepted, and the text is the same (or the publisher cannot be reached: the last acceptance holds)
    NotAccepted,  // never accepted, or accepted for another policy URL
    Changed,      // accepted before, the text has another hash now: ask again
    Unreachable,  // never accepted and the text cannot be fetched: nothing to show, so nothing to accept
};

struct PolicyCheck {
    PolicyState state = PolicyState::NoPolicy;
    PolicyText now;  // what was fetched for this check
};
PolicyCheck check_policy(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir,
                         const ModelSource& src);

// The statements the user reads with the policy text, then the known limitations of the model
std::vector<std::string> policy_notice(const UsePolicy& p, const std::vector<std::string>& limitations);

// Writes the acceptance of `text` for `e`. Returns an error text, empty on success. `when`: ISO 8601 UTC.
std::string record_acceptance(const CatalogEntry& e, const UsePolicy& p, const PolicyText& text,
                              const std::string& models_dir, const std::string& when);

// The stored SHA-256 of the accepted text; empty when nothing is recorded
std::string accepted_hash(const CatalogEntry& e, const UsePolicy& p, const std::string& models_dir);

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
