// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/release.h"

#include "update/activate.h"
#include "update/state.h"

namespace tona::update {

VerifyOutcome verify_release(const UpdateEnv& env, std::string manifest_text, std::string signature_text,
                             uint64_t last_seq) {
    VerifyOutcome out;
    if (manifest_text.size() > kMaxManifestBytes) {
        out.error = "manifest is larger than 1 MiB";
        return out;
    }
    const SignatureCheck sig = verify_minisig(manifest_text, signature_text, env.keys);
    if (!sig.ok) {
        out.error = "signature check failed: " + sig.error;
        return out;
    }
    const ManifestContext ctx{env.platform, env.clock(), last_seq};
    ManifestResult parsed = parse_manifest(manifest_text, sig.trusted_comment, ctx);
    if (!parsed.ok) {
        out.error = "manifest rejected: " + parsed.error;
        return out;
    }
    out.ok = true;
    out.release = Release{std::move(parsed.manifest), std::move(manifest_text), std::move(signature_text)};
    return out;
}

// What a screen says when the manifest or its signature could not be fetched: no address, no HTTP jargon. A 404 is the
// normal state of a build without a published release.
std::string download_failure_text(int http_status) {
    return http_status == 404 ? "No update information found." : "Could not fetch the update information.";
}

CheckOutcome check_for_update(const UpdateEnv& env) {
    CheckOutcome out;
    const StateResult st = load_state(env.layout);
    if (!st.ok) {
        out.error = st.error;
        return out;
    }
    std::string sig, manifest;
    // Signature first: it is tiny and decides whether the larger manifest is worth reading at all
    const std::string sig_url = env.base.signature_url(), manifest_url = env.base.manifest_url();
    const FetchResult sig_r = fetch_text(env.fetch, {sig_url, kMaxSignatureBytes, 0, 30}, sig);
    if (!sig_r.ok) {
        // "latest" names no release until the first stable one is published, so an installed release candidate gets a
        // 404 there. That is no failure. A stable install came from "latest": there a 404 stays an error.
        if (sig_r.status == 404 && linked_version(env.layout, "current").contains("-rc.")) {
            out.kind = CheckOutcome::Kind::UpToDate;
            out.note = "No stable release yet";
            return out;
        }
        out.error = "signature download failed (" + sig_url + "): " + sig_r.error;
        out.plain = download_failure_text(sig_r.status);
        return out;
    }
    const FetchResult man_r = fetch_text(env.fetch, {manifest_url, kMaxManifestBytes, 0, 60}, manifest);
    if (!man_r.ok) {
        out.error = "manifest download failed (" + manifest_url + "): " + man_r.error;
        out.plain = download_failure_text(man_r.status);
        return out;
    }
    VerifyOutcome v = verify_release(env, std::move(manifest), std::move(sig), st.state.seq);
    if (!v.ok) {
        out.error = v.error;
        return out;
    }
    out.kind = v.release.manifest.seq == st.state.seq ? CheckOutcome::Kind::UpToDate : CheckOutcome::Kind::Available;
    // The state keeps the sequence of the newest release that was ever installed. An equal sequence with another
    // version running means the user went back from that release (or it failed to start)
    const std::string running = linked_version(env.layout, "current");
    if (out.kind == CheckOutcome::Kind::UpToDate && !running.empty() && running != v.release.manifest.version) {
        out.kind = CheckOutcome::Kind::RolledBack;
        out.note = "Running " + running + "; " + v.release.manifest.version +
                   " was rolled back; run tona update --again to take it";
    }
    out.release = std::move(v.release);
    return out;
}

}  // namespace tona::update
