// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A conversation stashed with the MTP head (core/spec/mtp_stash.h) adds the head's planes and a saved part behind the
// recurrent state. The file of such a snapshot is accepted exactly when the backend announces those sizes; a backend
// that leaves the head out of state_bytes() has every file refused as made for another model.
#include <filesystem>
#include <string>
#include <vector>

#include "server/checkpoint_file.h"
#include "server/tests/prompt_cache/stash_contract.h"
#include "server/tests/prompt_cache/synth_snap.h"
#include "testing/test_support.h"

namespace {

using namespace tona::server::synth;
namespace fs = std::filesystem;

constexpr size_t kRecurrent = 40;
constexpr size_t kHeadFixed = 16 + 24;  // the tracker's two integers and the saved h
constexpr uint64_t kFp = 77;

// Trunk planes of 12 and 12 bytes a position, then the head's K and V of 8 bytes (an int8 head: one plane)
SnapLayout layout_with_head(bool int8_head) {
    SnapLayout l;
    l.kv_plane_bytes = {12, 12, 8};
    if (!int8_head) l.kv_plane_bytes.push_back(8);
    return l;
}

// The announced state of the backend that forgets the head
class LeavesHeadOut final : public MultiPlaneBackend {
public:
    using MultiPlaneBackend::MultiPlaneBackend;
    size_t state_bytes() const override { return kRecurrent; }
    size_t kv_row_bytes() const override { return 24; }
};

std::vector<float> logits() { return {0.5f, 1.5f}; }

bool reads(const std::string& path, const std::vector<int32_t>& tokens, const tona::backend::Backend& be) {
    const tona::backend::SnapLayout layout = be.snap_layout();
    const tona::server::CheckpointExpect want{kFp, tokens, 2, be.state_bytes(), &layout};
    std::vector<float> lg;
    tona::backend::HostSnap back;
    return tona::server::read_checkpoint(path, want, lg, back) && back.state.size() == be.state_bytes();
}

bool reads_mapped(const std::string& path, const std::vector<int32_t>& tokens, const tona::backend::Backend& be) {
    const tona::backend::SnapLayout layout = be.snap_layout();
    const tona::server::CheckpointExpect want{kFp, tokens, 2, be.state_bytes(), &layout};
    std::string why;
    const auto m = tona::server::read_checkpoint_mapped(path, want, size_t{1} << 30, why);
    return m && m->snap.kv_size() == tokens.size() * be.kv_row_bytes();
}

void one_head(const fs::path& dir, bool int8_head) {
    const SnapLayout layout = layout_with_head(int8_head);
    MultiPlaneBackend be(2, 4096, layout, true, kRecurrent + kHeadFixed);
    const std::vector<int32_t> tokens = make_tokens(37, 5);
    be.prefill(tokens.data(), static_cast<int>(tokens.size()), nullptr);
    be.save_state();
    EXPECT(stash_contract_problem(be).empty());

    tona::backend::HostSnap snap;
    be.stash(snap);
    const std::string path = (dir / (int8_head ? "int8.bin" : "f16.bin")).string();
    EXPECT(tona::server::write_checkpoint(path, kFp, logits(), snap));
    EXPECT(reads(path, tokens, be));
    EXPECT(reads_mapped(path, tokens, be));

    LeavesHeadOut broken(2, 4096, layout, true, kRecurrent + kHeadFixed);
    broken.prefill(tokens.data(), static_cast<int>(tokens.size()), nullptr);
    broken.save_state();
    EXPECT(!stash_contract_problem(broken).empty());  // the contract check finds the head left out
    EXPECT(!reads(path, tokens, broken));             // and so does the file: it is refused
    EXPECT(!reads_mapped(path, tokens, broken));
}

// The trunk-only snapshot of the same model still passes, so a gate that fires here is about the head
void trunk_only(const fs::path& dir) {
    SnapLayout layout;
    layout.kv_plane_bytes = {12, 12};
    MultiPlaneBackend be(2, 4096, layout, true, kRecurrent);
    const std::vector<int32_t> tokens = make_tokens(21, 9);
    be.prefill(tokens.data(), static_cast<int>(tokens.size()), nullptr);
    be.save_state();
    EXPECT(stash_contract_problem(be).empty());
    tona::backend::HostSnap snap;
    be.stash(snap);
    const std::string path = (dir / "trunk.bin").string();
    EXPECT(tona::server::write_checkpoint(path, kFp, logits(), snap));
    EXPECT(reads(path, tokens, be) && reads_mapped(path, tokens, be));
}

}  // namespace

int main() {
    return tona::test::run("checkpoint_head", [] {
        const tona::test::TempDir dir("ckpt-head");
        one_head(dir.path(), false);
        one_head(dir.path(), true);
        trunk_only(dir.path());
    });
}
