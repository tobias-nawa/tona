// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Checkpoint files of the prompt cache: write and read back, and what a
// damaged, foreign or truncated file must do.
#ifndef _WIN32
#include <sys/stat.h>
#endif

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "server/checkpoint_file.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

bool g_has_logits = false;  // out parameter of read_checkpoint_tokens, read where a test cares
constexpr uint64_t FP = 0x1234abcd5678ef01ull;
constexpr size_t VOCAB = 50, STATE = 40;

HostSnap make_snap() {
    HostSnap h;
    h.tokens = {5, 6, 7, 8, 9, 10};
    h.pos = 6, h.commit = 3, h.parity = 1;
    for (size_t i = 0; i < STATE; i++) h.state.push_back((uint8_t)(i + 1));
    for (size_t i = 0; i < 100; i++) h.kv.push_back((uint8_t)(i * 3));
    for (size_t i = 0; i < 7; i++) h.pool.push_back((uint8_t)(200 + i));
    h.dring = {};  // an empty part is legal
    return h;
}

std::vector<float> make_logits() {
    std::vector<float> l(VOCAB);
    for (size_t i = 0; i < VOCAB; i++) l[i] = (float)i * 0.5f - 7.0f;
    return l;
}

std::vector<char> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

void spit(const std::string& path, const std::vector<char>& bytes) {
    std::ofstream(path, std::ios::binary).write(bytes.data(), (std::streamsize)bytes.size());
}

bool read_back(const std::string& path, const HostSnap& want, HostSnap& got, std::vector<float>& logits) {
    return read_checkpoint(path, {FP, want.tokens, VOCAB, STATE}, logits, got);
}

void test_round_trip(const std::string& dir) {
    const HostSnap h = make_snap();
    const auto logits = make_logits();
    const std::string path = dir + "/a.bin";
    EXPECT(write_checkpoint(path, FP, logits, h));
    EXPECT(fs::file_size(path) == sizeof(DiskHead) + sizeof(int32_t) * 6 + sizeof(float) * VOCAB + STATE + 100 + 7);
    HostSnap got;
    std::vector<float> l2;
    EXPECT(read_back(path, h, got, l2));
    EXPECT(got.tokens == h.tokens && got.pos == 6 && got.commit == 3 && got.parity == 1);
    EXPECT(got.state == h.state && got.kv == h.kv && got.pool == h.pool && got.dring.empty() && l2 == logits);
    std::vector<int32_t> tokens;
    EXPECT(read_checkpoint_tokens(path, FP, tokens, g_has_logits) && tokens == h.tokens && g_has_logits);
}

// A checkpoint inside a prompt has no logits: the file holds none, the head says so, and it reads back as such
void test_without_logits(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/nologits.bin";
    EXPECT(write_checkpoint(path, FP, {}, h));
    EXPECT(fs::file_size(path) == sizeof(DiskHead) + sizeof(int32_t) * 6 + STATE + 100 + 7);
    std::vector<int32_t> tokens;
    EXPECT(read_checkpoint_tokens(path, FP, tokens, g_has_logits) && tokens == h.tokens && !g_has_logits);
    HostSnap got;
    std::vector<float> l2(3, 1.0f);
    EXPECT(read_back(path, h, got, l2) && l2.empty() && got.state == h.state);
    // Another logits count than none or the vocabulary is still refused
    EXPECT(write_checkpoint(path, FP, std::vector<float>(VOCAB - 1), h));
    EXPECT(!read_back(path, h, got, l2));
    fs::remove(path);
}

#ifndef _WIN32
// A checkpoint is a function of the prompt text: only the owner may read it, whatever the umask
void test_file_is_private(const std::string& dir) {
    const mode_t old = umask(0);
    const std::string path = dir + "/private.bin";
    EXPECT(write_checkpoint(path, FP, make_logits(), make_snap()));
    umask(old);
    EXPECT((fs::status(path).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
    EXPECT((fs::status(path).permissions() & fs::perms::owner_read) != fs::perms::none);
    fs::remove(path);
}

// A link planted at the temporary name (a directory others can write to) must not make the writer truncate or
// overwrite the file it points to
void test_link_is_not_followed(const std::string& dir) {
    const std::string victim = dir + "/victim.txt", path = dir + "/linked.bin";
    spit(victim, {'k', 'e', 'e', 'p'});
    fs::create_symlink(victim, path);
    EXPECT(write_checkpoint(path, FP, make_logits(), make_snap()));
    EXPECT((slurp(victim) == std::vector<char>{'k', 'e', 'e', 'p'}));
    EXPECT(fs::is_regular_file(fs::symlink_status(path)));  // replaced by a file of its own
    HostSnap got;
    std::vector<float> l2;
    EXPECT(read_back(path, make_snap(), got, l2));
    // A dangling link, too
    fs::remove(path);
    fs::create_symlink(dir + "/does-not-exist.txt", path);
    EXPECT(write_checkpoint(path, FP, make_logits(), make_snap()));
    EXPECT(!fs::exists(dir + "/does-not-exist.txt"));
    fs::remove(path), fs::remove(victim);
}
#endif

// Others may not be able to write into the checkpoint directory
void test_directory_is_secured(const std::string& base) {
    std::string why;
    const std::string made = base + "/made", ours = base + "/ours", foreign = base + "/foreign";
    for (const auto& d : {made, ours, foreign}) fs::create_directories(d);
#ifdef _WIN32
    EXPECT(secure_checkpoint_dir(made, true, why));
    EXPECT(!secure_checkpoint_dir(base + "/missing", false, why));
#else
    for (const auto& d : {made, ours, foreign}) fs::permissions(d, fs::perms::all);  // 0777
    // just created by the server: tightened
    EXPECT(secure_checkpoint_dir(made, true, why));
    EXPECT((fs::status(made).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
    // ours with nothing but checkpoint files: tightened
    spit(ours + "/x.bin", {'1'});
    EXPECT(secure_checkpoint_dir(ours, false, why));
    EXPECT((fs::status(ours).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
    // a foreign file in it: it may not be touched, and a directory others can write to is refused
    spit(foreign + "/notes.txt", {'1'});
    EXPECT(!secure_checkpoint_dir(foreign, false, why) && !why.empty());
    EXPECT((fs::status(foreign).permissions() & fs::perms::others_write) != fs::perms::none);
    // the same directory without write access for others is fine
    fs::permissions(foreign, fs::perms::owner_all | fs::perms::group_read | fs::perms::others_read,
                    fs::perm_options::replace);
    EXPECT(secure_checkpoint_dir(foreign, false, why));
    EXPECT(!secure_checkpoint_dir(base + "/missing", false, why));
#endif
}

void test_file_name() {
    const std::vector<int32_t> a{1, 2, 3}, b{1, 2, 4};
    const std::string pa = checkpoint_path("/d", FP, a);
    EXPECT(pa.rfind("/d/1234abcd5678ef01-", 0) == 0 && pa.size() == 3 + 16 + 1 + 16 + 4 && pa.ends_with(".bin"));
    EXPECT(pa == checkpoint_path("/d", FP, a) && pa != checkpoint_path("/d", FP, b));
    EXPECT(pa != checkpoint_path("/d", FP + 1, a));
    // FNV-1a of the empty input is the basis
    EXPECT(fnv(FNV_BASIS, nullptr, 0) == FNV_BASIS);
    const char x = 'a';
    EXPECT(fnv(FNV_BASIS, &x, 1) == 0xaf63dc4c8601ec8cull);  // FNV-1a 64 of "a"
}

void test_foreign_files_are_refused(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/b.bin";
    write_checkpoint(path, FP, make_logits(), h);
    HostSnap got;
    std::vector<float> l;
    std::vector<int32_t> tokens;
    EXPECT(!read_checkpoint(path, {FP + 1, h.tokens, VOCAB, STATE}, l,
                            got));  // another model
    EXPECT(!read_checkpoint_tokens(path, FP + 1, tokens, g_has_logits));
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB + 1, STATE}, l,
                            got));  // another vocabulary
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE + 1}, l,
                            got));  // another state layout
    auto other = h.tokens;
    other[2] = 99;
    EXPECT(!read_checkpoint(path, {FP, other, VOCAB, STATE}, l,
                            got));  // other tokens of the same length
    other.pop_back();
    EXPECT(!read_checkpoint(path, {FP, other, VOCAB, STATE}, l,
                            got));  // another number of tokens
    auto bytes = slurp(path);
    for (size_t at : {size_t(0), size_t(4)}) {  // magic, version
        auto bad = bytes;
        bad[at] ^= 1;
        spit(dir + "/c.bin", bad);
        EXPECT(!read_checkpoint(dir + "/c.bin", {FP, h.tokens, VOCAB, STATE}, l, got));
        EXPECT(!read_checkpoint_tokens(dir + "/c.bin", FP, tokens, g_has_logits));
    }
    EXPECT(!read_checkpoint(dir + "/missing.bin", {FP, h.tokens, VOCAB, STATE}, l, got));
    EXPECT(!read_checkpoint_tokens(dir + "/missing.bin", FP, tokens, g_has_logits));
}

void test_truncated_and_extended_files(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/d.bin";
    write_checkpoint(path, FP, make_logits(), h);
    const auto bytes = slurp(path);
    HostSnap got;
    std::vector<float> l;
    std::vector<int32_t> tokens;
    const std::string cut = dir + "/cut.bin";
    // Header only, inside the tokens, inside the logits, inside the state, one
    // byte short
    for (size_t keep : {size_t(0), size_t(10), sizeof(DiskHead), sizeof(DiskHead) + 8, sizeof(DiskHead) + 24 + 60,
                        sizeof(DiskHead) + 24 + 200 + 10, bytes.size() - 1}) {
        spit(cut, std::vector<char>(bytes.begin(), bytes.begin() + (std::ptrdiff_t)keep));
        EXPECT(!read_checkpoint(cut, {FP, h.tokens, VOCAB, STATE}, l, got));
    }
    // The tokens alone can still be read from a file that lost only its tail; the
    // full read refuses it
    spit(cut, std::vector<char>(bytes.begin(), bytes.end() - 1));
    EXPECT(read_checkpoint_tokens(cut, FP, tokens, g_has_logits) && tokens == h.tokens);
    spit(cut, std::vector<char>(bytes.begin(), bytes.begin() + (std::ptrdiff_t)sizeof(DiskHead) + 8));
    EXPECT(!read_checkpoint_tokens(cut, FP, tokens, g_has_logits));
    auto longer = bytes;
    longer.push_back(0);
    spit(cut, longer);
    EXPECT(!read_checkpoint(cut, {FP, h.tokens, VOCAB, STATE}, l,
                            got));  // size must match exactly
}

void test_write_failure(const std::string& dir) {
    EXPECT(!write_checkpoint(dir + "/no/such/dir/x.bin", FP, make_logits(), make_snap()));
}

// A head that announces more tokens than the file holds must not make the scan
// allocate for them
void test_absurd_token_count(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/e.bin";
    write_checkpoint(path, FP, make_logits(), h);
    auto bytes = slurp(path);
    const uint64_t huge = 1ull << 50;
    std::memcpy(&bytes[offsetof(DiskHead, ntok)], &huge, sizeof huge);
    spit(path, bytes);
    std::vector<int32_t> tokens;
    EXPECT(!read_checkpoint_tokens(path, FP, tokens, g_has_logits));
}

// Version 3 had no rope_delta in its head (and so a head 8 bytes shorter). Such a file, written the old way, must be
// refused as a whole (the prompt is computed again), and the delta of a version 4 file must survive the round trip
void test_previous_version_is_refused_and_delta_survives(const std::string& dir) {
    const HostSnap h = make_snap();
    struct HeadV3 {
        uint32_t magic, version;
        uint64_t fingerprint, ntok;
        int64_t pos;
        int32_t commit, parity;
        uint64_t n_logits, n_state, n_kv, n_pool, n_dring;
    };
    static_assert(sizeof(HeadV3) + 2 * sizeof(int64_t) == sizeof(DiskHead));
    const auto logits = make_logits();
    const HeadV3 old{
        DISK_MAGIC,    3, FP, h.tokens.size(), h.pos, h.commit, h.parity, logits.size(), h.state.size(), h.kv.size(),
        h.pool.size(), 0};
    std::vector<char> bytes(sizeof old);
    std::memcpy(bytes.data(), &old, sizeof old);
    auto add = [&](const void* p, size_t n) {
        const char* c = static_cast<const char*>(p);
        bytes.insert(bytes.end(), c, c + n);
    };
    add(h.tokens.data(), h.tokens.size() * sizeof(int32_t));
    add(logits.data(), logits.size() * sizeof(float));
    for (const auto* v : {&h.state, &h.kv, &h.pool}) add(v->data(), v->size());
    const std::string path = dir + "/v3.bin";
    spit(path, bytes);
    HostSnap got;
    std::vector<float> l;
    std::vector<int32_t> tokens;
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE}, l, got));
    EXPECT(!read_checkpoint_tokens(path, FP, tokens, g_has_logits));
    HostSnap d = make_snap();
    d.rope_delta = -37;
    write_checkpoint(dir + "/v4.bin", FP, logits, d);
    EXPECT(read_checkpoint(dir + "/v4.bin", {FP, d.tokens, VOCAB, STATE}, l, got) && got.rope_delta == -37);
}

void test_size_overflow_is_refused(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/overflow.bin";
    DiskHead hd{
        DISK_MAGIC, DISK_VERSION, FP, h.tokens.size(), h.pos, h.commit, h.parity, 0, 0, STATE, ~uint64_t{0} - 8, 64, 0,
        0};
    std::vector<char> bytes(sizeof hd);
    std::memcpy(bytes.data(), &hd, sizeof hd);
    spit(path, bytes);
    HostSnap got;
    std::vector<float> l;
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE}, l, got));
}

void test_v5_kv_plane_overflow_is_refused(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/v5_overflow.bin";
    const uint64_t half = uint64_t{1} << 63;
    const uint64_t planes[2] = {half, half};  // sum wraps uint64_t/size_t to 0
    const SegHash sh = compute_seg_hash(FP, 0, h.tokens.size(), h.tokens.data());
    const DiskSegRef ref{sh.lo, sh.hi, 0, h.tokens.size(), 0, 0};
    const DiskHead hd{
        DISK_MAGIC, DISK_VERSION_SHARED, FP, h.tokens.size(), h.pos, h.commit, h.parity, 0, 0, h.state.size(), 0, 0, 0,
        0};
    const DiskV5Ext ext{h.tokens.size(), 0, 0, 0, 1, 2, 0, 0};
    std::vector<char> bytes;
    auto add = [&](const void* p, size_t n) {
        bytes.insert(bytes.end(), static_cast<const char*>(p), static_cast<const char*>(p) + n);
    };
    add(&hd, sizeof hd);
    add(&ext, sizeof ext);
    add(planes, sizeof planes);
    add(&ref, sizeof ref);
    add(h.tokens.data(), h.tokens.size() * sizeof(int32_t));
    add(h.state.data(), h.state.size());
    spit(path, bytes);
    HostSnap got;
    std::vector<float> l;
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE}, l, got));

    // Direct materialize_snap with overflowing plane widths must safely return empty kv instead of OOB memcpy.
    SharedSnap bad;
    bad.local.tokens = h.tokens;
    bad.prefix_tokens = 0;
    tona::backend::SnapLayout bad_layout{{static_cast<size_t>(half), static_cast<size_t>(half)}, 0, 0, 0};
    const HostSnap mat = materialize_snap(bad, bad_layout);
    EXPECT(mat.kv.empty());
}

void test_pos_ntok_mismatch_is_refused(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/pos_mismatch.bin";
    EXPECT(write_checkpoint(path, FP, make_logits(), h));
    const auto base = slurp(path);
    HostSnap got;
    std::vector<float> l;
    for (int64_t bad_pos : {int64_t{-1}, int64_t{0}, h.pos - 1, h.pos + 1}) {
        auto mutated = base;
        std::memcpy(&mutated[offsetof(DiskHead, pos)], &bad_pos, sizeof bad_pos);
        spit(path, mutated);
        EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE}, l, got));
    }
}

std::vector<tona::backend::ImageTag> make_tags(uint8_t seed) {
    tona::backend::ImageTag t;
    t.begin = 3, t.rows = 2, t.px_w = 28, t.px_h = 56, t.hash[0] = seed, t.hash[31] = 0xee;
    return {t};
}

// The digests of the images are stored with the checkpoint; a file made for other pixels (same token ids) is refused
void test_image_tags_round_trip(const std::string& dir) {
    HostSnap h = make_snap();
    h.image_tags = make_tags(1);
    const auto logits = make_logits();
    const std::string path = dir + "/img.bin";
    EXPECT(write_checkpoint(path, FP, logits, h));
    EXPECT(fs::file_size(path) ==
           sizeof(DiskHead) + sizeof(int32_t) * 6 + sizeof(float) * VOCAB + STATE + 100 + 7 + sizeof(DiskImageTag));
    HostSnap got;
    std::vector<float> l;
    const auto same = make_tags(1), other = make_tags(2);
    EXPECT(read_checkpoint(path, {FP, h.tokens, VOCAB, STATE, nullptr, &same}, l, got) && got.image_tags == same);
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE, nullptr, &other}, l, got));
    const std::vector<tona::backend::ImageTag> none;
    EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE, nullptr, &none}, l, got));
    std::vector<int32_t> tokens;
    std::vector<tona::backend::ImageTag> tags;
    EXPECT(read_checkpoint_tokens(path, FP, tokens, g_has_logits, &tags) && tags == same && tokens == h.tokens);
    // Same tokens, other pixels: another file name, so one cannot shadow the other on the SSD
    EXPECT(checkpoint_path("/d", FP, h.tokens, same) != checkpoint_path("/d", FP, h.tokens, other));
    EXPECT(checkpoint_path("/d", FP, h.tokens, same) != checkpoint_path("/d", FP, h.tokens));
}

// Files of the formats before the image tags carry no digests: refused whole, never read as "no images"
void test_files_before_image_tags_are_refused(const std::string& dir) {
    const HostSnap h = make_snap();
    const std::string path = dir + "/old.bin";
    EXPECT(write_checkpoint(path, FP, make_logits(), h));
    for (const uint32_t old : {4u, 5u}) {
        std::vector<char> bytes = slurp(path);
        std::memcpy(&bytes[offsetof(DiskHead, version)], &old, sizeof old);
        spit(path, bytes);
        HostSnap got;
        std::vector<float> l;
        std::vector<int32_t> tokens;
        EXPECT(!read_checkpoint(path, {FP, h.tokens, VOCAB, STATE}, l, got));
        EXPECT(!read_checkpoint_tokens(path, FP, tokens, g_has_logits));
    }
}

}  // namespace

int main() {
    return tona::test::run("test_checkpoint_file", [] {
        tona::test::TempDir tmp("checkpoint");
        const std::string dir = tmp.path().string();
        test_round_trip(dir);
        test_without_logits(dir);
#ifndef _WIN32
        test_file_is_private(dir);
        test_link_is_not_followed(dir);
#endif
        test_directory_is_secured(dir);
        test_file_name();
        test_foreign_files_are_refused(dir);
        test_truncated_and_extended_files(dir);
        test_write_failure(dir);
        test_absurd_token_count(dir);
        test_previous_version_is_refused_and_delta_survives(dir);
        test_size_overflow_is_refused(dir);
        test_v5_kv_plane_overflow_is_refused(dir);
        test_pos_ntok_mismatch_is_refused(dir);
        test_image_tags_round_trip(dir);
        test_files_before_image_tags_are_refused(dir);
    });
}
