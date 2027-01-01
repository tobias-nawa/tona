// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deleting a chat removes what the SSD cache kept of it and nothing else (#1644)
#include <sys/stat.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "server/cache/chat_slots.h"
#include "server/cache/chat_tags.h"
#include "server/cache/disk_writer.h"
#include "server/checkpoint_file.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t FP = 0xfeedfacecafebeefull;
constexpr size_t VOCAB = 16, STATE = 32;

HostSnap make_snap(std::vector<int32_t> tokens) {
    HostSnap h;
    h.tokens = std::move(tokens);
    h.pos = static_cast<int64_t>(h.tokens.size());
    h.commit = h.pos;
    h.state.assign(STATE, 7);
    h.kv.assign(64, 3);
    return h;
}

std::vector<float> logits() { return std::vector<float>(VOCAB, 0.5f); }

// True if any file of the folder holds these tokens as one run of int32 values
bool folder_holds(const fs::path& dir, const std::vector<int32_t>& tokens) {
    const std::string needle(reinterpret_cast<const char*>(tokens.data()), tokens.size() * sizeof(int32_t));
    for (const auto& f : fs::directory_iterator(dir)) {
        std::ifstream in(f.path(), std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (bytes.contains(needle)) return true;
    }
    return false;
}

size_t bins_in(const fs::path& dir) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir)) n += f.path().extension() == ".bin";
    return n;
}

void test_tags_and_index(const fs::path& dir) {
    EXPECT(chat_tag("tona-chat-1") != chat_tag("tona-chat-2"));
    EXPECT(chat_tag("tona-chat-1") != kUnnamedTag);
    {
        std::ofstream(dir / "a.bin") << "x";
        std::ofstream(dir / "b.bin") << "x";
        std::ofstream(dir / "c.bin") << "x";
        TagIndex idx(dir.string());
        const uint64_t a = chat_tag("A"), b = chat_tag("B");
        idx.add("a.bin", {a});
        idx.add("b.bin", {a, b});
        idx.add("c.bin", {});                                         // permanent
        EXPECT(idx.release(a) == std::vector<std::string>{"a.bin"});  // b.bin keeps B
        EXPECT(idx.release(a).empty());                               // nothing left for A: idempotent
    }
    TagIndex again(dir.string());  // read back from tags.idx
    EXPECT(again.tags_of("a.bin").empty());
    EXPECT(again.tags_of("b.bin") == Tags{chat_tag("B")});
    EXPECT(again.tags_of("c.bin") == Tags{kUnnamedTag});
    EXPECT(again.release(chat_tag("B")) == std::vector<std::string>{"b.bin"});
    EXPECT(again.release(kUnnamedTag + 1).empty());
    EXPECT(again.tags_of("c.bin") == Tags{kUnnamedTag});  // forgetting never removes the permanent mark
#ifndef _WIN32
    struct stat st{};
    EXPECT(::stat((dir / "tags.idx").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
#endif
    fs::remove(dir / "c.bin");
    TagIndex pruned(dir.string());  // an entry of a file that is gone is dropped
    EXPECT(pruned.tags_of("c.bin").empty());
}

void test_two_chats_with_a_common_beginning(const fs::path& dir) {
    const uint64_t a = chat_tag("tona-chat-A"), b = chat_tag("tona-chat-B");
    const std::vector<int32_t> head = {1, 2, 3, 4, 5, 6, 7, 8};
    auto with = [&](std::vector<int32_t> tail) {
        std::vector<int32_t> t = head;
        t.insert(t.end(), tail.begin(), tail.end());
        return t;
    };
    const std::vector<int32_t> chat_a = with({1001, 1002, 1003, 1004}), chat_b = with({2001, 2002, 2003, 2004});
    ChatMark now;
    DiskCacheWriter w;
    w.set_mark_source([&] { return now; });
    w.start(dir.string(), FP, 1.0, {});
    now = {{}, false};  // a request that named no chat
    EXPECT(w.enqueue(make_snap(head), logits()));
    now = {{a}, false};
    EXPECT(w.enqueue(make_snap(chat_a), logits()));
    now = {{b}, false};
    EXPECT(w.enqueue(make_snap(chat_b), logits()));
    now = {{a}, true};  // tona_store: false
    EXPECT(!w.enqueue(make_snap(with({3001, 3002, 3003, 3004})), logits()));
    w.flush();
    EXPECT(bins_in(dir) == 3);
    EXPECT(folder_holds(dir, {1001, 1002, 1003, 1004}) && folder_holds(dir, {2001, 2002, 2003, 2004}));
    EXPECT(!folder_holds(dir, {3001, 3002, 3003, 3004}));

    const ForgetStats gone = w.forget(a, false);
    EXPECT(gone.files == 1 && gone.failed == 0 && gone.bytes > 0);
    EXPECT(!folder_holds(dir, {1001, 1002, 1003, 1004}));  // no file holds the text of the deleted chat
    EXPECT(folder_holds(dir, {2001, 2002, 2003, 2004}));
    const auto kept = w.find_best(with({2001, 2002, 2003, 2004, 2005}), 0);  // the other chat still restores
    EXPECT(kept.has_value() && kept->tokens == chat_b);
    const auto unnamed = w.find_best(with({1001, 1002, 1003, 1004, 1005}), 0);
    EXPECT(unnamed && unnamed->tokens == head);  // an unnamed file stays
    EXPECT(w.forget(a, false).files == 0);       // idempotent

    const ForgetStats all = w.forget(0, true);
    EXPECT(all.files == 2 && bins_in(dir) == 0);
    EXPECT(!w.find_best(chat_b, 0).has_value());
    w.stop();
}

void test_a_fork_held_by_two_chats(const fs::path& dir) {
    const uint64_t a = chat_tag("tona-chat-A"), b = chat_tag("tona-chat-B");
    ChatMark now{{a}, false};
    DiskCacheWriter w;
    w.set_mark_source([&] { return now; });
    w.start(dir.string(), FP, 1.0, {});
    EXPECT(w.enqueue(make_snap({5, 6, 7, 8, 9}), logits()));
    now = {{b}, false};
    EXPECT(!w.enqueue(make_snap({5, 6, 7, 8, 9}), logits()));  // the same prompt: nothing to write, B is an owner now
    w.flush();
    EXPECT(w.forget(a, false).files == 0 && bins_in(dir) == 1);  // B still holds it
    EXPECT(w.forget(b, false).files == 1 && bins_in(dir) == 0);  // the last owner goes
    w.stop();
}

// What a slot holds while a second chat takes it: the old conversation is stashed with its own chats, the new content
// has only the chats of the request that computes it
void test_slot_marks() {
    const uint64_t a = chat_tag("A"), b = chat_tag("B");
    ChatSlots c;
    c.next = {{a}, false};
    c.adopt(0);
    c.commit(0, false);
    EXPECT(c.write_mark(0).tags == Tags{a});
    c.next = {{b}, false};
    c.adopt(0);
    EXPECT(c.write_mark(0).tags == Tags{a});  // the stash of A's conversation before B computes anything
    c.commit(0, false);
    EXPECT(c.write_mark(0).tags == Tags{b});  // B's content does not carry A
    c.adopt(0);
    c.commit(0, true);  // the same conversation goes on
    EXPECT(c.write_mark(0).tags == Tags{b});
    c.next = {{}, false};  // a request that named no chat
    c.adopt(0);
    c.commit(0, false);
    EXPECT(c.write_mark(0).tags.empty());
    ChatMark entry{{a, b}, false};
    c.writing_for = &entry;  // a stash entry is written with its own chats
    EXPECT(c.write_mark(0).tags == (Tags{a, b}) || c.write_mark(0).tags == (Tags{b, a}));
    Tags t{a, b};
    EXPECT(!ChatSlots::release(t, a, false) && t == Tags{b});
    EXPECT(ChatSlots::release(t, b, false) && t.empty());
    // Continuation preserves nostore even when the follow-up request defaults to nostore = false.
    c.next = {{a}, true};
    c.adopt(0);
    c.commit(0, false);
    EXPECT(c.write_mark(0).nostore);
    c.next = {{b}, false};
    c.adopt(0);
    c.commit(0, true);
    EXPECT(c.write_mark(0).nostore && (c.write_mark(0).tags == (Tags{a, b}) || c.write_mark(0).tags == (Tags{b, a})));
}

void test_queue_full_does_not_tag_index(const fs::path& dir) {
    const uint64_t a = chat_tag("A"), b = chat_tag("B");
    ChatMark now{{a}, false};
    DiskCacheWriter w;
    w.set_mark_source([&] { return now; });
    w.start(dir.string(), FP, 1.0, {});
    size_t queued = 0;
    for (int32_t i = 0; i < 8; ++i)
        if (w.enqueue(make_snap({40 + i, 2, 3, 4, 5}), logits())) ++queued;
    now = {{b}, false};
    bool rejected = false;
    for (int32_t i = 100; i < 120 && !rejected; ++i) rejected = !w.enqueue(make_snap({40 + i, 2, 3, 4, 5}), logits());
    w.flush();
    w.stop();
    EXPECT(queued >= 1 && rejected);
    TagIndex idx(dir.string());
    EXPECT(idx.release(b).empty());
    EXPECT(idx.release(a).size() >= queued);
}

void test_tag_index_save_failure_keeps_old(const fs::path& dir) {
    std::ofstream(dir / "keep.bin") << "x";
    std::ofstream(dir / "other.bin") << "x";
    const uint64_t a = chat_tag("A");
    {
        TagIndex idx(dir.string());
        idx.add("keep.bin", {a});
        // Non-empty directory at tags.idx.tmp makes NewFile unlink/open fail.
        fs::create_directories(dir / "tags.idx.tmp" / "block");
        idx.add("other.bin", {a});
        fs::remove_all(dir / "tags.idx.tmp");
    }
    TagIndex reloaded(dir.string());
    EXPECT(reloaded.tags_of("keep.bin") == Tags{a});
    EXPECT(reloaded.tags_of("other.bin").empty());
}

void write_three(const fs::path& dir, uint64_t fp) {
    ChatMark now{{chat_tag("A")}, false};
    DiskCacheWriter w;
    w.set_mark_source([&] { return now; });
    w.start(dir.string(), fp, 1.0, {});
    for (int32_t i = 0; i < 3; i++) EXPECT(w.enqueue(make_snap({10 + i, 20, 30, 40, 50}), logits()));
    w.flush();
    w.stop();
}

constexpr uint32_t BIN = DISK_MAGIC, SEG = SEG_MAGIC;

// A folder from an older version: cache files and no index. Nothing of it can be deleted by chat, so it goes
void test_files_without_an_index(const fs::path& dir) {
    write_three(dir, FP);
    EXPECT(bins_in(dir) == 3);
    fs::remove(dir / "tags.idx");
    const ForgetStats gone = sweep_unknown(*std::make_shared<TagIndex>(dir.string()), dir.string(), BIN, SEG);
    EXPECT(gone.files == 3 && gone.bytes > 0 && bins_in(dir) == 0);
}

// An index cut in the middle of a line: the files before the cut stay known, the cut one is swept
void test_a_cut_index(const fs::path& dir) {
    write_three(dir, FP);
    const std::string text = [&] {
        std::ifstream in(dir / "tags.idx");
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }();
    const size_t cut = text.rfind('\n', text.size() - 2);
    EXPECT(cut != std::string::npos);
    {
        std::ofstream out(dir / "tags.idx", std::ios::trunc);
        out << text.substr(0, cut + 1 + (text.size() - cut) / 2);  // half of the last line, no newline
    }
    const auto index = std::make_shared<TagIndex>(dir.string());
    const ForgetStats gone = sweep_unknown(*index, dir.string(), BIN, SEG);
    EXPECT(gone.files == 1 && bins_in(dir) == 2);
    EXPECT(index->release(chat_tag("A")).size() == 2);  // the two known files are still forgettable
}

// A crash after the index entry and before the file: the entry has no file and nothing is left behind. The other
// order (file first) is never written, so no file without an entry exists after a crash
void test_a_crash_between_index_and_file(const fs::path& dir) {
    TagIndex index(dir.string());
    index.add("0000000000000001-aaaa.bin", {chat_tag("A")});
    TagIndex again(dir.string());
    EXPECT(!again.knows("0000000000000001-aaaa.bin"));  // no file: dropped at load
    EXPECT(sweep_unknown(again, dir.string(), BIN, SEG).files == 0);
}

// A chat deleted while its files are queued or written: nothing of it is on the disk afterwards
void test_a_delete_during_writes(const fs::path& dir) {
    const uint64_t a = chat_tag("A");
    for (int round = 0; round < 20; round++) {
        ChatMark now{{a}, false};
        DiskCacheWriter w;
        w.set_mark_source([&] { return now; });
        w.start(dir.string(), FP, 1.0, {});
        for (int32_t i = 0; i < 6; i++) w.enqueue(make_snap({100 + round, i, 3, 4, 5, 6}), logits());
        w.forget(a, false);
        w.flush();
        EXPECT(bins_in(dir) == 0);
        w.stop();
    }
}

// Two models share the folder: one index, a deleted chat goes from both, the sweep keeps what is indexed
void test_two_models_in_one_folder(const fs::path& dir) {
    write_three(dir, FP);
    write_three(dir, FP + 1);
    EXPECT(bins_in(dir) == 6);
    const auto index = tag_index(dir.string());
    EXPECT(sweep_unknown(*index, dir.string(), BIN, SEG).files == 0);
    DiskCacheWriter w;
    w.start(dir.string(), FP, 1.0, {});
    const ForgetStats gone = w.forget(chat_tag("A"), false);
    EXPECT(gone.files == 6 && bins_in(dir) == 0);
    w.stop();
}

}  // namespace

int main() {
    test_slot_marks();
    const tona::test::TempDir tmp("tona-forget-chat");
    for (const char* d : {"idx", "two", "fork", "old", "cut", "crash", "race", "models", "qfull", "savefail"})
        fs::create_directories(tmp.path() / d);
    test_tags_and_index(tmp.path() / "idx");
    test_two_chats_with_a_common_beginning(tmp.path() / "two");
    test_a_fork_held_by_two_chats(tmp.path() / "fork");
    test_files_without_an_index(tmp.path() / "old");
    test_a_cut_index(tmp.path() / "cut");
    test_a_crash_between_index_and_file(tmp.path() / "crash");
    test_a_delete_during_writes(tmp.path() / "race");
    test_two_models_in_one_folder(tmp.path() / "models");
    test_queue_full_does_not_tag_index(tmp.path() / "qfull");
    test_tag_index_save_failure_keeps_old(tmp.path() / "savefail");
    printf("forget_chat tests passed\n");
    return 0;
}
