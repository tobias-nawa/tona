// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC helper process (media/audio/aac_isolate.h): what it may do, what it cannot see, and that it works while the
// server is busy with other threads. This test program is its own helper in the "--test-child MODE" form, so the real
// sandbox functions and the real spawn code run against hostile child behavior.
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "media/audio/aac_helper.h"
#include "media/audio/aac_isolate.h"
#include "media/audio/aac_proto.h"
#include "media/audio/aac_system.h"
#include "media/audio/container_decode.h"
#include "testing/test_support.h"

namespace {

using namespace tona::audio;
namespace iso = tona::audio::isolate;

constexpr size_t kMarkerHex = 16;

bool is_hex(char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }

// True when `region` holds the prefix followed by kMarkerHex hex digits.
bool region_has_marker(const std::vector<char>& region, ssize_t n, const std::string& prefix) {
    const auto need = static_cast<ssize_t>(prefix.size() + kMarkerHex);
    for (ssize_t i = 0; i + need <= n; i++) {
        if (std::memcmp(region.data() + i, prefix.data(), prefix.size()) != 0) continue;
        const auto first = region.begin() + i + static_cast<ssize_t>(prefix.size());
        if (std::all_of(first, first + static_cast<ssize_t>(kMarkerHex), is_hex)) return true;
    }
    return false;
}

// The readable range of a /proc/self/maps line; false for other lines.
bool readable_range(const std::string& line, unsigned long& lo, unsigned long& hi) {
    char* end = nullptr;
    lo = std::strtoul(line.c_str(), &end, 16);
    if (end == nullptr || *end != '-') return false;
    hi = std::strtoul(end + 1, &end, 16);
    if (end == nullptr || *end != ' ' || end[1] != 'r') return false;
    return !line.contains("[vvar") && !line.contains("[vsyscall]");
}

// True when the prefix is followed by kMarkerHex hex digits anywhere in this process's readable memory.
bool marker_in_memory(const std::string& prefix) {
    std::ifstream maps("/proc/self/maps");
    const int mem = ::open("/proc/self/mem", O_RDONLY);
    std::string line;
    bool found = false;
    while (!found && mem >= 0 && std::getline(maps, line)) {
        unsigned long lo = 0;
        unsigned long hi = 0;
        if (!readable_range(line, lo, hi)) continue;
        std::vector<char> buf(hi - lo);
        const ssize_t n = ::pread(mem, buf.data(), buf.size(), static_cast<off_t>(lo));
        found = n > 0 && region_has_marker(buf, n, prefix);
    }
    if (mem >= 0) ::close(mem);
    return found;
}

void send_end(int status) {
    const aac::FrameHeader end{0, status, 0};
    (void)!::write(1, &end, sizeof end);
}

// The child side, after the restrictions: what a compromised decoder might try.
int hostile_child(const std::string& mode) {
    if (mode == "open") return ::open("/etc/passwd", O_RDONLY) >= 0 ? 0 : 1;
    if (mode == "socket") return ::socket(AF_INET, SOCK_STREAM, 0) >= 0 ? 0 : 1;
    if (mode == "abort") std::abort();
    for (;;) {  // "loop"
    }
}

// The child side: well-formed and malformed answers.
int speaking_child(const std::string& mode) {
    const int16_t pcm[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const aac::FrameHeader ok{4, 2, 16000};
    const aac::FrameHeader too_big{aac::kMaxRecordFrames + 1, 2, 16000};
    if (mode == "emit") {
        for (int i = 0; i < 2; i++) {
            (void)!::write(1, &ok, sizeof ok);
            (void)!::write(1, pcm, sizeof pcm);
        }
        send_end(0);
        return 0;
    }
    if (mode.starts_with("rate")) {  // a block with a hostile sample rate, then a clean end
        const int rates[] = {0, -1, 1, 2147483647};
        const aac::FrameHeader h{4, 2, rates[mode[4] - '0']};
        (void)!::write(1, &h, sizeof h);
        (void)!::write(1, pcm, sizeof pcm);
        send_end(0);
        return 0;
    }
    if (mode == "linger") {  // a clean closing record, then it never exits (sleeping does not use CPU time)
        send_end(0);
        const int word = 0;
        for (;;) ::syscall(SYS_futex, &word, FUTEX_WAIT, 0, nullptr, nullptr, 0);
    }
    if (mode == "big") {
        (void)!::write(1, &too_big, sizeof too_big);
        return 0;
    }
    for (;;) {  // "stream"
        (void)!::write(1, &ok, sizeof ok);
        if (::write(1, pcm, sizeof pcm) < 0) return 0;
    }
}

int test_child(const std::string& mode, const std::string& arg) {
    if (mode == "scan") {  // before the filter: files are needed to read the memory map
        send_end(marker_in_memory(arg) ? 1 : 0);
        return 0;
    }
    if (!aac::apply_process_limits({}) || !aac::install_syscall_filter()) return aac::kExitCannotIsolate;
    if (mode == "mmapx" || mode == "mprotectx" || mode == "mmaprw") {
        const long len = 4096;
        void* m = reinterpret_cast<void*>(
            ::syscall(SYS_mmap, nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (mode == "mmapx")
            ::syscall(SYS_mmap, nullptr, len, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mode == "mprotectx") ::syscall(SYS_mprotect, m, len, PROT_READ | PROT_EXEC);
        send_end(0);  // only reached when the filter let the call through
        return 0;
    }
    const bool hostile = mode == "open" || mode == "socket" || mode == "abort" || mode == "loop";
    return hostile ? hostile_child(mode) : speaking_child(mode);
}

std::string read_file(const std::filesystem::path& dir, const char* name) {
    std::ifstream in(dir / name, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string self_path() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
    return n > 0 ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

iso::Outcome run_child(const std::string& mode, const iso::Emit& sink, const std::string& arg = "",
                       iso::Limits limits = {}) {
    iso::Job job;
    job.helper = self_path();
    job.args = {"--test-child", mode, arg};
    job.asc = "xx";
    job.next_unit = [](std::string&) { return false; };
    return iso::run(job, sink, limits);
}

void test_what_the_child_may_do() {
    const iso::Emit sink = [](const int16_t*, int, int, int) { return true; };
    int blocks = 0;
    const auto good = run_child("emit", [&](const int16_t* p, int f, int c, int r) {
        blocks++;
        return p[0] == 1 && p[7] == 8 && f == 4 && c == 2 && r == 16000;
    });
    EXPECT(good == iso::Outcome::Ok && blocks == 2);
    // No files and no sockets: the filter kills the child, the caller sees damaged input and lives on.
    EXPECT(run_child("open", sink) == iso::Outcome::Damaged);
    EXPECT(run_child("socket", sink) == iso::Outcome::Damaged);
    EXPECT(run_child("abort", sink) == iso::Outcome::Damaged);
    iso::Limits quick;
    quick.wall_ms = 300;
    EXPECT(run_child("loop", sink, "", quick) == iso::Outcome::Damaged);
    EXPECT(run_child("stream", [](const int16_t*, int, int, int) { return false; }) == iso::Outcome::Stopped);
    EXPECT(run_child("big", sink) == iso::Outcome::Damaged);
    // The server does not trust the helper's numbers: a hostile sample rate never reaches the sink.
    int calls = 0;
    for (const char* mode : {"rate0", "rate1", "rate2", "rate3"}) {
        const auto out = run_child(mode, [&](const int16_t*, int, int, int) {
            calls++;
            return true;
        });
        EXPECT(out == iso::Outcome::Damaged);
    }
    EXPECT(calls == 0);
    // A helper that sends its closing record and then hangs is killed after a short grace time.
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(run_child("linger", sink) == iso::Outcome::Damaged);
    EXPECT(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20));
    // After the library is loaded, no code may be mapped or made executable.
    EXPECT(run_child("mmaprw", sink) == iso::Outcome::Ok);
    EXPECT(run_child("mmapx", sink) == iso::Outcome::Damaged);
    EXPECT(run_child("mprotectx", sink) == iso::Outcome::Damaged);
    // A helper that does not exist: fail closed.
    iso::Job none;
    none.helper = "/nonexistent/tona";
    none.next_unit = [](std::string&) { return false; };
    EXPECT(iso::run(none, sink) == iso::Outcome::Unavailable);
}

// "Available" needs a positive answer from a helper that really loaded the library and isolated itself.
void test_probe_needs_a_positive_answer() {
    AacLoadOptions broken{{}, true, true, {}};
    for (const char* prog : {"/bin/true", "/bin/false"}) {
        broken.helper = prog;
        EXPECT(!aac_system_available(broken));
    }
}

// The shipped helper takes no test options: a library folder or an owner check cannot be chosen from outside.
void test_shipped_helper_refuses_test_options() {
    iso::Job job;
    job.helper = std::filesystem::path(self_path()).parent_path() / "tona";
    job.args = {aac::kHelperArg, "--any-owner", "--lib-dir", "/nonexistent"};
    job.asc = "xx";
    job.next_unit = [](std::string&) { return false; };
    EXPECT(iso::run(job, [](const int16_t*, int, int, int) { return true; }) == iso::Outcome::Damaged);
}

// The helper is a fresh process image: a secret in the server's memory is not in the helper's.
void test_child_cannot_see_parent_memory() {
    std::random_device rd;
    std::string suffix;
    while (suffix.size() < kMarkerHex) suffix += "0123456789abcdef"[rd() % 16];
    const std::string prefix = "TONA-SECRET-MARKER-";
    const std::string marker = prefix + suffix;
    EXPECT(marker_in_memory(prefix));  // control: the scanner does find it in this process
    const auto out = run_child("scan", [](const int16_t*, int, int, int) { return true; }, prefix);
    EXPECT(out == iso::Outcome::Ok);  // the child's status 0 means: not found
    EXPECT(marker.size() == prefix.size() + kMarkerHex);
}

// Decoding in the helper while other threads allocate and load libraries.
void test_busy_server(const std::filesystem::path& dir) {
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    threads.reserve(50);
    for (int i = 0; i < 50; i++) {
        threads.emplace_back([&stop, i] {
            std::vector<std::vector<char>> keep;
            while (!stop) {
                keep.emplace_back(static_cast<size_t>(1024 + (i * 97) % 8192), 'x');
                if (keep.size() > 64) keep.clear();
                if (void* h = ::dlopen("libm.so.6", RTLD_NOW)) ::dlclose(h);
            }
        });
    }
    const std::string m4a = read_file(dir, "sine_440hz.m4a");
    int good = 0;
    for (int i = 0; i < 12; i++) {
        if (decode_mp4_pcm16k(m4a, kMaxDecodedSamples).ok()) good++;
        if (run_child("emit", [](const int16_t*, int, int, int) { return true; }) == iso::Outcome::Ok) good++;
    }
    stop = true;
    for (std::thread& t : threads) t.join();
    EXPECT(good == 24 || !aac_system_available());  // all succeed when the library exists; without it only "emit"
    if (!aac_system_available()) EXPECT(good == 12);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--test-child") == 0) return test_child(argv[2], argc > 3 ? argv[3] : "");
    const std::filesystem::path dir = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    return tona::test::run("test_aac_isolation", [&] {
        test_what_the_child_may_do();
        test_child_cannot_see_parent_memory();
        test_probe_needs_a_positive_answer();
        test_shipped_helper_refuses_test_options();
        if (!dir.empty()) test_busy_server(dir);
    });
}
