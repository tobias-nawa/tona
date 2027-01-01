// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona detect`: arguments, exit codes, output for a text the mark never touched (tiny model with a real tokenizer)
#ifndef _WIN32
#include <unistd.h>
#endif

#include <filesystem>
#include <fstream>
#include <sstream>
#include <streambuf>
#include <string>

#include "client/detect_cmd.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
using namespace tona::client;
using tona::test::TempDir;

namespace {

struct Run {
    int code = 0;
    std::string out, err;
};

// Stream buffer that yields one byte and then throws an I/O failure so istream sets badbit mid-read.
class FailingBuf : public std::streambuf {
protected:
    int_type underflow() override {
        if (served_) throw std::ios_base::failure("simulated read error");
        served_ = true;
        ch_ = 'x';
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }

private:
    bool served_ = false;
    char ch_ = 0;
};

Run detect(const Env& env, const std::vector<std::string>& args) {
    std::ostringstream out, err;
    Io io;
    io.out = &out, io.err = &err;
    const int code = run_detect(env, args, io);
    return {code, out.str(), err.str()};
}

bool has(const std::string& s, const std::string& what) { return s.contains(what); }

void test_detect() {
    TempDir dir("client-detect");
    const std::string model = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const std::string text = (dir.path() / "text.txt").string();
    std::ofstream(text) << "A short text written by a person.\n";
    Env env = Env::for_checkout(dir.path().string());
    env.models_dir = (dir.path() / "no-models").string();

    const Run plain = detect(env, {"--model", model, text});
    EXPECT(plain.code == kExitOk && has(plain.out, "verdict: too short to tell") &&
           has(plain.out, "false-positive rate"));
    const Run json = detect(env, {"--json", "--first", "5", "--model", model, text});
    EXPECT(json.code == kExitOk && has(json.out, "\"verdict\":\"too short to tell\"") && has(json.out, "\"counted\""));
    // Several files: each gets its own block
    EXPECT(has(detect(env, {"--model", model, text, text}).out, text + ":"));

    EXPECT(detect(env, {"--model", model}).code == kExitUsage);
    EXPECT(detect(env, {"--bogus", text}).code == kExitUsage);
    EXPECT(detect(env, {"--model", model, (dir.path() / "missing.txt").string()}).code == kExitFailed);
    EXPECT(detect(env, {"--model", model, dir.path().string()}).code == kExitFailed);
#ifndef _WIN32
    if (::geteuid() != 0) {
        const fs::path unreadable = dir.path() / "secret.txt";
        std::ofstream(unreadable) << "cannot be opened once permissions are stripped\n";
        fs::permissions(unreadable, fs::perms::none);
        const Run denied = detect(env, {"--model", model, unreadable.string()});
        fs::permissions(unreadable, fs::perms::owner_all);
        EXPECT(denied.code == kExitFailed && denied.out.empty() && has(denied.err, "could not open"));
    }
#endif
    // No installed model and none named: nothing to tokenize with
    const Run none = detect(env, {text});
    EXPECT(none.code == kExitFailed && has(none.err, "no tokenizer found"));
}

void test_detect_stream_limits_and_errors() {
    std::string out, err;
    {
        std::istringstream empty("");
        EXPECT(read_detect_stream(empty, 16, out, err) && out.empty() && err.empty());
    }
    {
        const std::string exact(65536, 'a');
        std::istringstream in(exact);
        EXPECT(read_detect_stream(in, 65536, out, err) && out == exact && err.empty());
    }
    {
        std::istringstream over(std::string(65537, 'a'));
        EXPECT(!read_detect_stream(over, 65536, out, err) && out.empty() && has(err, "exceeds size limit"));
    }
    {
        // Bounded read stops right after max_bytes + 1 rather than draining an unbounded stream.
        std::istringstream big(std::string(200000, 'b'));
        EXPECT(!read_detect_stream(big, 16, out, err) && out.empty() && has(err, "exceeds size limit"));
        EXPECT(big.tellg() <= 17);
    }
    {
        std::istringstream bad("ok");
        bad.setstate(std::ios::badbit);
        EXPECT(!read_detect_stream(bad, 16, out, err) && out.empty() && has(err, "read error"));
    }
    {
        std::istringstream failed("ok");
        failed.setstate(std::ios::failbit);
        EXPECT(!read_detect_stream(failed, 16, out, err) && out.empty() && has(err, "read error"));
    }
    {
        FailingBuf fb;
        std::istream broken(&fb);
        EXPECT(!read_detect_stream(broken, 64, out, err) && out.empty() && has(err, "read error"));
    }
}

}  // namespace

int main() {
    return tona::test::run("test_client_detect", [] {
        test_detect();
        test_detect_stream_limits_and_errors();
    });
}
