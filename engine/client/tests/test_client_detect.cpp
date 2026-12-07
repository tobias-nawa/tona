// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona detect`: arguments, exit codes, output for a text the mark never touched (tiny model with a real tokenizer)
#include <fstream>
#include <sstream>

#include "client/detect_cmd.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::client;
using tona::test::TempDir;

namespace {

struct Run {
    int code = 0;
    std::string out, err;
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
    // No installed model and none named: nothing to tokenize with
    const Run none = detect(env, {text});
    EXPECT(none.code == kExitFailed && has(none.err, "no tokenizer found"));
}

}  // namespace

int main() {
    return tona::test::run("test_client_detect", [] { test_detect(); });
}
