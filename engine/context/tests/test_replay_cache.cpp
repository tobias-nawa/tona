// Summary cache of the replay rig: an identical greedy request is answered from a file, without the server
#include <filesystem>
#include <fstream>

#include "context/tools/compact_replay/replay_io.h"
#include "testing/test_support.h"

namespace {

using tona::replay::Message;
using tona::replay::ModelClient;

void test_cache_answers_without_a_server() {
    const auto dir = std::filesystem::temp_directory_path() / "tona-replay-cache-test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    ModelClient client("127.0.0.1", 9);  // nothing listens here: a cache hit must not connect
    client.set_cache(dir.string());
    const std::vector<Message> a{{"user", "summarize section one", "", {}}};
    const std::vector<Message> b{{"user", "summarize section two", "", {}}};
    EXPECT(client.cache_path(a, 600) != client.cache_path(b, 600));
    EXPECT(client.cache_path(a, 600) != client.cache_path(a, 700));
    std::ofstream(client.cache_path(a, 600)) << "cached answer";
    double seconds = 5;
    EXPECT(client.chat(a, 600, seconds) == "cached answer" && seconds == 0 && client.cache_hits() == 1);
    bool failed = false;
    try {
        client.chat(b, 600, seconds);
    } catch (const std::exception&) {
        failed = true;  // a miss goes to the (absent) server
    }
    EXPECT(failed);
    ModelClient plain("127.0.0.1", 9);
    EXPECT(plain.cache_path(a, 600).empty());
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    return tona::test::run("test_replay_cache", [] { test_cache_answers_without_a_server(); });
}
