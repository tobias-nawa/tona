// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Helpers of the HTTP routes: ids, server-sent events, error bodies, and the waits that watch a job.
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "server/http_util.h"
#include "testing/test_support.h"

using tona::server::Job;
using tona::server::json;

namespace {

using namespace std::chrono_literals;

bool all_hex(const std::string& s) { return s.find_first_not_of("0123456789abcdef") == std::string::npos; }

void test_ids() {
    std::set<std::string> seen;
    for (int i = 0; i < 2000; i++) {
        const std::string id = tona::server::rand_id("msg_");
        EXPECT(id.rfind("msg_", 0) == 0 && id.size() == 4 + 16 + 8 && all_hex(id.substr(4)));
        seen.insert(id);
    }
    EXPECT(seen.size() == 2000);
}

void test_clock_text() {
    const std::string t = tona::server::hms();
    EXPECT(t.size() == 8 && t[2] == ':' && t[5] == ':');
    EXPECT(t.find_first_not_of("0123456789:") == std::string::npos);
}

void test_sanitize_utf8() {
    using tona::server::sanitize_utf8;
    EXPECT(sanitize_utf8("plain \xC3\xA4\xE2\x82\xAC\xF0\x9F\x98\x80") == "plain \xC3\xA4\xE2\x82\xAC\xF0\x9F\x98\x80");
    EXPECT(sanitize_utf8("a\xFC"
                         "b") ==
           "a\xEF\xBF\xBD"
           "b");
    EXPECT(sanitize_utf8("\xC0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD");                  // overlong
    EXPECT(sanitize_utf8("\xED\xA0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");  // surrogate
    EXPECT(sanitize_utf8("\xF4\x90\x80\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    EXPECT(sanitize_utf8("\xE0\x80\x80").size() == 9 && sanitize_utf8("\xF0\x80\x80\x80").size() == 12);
    EXPECT(sanitize_utf8("x\xE2\x82") == "x\xEF\xBF\xBD\xEF\xBF\xBD");  // truncated at the end
    EXPECT(sanitize_utf8("\xE2\x28\xA1").size() == 7);                  // bad continuation
    EXPECT(sanitize_utf8("").empty());
}

void test_model_identity() {
    using tona::server::identity_of;
    // The process-wide identity defaults neutrally to local-model before any model loads
    EXPECT(tona::server::model_id() == tona::server::kDefaultModelId);
    EXPECT(tona::server::model_display_name() == tona::server::kDefaultModelDisplayName);
    // The Coder keeps the id that clients are configured with
    EXPECT(identity_of("Qwen3.8-Flash-Next GSQ-RCO Coder").id == tona::server::kModelName);
    EXPECT(identity_of("Qwen3.8-Flash-Next GSQ-RCO Coder").display_name == "Qwen3.8 Flash Next Coder (local)");
    // Missing or non-alphanumeric GGUF names fall back neutrally
    EXPECT(identity_of("").id == tona::server::kDefaultModelId);
    EXPECT(identity_of("").display_name == tona::server::kDefaultModelDisplayName);
    EXPECT(identity_of("  ??  ").id == tona::server::kDefaultModelId);
    // Another model reports its own name
    const auto full = identity_of("Qwen3.8-Flash-Next GSQ-RCO");
    EXPECT(full.id == "qwen3.8-flash-next-gsq-rco");
    EXPECT(full.display_name == "Qwen3.8-Flash-Next GSQ-RCO (local)");
    EXPECT(identity_of("Ornith 1.5 / 35B_A3B").id == "ornith-1.5-35b-a3b");
    // A non-UTF-8 general.name must not reach a strict JSON dump (/v1/models answered 500)
    EXPECT(identity_of("bad\xFC name").display_name == "bad\xEF\xBF\xBD name (local)");
    // set_model_identity updates the process-wide identity
    tona::server::set_model_identity(full);
    EXPECT(tona::server::model_id() == "qwen3.8-flash-next-gsq-rco");
    EXPECT(tona::server::model_display_name() == "Qwen3.8-Flash-Next GSQ-RCO (local)");
    tona::server::set_model_identity(identity_of(""));
    EXPECT(tona::server::model_id() == tona::server::kDefaultModelId);
}

void test_dump_request() {
    namespace fs = std::filesystem;
    const tona::test::TempDir dir("http-dump");
    tona::test::set_env("TONA_DUMP_DIR", dir.path().string().c_str());
    httplib::Request req;
    req.body = "{\"model\":\"test\"}\n";
    tona::server::dump_request(req);
    tona::test::unset_env("TONA_DUMP_DIR");
    int count = 0;
    std::string name, body;
    for (const auto& entry : fs::directory_iterator(dir.path())) {
        count++;
        name = entry.path().filename().string();
        std::ifstream f(entry.path(), std::ios::binary);
        std::ostringstream ss;
        ss << f.rdbuf();
        body = ss.str();
    }
    EXPECT(count == 1 && !name.contains(':') && body == req.body);
}

void test_sse() {
    EXPECT(tona::server::sse("ping", json{{"a", 1}}) == "event: ping\ndata: {\"a\":1}\n\n");
    EXPECT(tona::server::sse("", json{{"a", 1}}) == "data: {\"a\":1}\n\n");
    // Invalid UTF-8 from the model must not make the stream throw
    EXPECT(tona::server::sse("", json{{"t", "a\xFF"}}) == "data: {\"t\":\"a\xEF\xBF\xBD\"}\n\n");
    EXPECT(tona::server::sse("", json("line\nbreak")) == "data: \"line\\nbreak\"\n\n");
}

void test_error_body() {
    const json e = tona::server::anthropic_error("invalid_request_error", "bad");
    EXPECT(e["type"] == "error" && e["error"]["type"] == "invalid_request_error" && e["error"]["message"] == "bad");
    // CORE-P0-6: malformed UTF-8 in error or tool-call JSON must serialize with U+FFFD replacement without throwing.
    const json bad = tona::server::anthropic_error("api_error", std::string("bad\xFF\xFEutf8"));
    const std::string dumped = bad.dump(-1, ' ', false, json::error_handler_t::replace);
    EXPECT(dumped.contains("\xEF\xBF\xBD"));
}

void finish_later(Job& j, std::chrono::milliseconds after) {
    std::this_thread::sleep_for(after);
    {
        std::lock_guard lk(j.mu);
        j.done = true;
    }
    j.cv.notify_all();
}

void test_drain_collects_all_pieces() {
    Job j;
    std::thread producer([&] {
        for (const char* p : {"a", "b", "c"}) {
            std::this_thread::sleep_for(20ms);
            j.push(p);
        }
        finish_later(j, 20ms);
    });
    std::string got;
    tona::server::drain(j, [&](const std::string& s) { return got += s, true; }, [] { return true; });
    producer.join();
    EXPECT(got == "abc" && !j.cancel);
}

void test_drain_cancels_when_the_consumer_stops() {
    Job j;
    j.push("x");
    j.push("y");
    int calls = 0;
    tona::server::drain(j, [&](const std::string&) { return ++calls < 1; }, [] { return true; });
    EXPECT(calls == 1 && j.cancel);
}

void test_drain_cancels_when_the_client_is_gone() {
    Job j;  // nothing arrives and the job never ends: only the liveness check can stop the wait
    const auto t0 = std::chrono::steady_clock::now();
    tona::server::drain(j, [](const std::string&) { return true; }, [] { return false; });
    EXPECT(j.cancel);
    EXPECT(std::chrono::steady_clock::now() - t0 < 5s);
}

void test_wait_started() {
    Job ready;
    ready.started = true;
    int probes = 0;
    const auto probe = [&probes] {
        probes++;
        return true;
    };
    EXPECT(tona::server::wait_started(ready, [] { return false; }, probe) && !ready.cancel && probes == 0);

    Job late;
    std::thread starter([&] {
        std::this_thread::sleep_for(100ms);
        {
            std::lock_guard lk(late.mu);
            late.started = true;
        }
        late.cv.notify_all();
    });
    EXPECT(tona::server::wait_started(late, [] { return true; }, [] { return true; }));
    starter.join();
}

// The ping runs every 5 s while the prefill is busy; a false answer means the client left
void test_wait_started_gives_up_when_the_client_leaves() {
    Job j;
    int pings = 0;
    EXPECT(!tona::server::wait_started(j, [&] { return ++pings < 1; }, [] { return true; }, 10ms, 50ms));
    EXPECT(j.cancel && pings == 1);
}

// A client that leaves during the prefill is noticed by the probe within two probe intervals, with no byte sent
void test_wait_started_notices_a_client_that_left() {
    Job j;
    std::atomic<int> pings{0};
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = tona::server::wait_started(
        j, [&] { return ++pings, true; }, [&] { return std::chrono::steady_clock::now() - t0 < 100ms; }, 50ms, 1s);
    EXPECT(!ok && j.cancel);
    EXPECT(std::chrono::steady_clock::now() - t0 < 100ms + 2 * 50ms + 30ms);
    EXPECT(pings == 0);  // the ping interval had not passed
}

// A client that stays gets its pings at the old interval, and nothing is probed once the job has started
void test_wait_started_keeps_the_ping_interval_and_stops_probing() {
    Job j;
    std::atomic<int> pings{0}, probes{0};
    std::vector<std::chrono::steady_clock::time_point> ping_at;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread starter([&] {
        std::this_thread::sleep_for(380ms);
        {
            std::lock_guard lk(j.mu);
            j.started = true;
        }
        j.cv.notify_all();
    });
    const bool ok = tona::server::wait_started(
        j,
        [&] {
            ping_at.push_back(std::chrono::steady_clock::now());
            return ++pings, true;
        },
        [&] {
            probes++;
            return true;
        },
        20ms, 100ms);
    starter.join();
    EXPECT(ok && !j.cancel);
    EXPECT(pings == 3);  // at about 100, 200 and 300 ms, as before the probe existed
    for (size_t i = 0; i < ping_at.size(); ++i) {
        const auto gap = ping_at[i] - (i ? ping_at[i - 1] : t0);
        EXPECT(gap >= 100ms && gap < 160ms);  // the ping interval, to the grain of the probe
    }
    const int after = probes;
    std::this_thread::sleep_for(100ms);
    EXPECT(probes == after && probes >= 10);  // none after the start
}

void test_drain_emits_parked_keepalive_and_cancels_on_disconnect() {
    tona::test::set_env("TONA_PARKED_PING_MS", "20");
    Job j;
    j.live_state = 3;
    std::atomic<int> ping_n{0};
    std::thread driver([&] {
        for (int i = 0; i < 400 && ping_n.load() < 1; i++) std::this_thread::sleep_for(5ms);
        j.live_state = 2;
        j.push("ok");
        finish_later(j, 15ms);
    });
    std::string got;
    std::string pings;
    tona::server::drain(
        j, [&](const std::string& s) { return got += s, true; }, [] { return true; },
        [&] {
            pings += std::string(tona::server::kParkedSse);
            ping_n.fetch_add(1);
            return true;
        });
    driver.join();
    EXPECT(got == "ok" && !j.cancel);
    EXPECT(pings.contains(": parked\n\n"));

    // Client disconnects while parked: on_parked returns false -> cancel immediately
    Job j2;
    j2.live_state = 3;
    int calls = 0;
    tona::server::drain(j2, [](const std::string&) { return true; }, [] { return true; }, [&] { return ++calls < 1; });
    EXPECT(j2.cancel && calls == 1);
    tona::test::unset_env("TONA_PARKED_PING_MS");
}

void test_signal_stop_guard() {
    std::atomic<int> stops{0};
    {
        tona::server::SignalStopGuard g([&] { stops++; });
    }
    EXPECT(stops == 0);
#ifndef _WIN32
    {
        tona::server::SignalStopGuard g([&] { stops++; });
        std::raise(SIGTERM);
        for (int i = 0; i < 100 && stops.load() == 0; i++) std::this_thread::sleep_for(5ms);
    }
    EXPECT(stops == 1);
#endif
}

}  // namespace

int main() {
    return tona::test::run("test_http_util", [] {
        test_ids();
        test_clock_text();
        test_sanitize_utf8();
        test_model_identity();
        test_dump_request();
        test_sse();
        test_error_body();
        test_drain_collects_all_pieces();
        test_drain_cancels_when_the_consumer_stops();
        test_drain_cancels_when_the_client_is_gone();
        test_wait_started();
        test_wait_started_gives_up_when_the_client_leaves();
        test_wait_started_notices_a_client_that_left();
        test_wait_started_keeps_the_ping_interval_and_stops_probing();
        test_drain_emits_parked_keepalive_and_cancels_on_disconnect();
        test_signal_stop_guard();
    });
}
