// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC helper process on Windows (media/audio/aac_isolate_win.cpp): what the AppContainer and the job object stop,
// that a hung, killed, or hostile helper never takes the server down, and that the decoded audio of a damaged file
// never gets past the validation. The hostile cases run a stand-in program (aac_win_child) through the real spawn code.
#ifdef _WIN32

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>

#include "media/audio/aac_isolate.h"
#include "media/audio/aac_system.h"
#include "media/audio/aac_win_desktop.h"
#include "media/audio/container_decode.h"
#include "media/audio/tests/win_helper_precondition.h"
#include "testing/test_support.h"

namespace {

using namespace tona::audio;
namespace iso = tona::audio::isolate;

std::filesystem::path own_dir() {
    wchar_t buf[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof buf / sizeof buf[0]));
    return std::filesystem::path(std::wstring(buf, n)).parent_path();
}

std::string program(const char* name) { return (own_dir() / name).string(); }

std::string read_file(const std::filesystem::path& dir, const char* name) {
    std::ifstream f(dir / name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

const auto kKeep = [](const int16_t*, int, int, int) { return true; };

// `units` access units of 60000 bytes follow the config: with enough of them the helper cannot read them all.
iso::Outcome run_child(const char* mode, const iso::Emit& emit = kKeep, int wall_ms = 20000,
                       const std::string& arg = {}, int units = 0) {
    iso::Job job;
    job.helper = program("tona_aac_win_child.exe");
    job.args = {mode};
    if (!arg.empty()) job.args.push_back(arg);
    job.asc = std::string("\x12\x10", 2);
    job.next_unit = [units](std::string& unit) mutable {
        if (units-- <= 0) return false;
        unit.assign(60000, 'x');
        return true;
    };
    return iso::run(job, emit, iso::Limits{wall_ms});
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// A file in the user's temp folder (the container has no access to it) and a port the test listens on.
struct Bait {
    std::filesystem::path dir;
    SOCKET listener = INVALID_SOCKET;
    unsigned short port = 0;
    Bait() {
        dir = std::filesystem::temp_directory_path() / ("tona-aac-probe-" + std::to_string(GetCurrentProcessId()));
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "secret.txt") << "secret";
        WSADATA wsa;
        WSAStartup(MAKEWORD(2, 2), &wsa);
        listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        int len = sizeof a;
        if (bind(listener, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && listen(listener, 4) == 0 &&
            getsockname(listener, reinterpret_cast<sockaddr*>(&a), &len) == 0)
            port = ntohs(a.sin_port);
    }
    ~Bait() {
        closesocket(listener);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    bool someone_connected() const {
        fd_set set;
        FD_ZERO(&set);
        FD_SET(listener, &set);
        const timeval none{0, 0};
        return select(0, &set, nullptr, nullptr, &none) > 0;
    }
};

// Each probe asks the child to try something the protections forbid; status 0 from the child means it was refused.
void test_what_the_child_may_do() {
    Bait bait;
    EXPECT(bait.port != 0);
    EXPECT(run_child("probe_confined") == iso::Outcome::Ok);
    struct Probe {
        const char* mode;
        std::string arg;
    };
    const Probe probes[] = {{"probe_file", (bait.dir / "secret.txt").string()},
                            {"probe_net", std::to_string(bait.port)},
                            {"probe_proc", {}},
                            {"probe_exec", {}},
                            {"probe_reg", {}},
                            {"probe_env", {}},
                            {"probe_handles", {}},
                            {"probe_clipboard", {}},
                            {"probe_atoms", {}},
                            {"probe_windows", {}},
                            {"probe_mem", {}}};
    for (const Probe& p : probes) {
        const iso::Outcome out = run_child(p.mode, kKeep, 20000, p.arg);
        if (out != iso::Outcome::Ok) std::fprintf(stderr, "the child was able to do: %s\n", p.mode);
        EXPECT(out == iso::Outcome::Ok);
    }
    EXPECT(!bait.someone_connected());
    iso::Job none;
    none.helper = program("does_not_exist.exe");
    none.asc = "xx";
    none.next_unit = [](std::string&) { return false; };
    EXPECT(iso::run(none, kKeep) == iso::Outcome::Unavailable);
    EXPECT(run_child("libmissing") == iso::Outcome::LibraryMissing);
    // It closes its end and leaves 50 ms later: the exit status still tells why, not "damaged file".
    EXPECT(run_child("closemissing") == iso::Outcome::LibraryMissing);
    EXPECT(run_child("cannot") == iso::Outcome::Unavailable);
}

// A helper that dies, hangs, spins, or sends nonsense ends the call with "damaged" and the server goes on.
void test_hostile_helper_ends_the_call() {
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(run_child("die") == iso::Outcome::Damaged);
    EXPECT(run_child("garbage") == iso::Outcome::Damaged);
    EXPECT(run_child("big") == iso::Outcome::Damaged);
    int calls = 0;
    EXPECT(run_child("rate", [&](const int16_t*, int, int, int) { return ++calls > 0; }) == iso::Outcome::Damaged);
    EXPECT(calls == 0);  // a hostile sample rate never reaches the sink
    EXPECT(run_child("stream", [](const int16_t*, int, int, int) { return false; }) == iso::Outcome::Stopped);
    EXPECT(seconds_since(t0) < 30);
    // A hang and a busy loop are ended at the wall-clock limit; a helper that lingers after its closing record is
    // killed.
    const auto t1 = std::chrono::steady_clock::now();
    EXPECT(run_child("hang", kKeep, 2000) == iso::Outcome::Damaged);
    EXPECT(run_child("spin", kKeep, 2000) == iso::Outcome::Damaged);
    EXPECT(run_child("linger") == iso::Outcome::Damaged);
    EXPECT(seconds_since(t1) < 20);
    // The same with more input than the pipes hold: the writer is blocked in WriteFile when the helper has said its
    // last word and does not exit. The call must still return within the grace time plus a second.
    const auto t2 = std::chrono::steady_clock::now();
    EXPECT(run_child("linger", kKeep, 20000, {}, 200) == iso::Outcome::Damaged);
    EXPECT(seconds_since(t2) < 3.0);
}

AacLoadOptions with_test_helper() {
    AacLoadOptions o;
    o.helper = program("tona_aac_test_helper.exe");
    return o;
}

// The real decoder in the helper: the same audio through both containers, and damaged files that never crash the
// caller.
void test_decoding_and_damaged_files(const std::filesystem::path& dir) {
    if (!tona::audio::test::helper_test_may_run()) return;
    const AacLoadOptions opts = with_test_helper();
    EXPECT(aac_system_available(opts));
    const std::string m4a = read_file(dir, "sine_440hz.m4a");
    const std::string adts = read_file(dir, "sine_aac.aac");
    const auto a = decode_aac_mp4(m4a, kMaxDecodedSamples, opts);
    const auto b = decode_aac_adts(adts, kMaxDecodedSamples, opts);
    EXPECT(a.ok() && b.ok() && a.value.size() > 2000 && b.value.size() > 2000);
    EXPECT(decode_aac_mp4(m4a, 100, opts).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_aac_adts(adts.substr(0, 5), kMaxDecodedSamples, opts).ok());
    // Cut and flipped files: any answer is fine except a crash or a hang of this process.
    std::mt19937 rng(7);
    for (int i = 0; i < 24; i++) {
        std::string m = i % 2 == 0 ? m4a : adts;
        if (i % 3 == 0) m.resize(m.size() * (i + 1) / 25);
        for (int k = 0; k < 8 && !m.empty(); k++) m[rng() % m.size()] = static_cast<char>(rng());
        const auto r =
            i % 2 == 0 ? decode_aac_mp4(m, kMaxDecodedSamples, opts) : decode_aac_adts(m, kMaxDecodedSamples, opts);
        EXPECT(r.ok() || !r.error.message.empty());
    }
    // Without a helper the answer is one plain sentence and nothing is decoded in this process.
    AacLoadOptions missing;
    missing.helper = program("does_not_exist.exe");
    const auto none = decode_aac_mp4(m4a, kMaxDecodedSamples, missing);
    EXPECT(!none.ok() && none.error.message.contains("isolated process"));
    EXPECT(!aac_system_available(missing));
}

// The shipped helper is the `tona` program next to the server; the test starts it when the build made it.
void test_shipped_helper() {
    if (!std::filesystem::exists(own_dir() / "tona.exe")) {
        std::fprintf(stderr, "note: tona.exe was not built next to this test, the shipped helper check is skipped\n");
        return;
    }
    // A development build links OpenSSL as DLLs, which the container cannot read; the release build links it
    // statically (scripts/release-build-windows.sh), and that one is the shipped helper.
    if (!tona::audio::test::helper_test_may_run()) return;
    wchar_t found[MAX_PATH];
    for (const wchar_t* dll : {L"libcrypto-3-x64.dll", L"libcrypto-4-x64.dll"}) {
        if (SearchPathW(nullptr, dll, nullptr, MAX_PATH, found, nullptr) != 0) {
            std::fprintf(stderr, "note: tona.exe needs the OpenSSL DLLs here, the shipped helper check is skipped\n");
            return;
        }
    }
    const std::string path = iso::default_helper();
    EXPECT(!path.empty() && std::filesystem::exists(path));
    EXPECT(aac_system_available());
}

// Rights the container SID holds on `object` through entries naming it (not through ALL APPLICATION PACKAGES).
DWORD rights_of_container(HANDLE object, PSID sid) {
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetSecurityInfo(object, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &dacl, nullptr, &sd) !=
        ERROR_SUCCESS) {
        return 0;
    }
    DWORD rights = 0;
    for (DWORD i = 0; dacl != nullptr && i < dacl->AceCount; i++) {
        void* ace = nullptr;
        if (!GetAce(dacl, i, &ace)) continue;
        const auto* a = static_cast<ACCESS_ALLOWED_ACE*>(ace);
        if (a->Header.AceType == ACCESS_ALLOWED_ACE_TYPE &&
            EqualSid(const_cast<PSID>(static_cast<const void*>(&a->SidStart)), sid)) {
            rights |= a->Mask;
        }
    }
    LocalFree(sd);
    return rights;
}

// Replaces the DACL of `object` by one entry: the current user, all rights (what a service or ssh session has).
bool only_the_user(HANDLE object) {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    DWORD len = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &len);
    std::vector<char> buf(len);
    const bool got = GetTokenInformation(token, TokenUser, buf.data(), len, &len) != 0;
    CloseHandle(token);
    if (!got) return false;
    EXPLICIT_ACCESS_W ea{};
    ea.grfAccessPermissions = GENERIC_ALL;
    ea.grfAccessMode = SET_ACCESS;
    BuildTrusteeWithSidW(&ea.Trustee, reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid);
    PACL acl = nullptr;
    if (SetEntriesInAclW(1, &ea, nullptr, &acl) != ERROR_SUCCESS) return false;
    const DWORD rc =
        SetSecurityInfo(object, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, acl, nullptr);
    LocalFree(acl);
    return rc == ERROR_SUCCESS;
}

// One exit code 0xC0000142 switches the helper off only while none has ever worked; afterwards it fails one file.
void test_dll_init_failure_is_remembered_only_before_the_first_success() {
    using iso::win::remember_no_helper;
    for (const DWORD status : iso::win::kLoaderFailures) {
        EXPECT(iso::win::is_loader_failure(status));
        EXPECT(!remember_no_helper(status, true));
        EXPECT(remember_no_helper(status, false) == (status == iso::win::kStatusDllInitFailed));
    }
    // Ordinary exits are not loader failures: 0 (done), 3 (a helper that died), bad input, and a crash status.
    for (const DWORD code : {0U, 1U, 3U, 0xC0000005U}) EXPECT(!iso::win::is_loader_failure(code));
    // A hostile helper that chooses the code after the probes have worked costs that file, not the later ones.
    EXPECT(run_child("probe_confined") == iso::Outcome::Ok);
    EXPECT(run_child("dllfail") == iso::Outcome::Unavailable);
    EXPECT(run_child("dllmissing") == iso::Outcome::Unavailable);
    EXPECT(run_child("probe_confined") == iso::Outcome::Ok);
}

// A session whose window station and desktop do not name the container (a service, ssh, or CI job): the server adds the
// container SID with the two smallest rights, nothing else, and the helper decodes. When the lists cannot be changed,
// the call ends at once with "unavailable" and does not wait.
void test_session_without_desktop_access() {
    const HWINSTA old_station = GetProcessWindowStation();
    const HDESK old_desktop = GetThreadDesktop(GetCurrentThreadId());
    const std::wstring name = L"TonaAacTest" + std::to_wstring(GetCurrentProcessId());
    const HWINSTA station =
        CreateWindowStationW(name.c_str(), 0, WINSTA_ALL_ACCESS | READ_CONTROL | WRITE_DAC, nullptr);
    if (station == nullptr || !SetProcessWindowStation(station)) {
        std::fprintf(stderr, "note: cannot create a window station here, the no-desktop check is skipped\n");
        return;
    }
    const HDESK desktop = CreateDesktopW(L"d", nullptr, nullptr, 0, GENERIC_ALL | READ_CONTROL | WRITE_DAC, nullptr);
    EXPECT(desktop != nullptr && SetThreadDesktop(desktop));
    EXPECT(only_the_user(station) && only_the_user(desktop));
    iso::win::AppContainer ac;
    EXPECT(ac.open(std::filesystem::path(program("tona_aac_win_child.exe")).wstring()));
    EXPECT(!iso::win::allows(station, ac.sid(), iso::win::kStationRights));
    EXPECT(iso::win::allow_container_on_desktop(ac));
    EXPECT(iso::win::allows(station, ac.sid(), iso::win::kStationRights));
    EXPECT(rights_of_container(station, ac.sid()) == iso::win::kStationRights);
    EXPECT(rights_of_container(desktop, ac.sid()) == iso::win::kDesktopRights);
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(run_child("probe_confined") == iso::Outcome::Ok);
    EXPECT(run_child("probe_clipboard") == iso::Outcome::Ok);
    EXPECT(run_child("probe_atoms") == iso::Outcome::Ok);  // the child added an atom to the job's table ...
    EXPECT(GlobalFindAtomW(L"tona.aac.probe") == 0);       // ... which is not the one of this session
    EXPECT(seconds_since(t0) < 20.0);
    // No right to change the list (no WRITE_DAC on the handle): the helper cannot start, and the answer is immediate.
    const HDESK locked =
        CreateDesktopW(L"locked", nullptr, nullptr, 0, DESKTOP_READOBJECTS | DESKTOP_CREATEWINDOW, nullptr);
    EXPECT(locked != nullptr && SetThreadDesktop(locked));
    const auto t1 = std::chrono::steady_clock::now();
    EXPECT(run_child("probe_confined") == iso::Outcome::Unavailable);
    EXPECT(seconds_since(t1) < 2.0);
    SetThreadDesktop(old_desktop);
    SetProcessWindowStation(old_station);
    CloseDesktop(locked);
    CloseDesktop(desktop);
    CloseWindowStation(station);
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path dir = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    return tona::test::run("test_aac_win_isolation", [&] {
        test_what_the_child_may_do();
        test_hostile_helper_ends_the_call();
        test_dll_init_failure_is_remembered_only_before_the_first_success();
        test_session_without_desktop_access();
        test_shipped_helper();
        if (!dir.empty()) test_decoding_and_damaged_files(dir);
    });
}

#else
int main() { return 0; }
#endif
