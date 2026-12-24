// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC helper process on Windows. The server starts `tona.exe --tona-aac-helper` from its own folder as a
// zero-capability AppContainer process (no files, no network, no registry writes; Microsoft Learn, "AppContainer
// isolation"), inside a job object (one process, which also forbids child processes; memory and CPU-time caps, no UI
// access, killed when the server lets go), with only three inherited handles (stdin, stdout, NUL as stderr), a clean
// environment, no dynamic code, no extension points, and no remote images. The access units go in through one pipe,
// the decoded records come back through the other and are validated exactly as on Linux (aac_pump.h). Where the
// helper cannot be started the call fails closed: nothing is decoded in the server process.
#ifdef _WIN32

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// Keep <windows.h> above the Win32 headers that need its types so clang-format does not reorder them.
#include <accctrl.h>
#include <aclapi.h>
#include <userenv.h>

#include "media/audio/aac_isolate.h"
#include "media/audio/aac_proto.h"
#include "media/audio/aac_pump.h"
#include "media/audio/aac_win_desktop.h"
#include "media/audio/aac_win_sandbox.h"

namespace tona::audio::isolate {

namespace {

std::atomic<bool> g_no_helper_here{false};  // this session cannot run the helper (see win::remember_no_helper)

constexpr int kExitGraceMs = 2000;  // time a helper gets to exit after its closing record
constexpr DWORD kCancelPollMs = 5;  // between two cancel requests for a write that does not end

bool wide_path(const std::string& utf8, std::wstring& out) {
    if (utf8.empty()) return false;
    const int n =
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (n <= 0) return false;
    out.assign(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), out.data(), n);
    return true;
}

// The command line: the program quoted, then its arguments. An argument with a blank is quoted; one with a quote or
// a trailing backslash is refused rather than escaped. The helper's own arguments are fixed flags.
bool command_line(const Job& job, const std::wstring& program, std::wstring& cmd) {
    cmd = L"\"" + program + L"\"";
    for (const std::string& a : job.args) {
        std::wstring w;
        if (a.empty() || a.find('"') != std::string::npos || a.back() == '\\' || !wide_path(a, w)) return false;
        const bool blank = a.find_first_of(" \t") != std::string::npos;
        cmd += blank ? L" \"" + w + L"\"" : L" " + w;
    }
    return true;
}

// Both ends of a pipe, neither inheritable: the child's ends become inheritable only around the start (inherit()).
bool make_pipe(win::Handle& read, win::Handle& write) {
    SECURITY_ATTRIBUTES sa{static_cast<DWORD>(sizeof sa), nullptr, FALSE};
    HANDLE r = nullptr;
    HANDLE w = nullptr;
    if (!CreatePipe(&r, &w, &sa, 0)) return false;
    read.reset(r);
    write.reset(w);
    return true;
}

void inherit(const win::Stdio& io, bool on) {
    for (HANDLE h : {io.in, io.out, io.err}) SetHandleInformation(h, HANDLE_FLAG_INHERIT, on ? HANDLE_FLAG_INHERIT : 0);
}

struct Child {
    win::Handle process;
    win::Handle job;
    win::Handle to_child;       // the server writes the access units here
    win::Handle from_child;     // the server reads the records here
    bool left_in_time = false;  // it exited by itself within the grace time
    DWORD exit_code = 1;
};

bool start_child(const Job& job, const win::Limits& lim, Child& child) {
    std::wstring program;
    std::wstring cmd;
    if (!wide_path(job.helper, program) || !command_line(job, program, cmd)) return false;
    win::Handle in_r;
    win::Handle in_w;
    win::Handle out_r;
    win::Handle out_w;
    win::Handle nul(CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr));
    if (!make_pipe(in_r, in_w) || !make_pipe(out_r, out_w)) return false;
    win::AppContainer ac;
    if (!ac.open(program)) return false;
    if (!win::allow_container_on_desktop(ac)) {  // the helper inherits the window station and desktop of this thread
        return false;  // not remembered: this thread's desktop may differ from the next one's, and the answer is quick
    }
    win::Handle limited = win::make_job(lim);
    if (!limited.valid()) return false;
    const win::Stdio io{in_r.get(), out_w.get(), nul.get()};
    PROCESS_INFORMATION pi{};
    inherit(io, true);
    const bool spawned = win::spawn_confined(program, cmd, ac, io, pi);
    inherit(io, false);  // another child started now must not hold the helper's pipe ends
    if (!spawned) return false;
    win::Handle proc(pi.hProcess);
    win::Handle thread(pi.hThread);
    if (!AssignProcessToJobObject(limited.get(), proc.get()) || ResumeThread(thread.get()) == static_cast<DWORD>(-1)) {
        TerminateProcess(proc.get(), 1);
        WaitForSingleObject(proc.get(), kExitGraceMs);
        return false;
    }
    child.process = std::move(proc);
    child.job = std::move(limited);
    child.to_child = std::move(in_w);
    child.from_child = std::move(out_r);
    return true;
}

// Writes the config, then the units, from its own thread; ends when the end marker is sent or the pipe breaks.
void feed(Feeder& feeder, HANDLE pipe) {
    for (;;) {
        feeder.refill();
        if (!feeder.pending()) return;
        DWORD put = 0;
        if (!WriteFile(pipe, feeder.data(), static_cast<DWORD>(std::min<size_t>(feeder.size(), kInputChunk)), &put,
                       nullptr) ||
            put == 0) {
            return;
        }
        feeder.consumed(put);
    }
}

// One round of reading. Returns false when the exchange is over; `result` then holds the outcome.
bool receive_some(Child& c, Reader& reader, Outcome& result, bool& helper_ended) {
    DWORD avail = 0;
    if (!PeekNamedPipe(c.from_child.get(), nullptr, 0, nullptr, &avail, nullptr)) {
        result = Outcome::Damaged;  // the helper ended before its closing record
        helper_ended = true;
        return false;
    }
    if (avail == 0) {
        if (WaitForSingleObject(c.process.get(), 2) == WAIT_OBJECT_0) {
            // It may have written its last bytes just before it ended.
            if (PeekNamedPipe(c.from_child.get(), nullptr, 0, nullptr, &avail, nullptr) && avail > 0) return true;
            result = Outcome::Damaged;
            helper_ended = true;
            return false;
        }
        return true;
    }
    char buf[1 << 16];
    DWORD got = 0;
    if (!ReadFile(c.from_child.get(), buf, std::min<DWORD>(avail, sizeof buf), &got, nullptr) || got == 0) {
        result = Outcome::Damaged;
        helper_ended = true;
        return false;
    }
    reader.add(buf, got);
    bool ok = false;
    switch (reader.parse(ok)) {
        case Reader::State::More:
            return true;
        case Reader::State::Finished:
            result = ok ? Outcome::Ok : Outcome::Damaged;
            return false;
        case Reader::State::Stopped:
            result = Outcome::Stopped;
            return false;
        case Reader::State::Damaged:
            break;
    }
    result = Outcome::Damaged;
    return false;
}

// Ends the exchange in the order that cannot hang: the helper gets a short time to leave after a good closing record,
// the job is ended in every case, and only then the writer is released. A hostile helper may stop reading and not
// exit; its writer sits in a synchronous WriteFile, and a pipe end inherited by another child at the instant of the
// start keeps the pipe from breaking when the helper dies. So the write is cancelled until the writer is done:
// CancelIoEx marks pending I/O of any thread on the handle, CancelSynchronousIo the I/O of the writer thread (Microsoft
// Learn, both pages). The handle is closed only after the writer has joined.
void settle(Child& c, std::thread& writer, const std::atomic<bool>& writer_done, bool graceful) {
    c.left_in_time = WaitForSingleObject(c.process.get(), graceful ? kExitGraceMs : 0) == WAIT_OBJECT_0;
    if (c.left_in_time) GetExitCodeProcess(c.process.get(), &c.exit_code);
    TerminateJobObject(c.job.get(), 1);
    while (!writer_done.load()) {
        CancelIoEx(c.to_child.get(), nullptr);
        CancelSynchronousIo(writer.native_handle());
        Sleep(kCancelPollMs);
    }
    writer.join();
    c.to_child.reset();
}

Outcome exchange(Child& c, const Job& job, const Emit& on_frame, const Limits& limits) {
    Feeder feeder(job);
    Reader reader(on_frame);
    std::atomic<bool> writer_done{false};
    std::thread writer([&] {
        feed(feeder, c.to_child.get());
        writer_done = true;
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(limits.wall_ms);
    Outcome result = Outcome::Damaged;
    bool helper_ended = false;  // its side of the pipe ended: it may be leaving with an exit status (see settle)
    while (std::chrono::steady_clock::now() < deadline && receive_some(c, reader, result, helper_ended)) {
    }
    if (std::chrono::steady_clock::now() >= deadline) result = Outcome::Damaged;
    // After a good closing record, or when the helper's own end closed, it gets the grace time to leave and say why
    // (library missing, cannot isolate). A deadline, a stop, or bad bytes end it at once.
    settle(c, writer, writer_done, result == Outcome::Ok || helper_ended);
    return result;
}

std::atomic<bool> g_helper_worked{false};  // some helper in this process has answered Ok

// The helper's exit status refines what the exchange saw.
Outcome with_exit_status(Outcome out, DWORD code) {
    if (code ==
        win::kStatusDllInitFailed) {  // see win::remember_no_helper: the session cannot run it, or one start did not
        if (win::remember_no_helper(code, g_helper_worked)) g_no_helper_here = true;
        return Outcome::Unavailable;
    }
    if (code == static_cast<DWORD>(aac::kExitLibraryMissing)) return Outcome::LibraryMissing;
    if (code == static_cast<DWORD>(aac::kExitCannotIsolate)) return Outcome::Unavailable;
    if (out == Outcome::Ok && code != 0) return Outcome::Damaged;
    return out;
}

}  // namespace

std::string default_helper() {
    wchar_t buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof buf / sizeof buf[0]));
    if (n == 0 || n >= sizeof buf / sizeof buf[0]) return {};
    const std::filesystem::path p = std::filesystem::path(std::wstring(buf, n)).parent_path() / L"tona.exe";
    const std::u8string u8 = p.u8string();  // one object: iterators of two temporaries do not form a range
    return std::string(u8.begin(), u8.end());
}

Outcome run(const Job& job, const Emit& on_frame, const Limits& limits) {
    // The error mode belongs to the whole process and a child inherits it (Microsoft Learn, SetErrorMode). tona sets it
    // at its start; a program that does not (the tests) gets it once, before its first helper, with the same flags.
    static std::once_flag mode_once;
    std::call_once(mode_once, [] { SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX); });
    if (g_no_helper_here) return Outcome::Unavailable;
    std::wstring program;
    std::error_code ec;
    if (!wide_path(job.helper, program) || !std::filesystem::is_regular_file(program, ec)) return Outcome::Unavailable;
    Child child;
    if (!start_child(job, win::limits_for_job(limits), child)) return Outcome::Unavailable;
    const Outcome out = exchange(child, job, on_frame, limits);
    // A helper that had to be killed after a good closing record is not trusted.
    if (out == Outcome::Ok && !child.left_in_time) return Outcome::Damaged;
    const Outcome final_out = with_exit_status(out, child.exit_code);
    if (final_out == Outcome::Ok) g_helper_worked = true;
    return final_out;
}

}  // namespace tona::audio::isolate

#endif
