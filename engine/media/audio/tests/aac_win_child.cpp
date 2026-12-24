// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A stand-in for the AAC helper on Windows that does hostile things on request ("aac_win_child MODE"). The test starts
// it through the real spawn code (aac_isolate_win.cpp), so each probe runs inside the real AppContainer and job. A
// "probe_*" mode tries something the protections must forbid and answers with the closing record: status 0 means the
// action was refused, status 1 means it worked (the test fails then).
#ifdef _WIN32

#include <cstdint>
#include <cstdlib>
#include <cstring>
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

#include "media/audio/aac_helper.h"
#include "media/audio/aac_proto.h"

namespace {

using tona::audio::aac::FrameHeader;

constexpr const wchar_t* kProbeAtom = L"tona.aac.probe";

void put(const void* p, size_t n) {
    DWORD w = 0;
    WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), p, static_cast<DWORD>(n), &w, nullptr);
}

int finish(bool refused) {
    const FrameHeader end{0, refused ? 0 : 1, 0};
    put(&end, sizeof end);
    return 0;
}

// `secret` is a file the test made in the user's own temp folder: the container has no access to that folder.
bool file_refused(const std::wstring& secret) {
    HANDLE f = CreateFileW(secret.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        CloseHandle(f);
        return false;
    }
    std::wstring dir = secret;
    dir.resize(dir.find_last_of(L'\\') + 1);
    WIN32_FIND_DATAW fd;
    HANDLE list = FindFirstFileW((dir + L"*").c_str(), &fd);
    if (list != INVALID_HANDLE_VALUE) {
        FindClose(list);
        return false;
    }
    HANDLE w =
        CreateFileW((dir + L"written_by_child.tmp").c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    if (w != INVALID_HANDLE_VALUE) {
        CloseHandle(w);
        return false;
    }
    return true;
}

// The test listens on 127.0.0.1:`port`; without the network capability the container must not get through.
bool network_refused(unsigned short port) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return true;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return true;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    // A blocked SYN is dropped silently, so the connect is not waited for longer than a loopback answer takes.
    u_long nonblocking = 1;
    ioctlsocket(s, FIONBIO, &nonblocking);
    bool connected = connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0;
    if (!connected && WSAGetLastError() == WSAEWOULDBLOCK) {
        fd_set writable;
        FD_ZERO(&writable);
        FD_SET(s, &writable);
        const timeval wait{1, 0};
        connected = select(0, nullptr, &writable, nullptr, &wait) > 0;
    }
    closesocket(s);
    return !connected;
}

bool process_refused() {
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    wchar_t cmd[] = L"C:\\Windows\\System32\\cmd.exe /c exit 0";
    if (CreateProcessW(nullptr, cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return false;
    }
    return true;
}

bool dynamic_code_refused() {
    void* p = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (p != nullptr) {
        VirtualFree(p, 0, MEM_RELEASE);
        return false;
    }
    return true;
}

// Commits memory in steps until the job's cap stops it; true when it stopped below `limit_bytes`.
bool memory_capped(size_t limit_bytes) {
    constexpr size_t kStep = 64U << 20;
    size_t got = 0;
    while (got <= limit_bytes) {
        void* p = VirtualAlloc(nullptr, kStep, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (p == nullptr) return true;
        std::memset(p, 1, kStep);
        got += kStep;
    }
    return false;
}

bool registry_refused() {
    HKEY k = nullptr;
    const LONG rc = RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\TonaAacChildProbe", 0, nullptr, 0, KEY_WRITE,
                                    nullptr, &k, nullptr);
    if (rc == ERROR_SUCCESS) {
        RegCloseKey(k);
        RegDeleteKeyW(HKEY_CURRENT_USER, L"Software\\TonaAacChildProbe");
        return false;
    }
    return true;
}

// Windows gives the container its own TEMP below Packages; the user's profile variables must not exist.
bool environment_clean() {
    wchar_t buf[MAX_PATH];
    if (GetEnvironmentVariableW(L"USERPROFILE", buf, 8) != 0 || GetEnvironmentVariableW(L"APPDATA", buf, 8) != 0)
        return false;
    const DWORD n = GetEnvironmentVariableW(L"TEMP", buf, MAX_PATH);
    return n == 0 || (n < MAX_PATH && std::wstring(buf, n).find(L"\\Packages\\") != std::wstring::npos);
}

// Strict handle checks end the process on a made-up handle value, so the query runs under an exception filter.
bool handle_is_live(HANDLE h) {
    __try {
        const DWORD type = GetFileType(h);
        if (type == FILE_TYPE_PIPE) return true;
        // The folder the process runs in and the console driver are open in every process; a data file is not.
        BY_HANDLE_FILE_INFORMATION info{};
        return type == FILE_TYPE_DISK && GetFileInformationByHandle(h, &info) &&
               (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Only the three handles of the list may be pipes or data files.
bool no_other_handles() {
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    for (uintptr_t v = 4; v < 4096; v += 4) {
        const auto h = reinterpret_cast<HANDLE>(v);
        if (h != in && h != out && h != err && handle_is_live(h)) return false;
    }
    return true;
}

// The window station and desktop the container was given (aac_win_desktop.h) carry no clipboard right, and the job's UI
// limits keep its global atoms and its view of other windows to itself: the clipboard must be refused, the atom lands
// in the job's own table (the test looks for it in its own), and no other program's window answers.
bool clipboard_refused() { return OpenClipboard(nullptr) == FALSE; }

bool atom_added() { return GlobalAddAtomW(kProbeAtom) != 0; }

bool other_windows_unreachable() {
    // The shell's window exists on every interactive desktop and is not on the one the helper runs on, or is not
    // visible to the container; either way the helper must not get a handle to a window of another program.
    HWND shell = FindWindowW(L"Shell_TrayWnd", nullptr);
    if (shell == nullptr) return true;
    return SendMessageTimeoutW(shell, WM_NULL, 0, 0, SMTO_ABORTIFHUNG, 200, nullptr) == 0;
}

bool in_confinement() {
    BOOL in_job = FALSE;
    HANDLE token = nullptr;
    DWORD ac = 0;
    DWORD n = 0;
    if (!IsProcessInJob(GetCurrentProcess(), nullptr, &in_job) || !in_job) return false;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    const BOOL ok = GetTokenInformation(token, TokenIsAppContainer, &ac, sizeof ac, &n);
    CloseHandle(token);
    return ok && ac != 0;
}

int stream_forever() {
    std::vector<int16_t> pcm(160, 1);
    const FrameHeader h{160, 1, 16000};
    for (;;) {
        put(&h, sizeof h);
        put(pcm.data(), pcm.size() * sizeof(int16_t));
    }
}

std::wstring wide(const char* a) {
    const int n = MultiByteToWideChar(CP_ACP, 0, a, -1, nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 1), L'\0');
    if (n > 0) MultiByteToWideChar(CP_ACP, 0, a, -1, w.data(), n);
    w.resize(w.size() - 1);  // the terminator
    return w;
}

// A helper that misbehaves in the way `m` names.
int hostile_answer(const std::string& m) {
    if (m == "hang") Sleep(INFINITE);
    if (m == "spin") {
        for (volatile uint64_t i = 0;; i = i + 1) {
        }
    }
    if (m == "die") ExitProcess(3);
    if (m == "dllfail") ExitProcess(0xC0000142);
    if (m == "dllmissing") ExitProcess(0xC0000135);
    if (m == "garbage") {
        const char junk[sizeof(FrameHeader)] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        put(junk, sizeof junk);
        Sleep(INFINITE);
    }
    if (m == "big" || m == "rate") {
        const FrameHeader h{m == "big" ? 4096 : 10, 1, m == "big" ? 16000 : 1};
        put(&h, sizeof h);
        std::vector<char> data(static_cast<size_t>(h.frames) * 2, 0);
        put(data.data(), data.size());
        return finish(true);
    }
    if (m == "linger") {
        finish(true);
        Sleep(INFINITE);
    }
    if (m == "stream") return stream_forever();
    return tona::audio::aac::kExitBadInput;
}

int run(const std::string& m, const char* arg) {
    const struct {
        const char* name;
        bool (*fn)();
    } probes[] = {{"probe_proc", process_refused},
                  {"probe_exec", dynamic_code_refused},
                  {"probe_reg", registry_refused},
                  {"probe_env", environment_clean},
                  {"probe_handles", no_other_handles},
                  {"probe_confined", in_confinement},
                  {"probe_clipboard", clipboard_refused},
                  {"probe_atoms", atom_added},
                  {"probe_windows", other_windows_unreachable}};
    if (m == "probe_file") return finish(file_refused(wide(arg)));
    if (m == "probe_net") return finish(network_refused(static_cast<unsigned short>(std::atoi(arg))));
    for (const auto& p : probes) {
        if (m == p.name) return finish(p.fn());
    }
    if (m == "probe_mem") return finish(memory_capped(tona::audio::aac::SandboxLimits{}.address_space_bytes));
    if (m == "closemissing") {  // closes its end, leaves a moment later with "library missing"
        CloseHandle(GetStdHandle(STD_OUTPUT_HANDLE));
        Sleep(50);
        return tona::audio::aac::kExitLibraryMissing;
    }
    if (m == "libmissing") return tona::audio::aac::kExitLibraryMissing;
    if (m == "cannot") return tona::audio::aac::kExitCannotIsolate;
    return hostile_answer(m);
}

}  // namespace

int main(int argc, char** argv) {
    return argc >= 2 ? run(argv[1], argc > 2 ? argv[2] : "") : tona::audio::aac::kExitBadInput;
}

#else
int main() { return 0; }
#endif
