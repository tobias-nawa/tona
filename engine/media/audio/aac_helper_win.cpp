// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC helper on Windows: reads access units from stdin, decodes them with the Media Foundation AAC transform, and
// writes the records of aac_proto.h to stdout. The server starts it inside an AppContainer and a job object
// (aac_isolate_win.cpp); the helper refuses to run outside them, so a helper that was started without its protections
// decodes nothing.
#ifdef _WIN32

#include <cstring>
#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "media/audio/aac_helper.h"
#include "media/audio/aac_mf.h"
#include "media/audio/aac_proto.h"

namespace tona::audio::aac {

namespace {

bool read_all(void* p, size_t n) {
    auto* b = static_cast<char*>(p);
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    while (n > 0) {
        DWORD got = 0;
        if (!ReadFile(in, b, static_cast<DWORD>(n), &got, nullptr) || got == 0) return false;
        b += got;
        n -= got;
    }
    return true;
}

bool write_all(const void* p, size_t n) {
    const auto* b = static_cast<const char*>(p);
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    while (n > 0) {
        DWORD put = 0;
        if (!WriteFile(out, b, static_cast<DWORD>(n), &put, nullptr) || put == 0) return false;
        b += put;
        n -= put;
    }
    return true;
}

bool read_asc(std::string& asc) {
    uint32_t n = 0;
    if (!read_all(&n, sizeof n) || n == 0 || n > kMaxAscBytes) return false;
    asc.resize(n);
    return read_all(asc.data(), n);
}

bool next_unit(std::string& unit) {
    uint32_t n = 0;
    if (!read_all(&n, sizeof n) || n == kEndOfUnits) return false;
    if (n > kMaxUnitBytes) ExitProcess(kExitBadInput);
    unit.resize(n);
    if (n > 0 && !read_all(unit.data(), n)) ExitProcess(kExitBadInput);
    return true;
}

bool emit_block(const int16_t* pcm, int frames, int channels, int rate) {
    const FrameHeader h{frames, channels, rate};
    return write_all(&h, sizeof h) &&
           write_all(pcm, static_cast<size_t>(frames) * static_cast<size_t>(channels) * sizeof(int16_t));
}

// True when this process runs in a job object and its token is an AppContainer token: the two protections the server
// sets before the first instruction runs.
bool confined() {
    BOOL in_job = FALSE;
    if (!IsProcessInJob(GetCurrentProcess(), nullptr, &in_job) || !in_job) return false;
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    DWORD is_ac = 0;
    DWORD got = 0;
    const BOOL ok = GetTokenInformation(token, TokenIsAppContainer, &is_ac, sizeof is_ac, &got);
    CloseHandle(token);
    return ok && is_ac != 0;
}

}  // namespace

bool apply_process_limits(const SandboxLimits&) { return confined(); }
bool install_syscall_filter() { return true; }

int aac_helper_main(int argc, char** argv, bool) {
    bool probe = false;
    for (int i = 2; i < argc; i++) {
        if (std::strcmp(argv[i], "--probe") != 0) return kExitBadInput;
        probe = true;
    }
    if (!confined()) return kExitCannotIsolate;
    if (!mf_aac_available()) return kExitLibraryMissing;
    if (probe) {  // a positive answer: the transform exists and the protections are on
        const FrameHeader end{0, 0, 0};
        return write_all(&end, sizeof end) ? kExitOk : kExitBadInput;
    }
    std::string asc;
    if (!read_asc(asc)) return kExitBadInput;
    const Loop r = run_mf_decoder(asc, next_unit, emit_block);
    const FrameHeader end{0, r == Loop::Ok ? 0 : 1, 0};
    return write_all(&end, sizeof end) ? kExitOk : kExitBadInput;
}

}  // namespace tona::audio::aac

#endif
