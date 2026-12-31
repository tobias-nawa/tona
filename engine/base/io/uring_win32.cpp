// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows stand-in for io/uring.cpp behind the same interface (DirectRows): overlapped ReadFile with a window of
// requests in flight, as the ring keeps on Linux. One request at a time took the disk latency per row (2 ms on a
// cloud disk, 70 s for the per-layer embedding rows of a 4K prompt of Qwen4 when the table is not in the cache,
// research/measurements/2026-12-22-windows-v710-prefill.md). The ring fields of io/uring.h stay unused here
// (sq_ptr_ holds the Win32 HANDLE), so the header remains the Linux one unchanged.
#include <windows.h>

#include <algorithm>
#include <format>
#include <stdexcept>
#include <vector>

#include "base/io/uring.h"

namespace tona {

DirectRows::DirectRows(const std::string& path, uint64_t base, uint32_t row_bytes, bool direct, unsigned depth)
    : base_(base), rb_(row_bytes), slot_(row_bytes), align_(1), depth_(depth) {
    (void)direct;  // FILE_FLAG_NO_BUFFERING requires sector-aligned offsets and row sizes
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        throw std::runtime_error(std::format("{}: CreateFileA failed (error {})", path, GetLastError()));
    sq_ptr_ = h;
}

DirectRows::~DirectRows() {
    if (sq_ptr_) CloseHandle(static_cast<HANDLE>(sq_ptr_));
}

// Windows offers no unprivileged way to drop one file's pages from the standby cache
void DirectRows::evict() const {}

namespace {
// Requests in flight: enough to hide the latency of a cloud disk, few enough for the event objects
constexpr size_t kWindow = 64;

struct Pending {
    OVERLAPPED ov{};
    ~Pending() {
        if (ov.hEvent) CloseHandle(ov.hEvent);
    }
};

void wait_row(HANDLE h, Pending& p, uint32_t rb) {
    DWORD got = 0;
    if (!GetOverlappedResult(h, &p.ov, &got, TRUE) || got != rb)
        throw std::runtime_error(
            std::format("DirectRows: ReadFile failed (error {}, {} of {} bytes)", GetLastError(), got, rb));
}

struct Rows {
    uint64_t base;
    uint32_t rb;
    const int64_t* rows;
    size_t n;
    uint8_t* out;
};

void issue_all(HANDLE h, std::vector<Pending>& pend, const Rows& r, size_t& waited, size_t& issued) {
    const size_t n = r.n;
    const size_t win = pend.size();
    for (size_t i = 0; i < n; i++) {
        if (i - waited == win) wait_row(h, pend[waited++ % win], r.rb);
        Pending& p = pend[i % win];
        const uint64_t pos = r.base + static_cast<uint64_t>(r.rows[i]) * r.rb;
        HANDLE ev = p.ov.hEvent;
        p.ov = OVERLAPPED{};
        p.ov.hEvent = ev;
        p.ov.Offset = static_cast<DWORD>(pos & 0xffffffffu);
        p.ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ResetEvent(ev);
        if (!ReadFile(h, r.out + i * r.rb, r.rb, nullptr, &p.ov) && GetLastError() != ERROR_IO_PENDING)
            throw std::runtime_error(std::format("DirectRows: ReadFile failed (error {})", GetLastError()));
        issued = i + 1;
    }
    while (waited < n) wait_row(h, pend[waited++ % win], r.rb);
}
}  // namespace

void DirectRows::read(const int64_t* rows, size_t n, uint8_t* out) {
    std::lock_guard lk(mu_);
    HANDLE h = static_cast<HANDLE>(sq_ptr_);
    const size_t win = std::min<size_t>(kWindow, std::max<size_t>(1, depth_));
    std::vector<Pending> pend(win);
    for (Pending& p : pend) {
        p.ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        // without an event GetOverlappedResult waits on the file handle and can return for another request
        if (!p.ov.hEvent)
            throw std::runtime_error(std::format("DirectRows: CreateEvent failed (error {})", GetLastError()));
    }
    size_t waited = 0;
    size_t issued = 0;
    try {
        issue_all(h, pend, Rows{base_, rb_, rows, n, out}, waited, issued);
    } catch (...) {
        // only the requests of this call: another thread may read through the same handle
        for (size_t k = waited; k < issued; k++) CancelIoEx(h, &pend[k % win].ov);
        for (; waited < issued; waited++) {
            DWORD got = 0;
            GetOverlappedResult(h, &pend[waited % win].ov, &got, TRUE);
        }
        throw;
    }
}

}  // namespace tona
