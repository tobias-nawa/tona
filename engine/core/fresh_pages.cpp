// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/fresh_pages.h"

#include <algorithm>
#include <cmath>
#include <system_error>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tona::backend {

size_t fresh_block_bytes() {
    static const size_t v = [] {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return 64 * static_cast<size_t>(si.dwPageSize);
#else
        return 64 * static_cast<size_t>(::sysconf(_SC_PAGESIZE));
#endif
    }();
    return v;
}

std::atomic<size_t>& fresh_bytes_touched() {
    static std::atomic<size_t> n{0};
    return n;
}

// Gives every page of a fresh block its first write on several threads. One thread faults 1.6 GB in 0.24 s, eight in
// 0.09 s on a 32-thread PC; on a 122-thread machine one thread needs 1.7 s, 8 threads 0.41 s, 16 threads 0.33 s, 30
// threads 0.39 s and 61 threads 1.26 s: more faulting threads end in the lock of the address space and the memory rate.
// The count follows the knee of both machines, 1.5 times the square root of the hardware threads (8 and 16), and each
// thread gets at least 64 pages (research/measurements/2026-12-23-stash-fresh-pages.md). A copy into the block from one
// thread (a pageable cudaMemcpy: NVIDIA documents device to pageable copies as staged through the driver, returning
// when the copy has completed, https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html) otherwise pays all
// of it alone, 0.8 s for 555 MB under load. The pages stay zero: only the first write is moved. Never called for a
// block that is not fresh.
void touch_fresh_pages(uint8_t* p, size_t bytes) {
    const size_t page = fresh_block_bytes() / 64;
    const size_t cores = std::max(1u, std::thread::hardware_concurrency());
    const size_t knee = static_cast<size_t>(std::lround(1.5 * std::sqrt(static_cast<double>(cores))));
    const size_t n = std::max<size_t>(1, std::min(knee, bytes / fresh_block_bytes()));
    const size_t part = (bytes / n + page - 1) / page * page;
    const auto run = [=](size_t i) {
        const size_t end = std::min(bytes, (i + 1) * part);
        for (size_t at = i * part; at < end; at += page) *reinterpret_cast<volatile uint8_t*>(p + at) = 0;
    };
    std::vector<std::thread> team;
    size_t started = 1;
    try {
        for (; started < n; ++started) team.emplace_back(run, started);
    } catch (const std::system_error&) {  // no thread more: the caller touches the parts that have no thread
        for (size_t i = started; i < n; ++i) run(i);
    }
    run(0);
    for (std::thread& t : team) t.join();
    fresh_bytes_touched() += bytes;
}

void* alloc_fresh_pages(size_t bytes) {
#if defined(_WIN32)
    void* p = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) throw std::bad_alloc();
#else
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
#endif
    touch_fresh_pages(static_cast<uint8_t*>(p), bytes);
    return p;
}

void free_fresh_pages(void* p, size_t bytes) noexcept {
#if defined(_WIN32)
    (void)bytes;
    ::VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}

}  // namespace tona::backend
