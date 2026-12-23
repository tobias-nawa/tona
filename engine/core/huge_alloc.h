// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Memory for the big host buffers of a stash (HostSnap::kv, state, pool). Fresh pages from the system are zero already,
// so the second zero fill of std::vector is waste, and the kernel's fault and zero fill per 4 KiB page is the larger
// cost: 1.1 s for 1.66 GB (CUDA, 48 pieces) against 0.18 s for the PCIe copy; the same bytes in huge pages from mmap
// with MADV_HUGEPAGE took 0.37 s in total. A request that waits for a stash pays that time. The huge page hint is
// used only where the kernel does not stall for it (huge_pages_without_stall). Blocks of at least one huge page (or 64
// pages without) come straight from the system: mmap on Linux and macOS (with MADV_HUGEPAGE where it does not stall),
// VirtualAlloc on Windows. They go back to the system on deallocate and are never reused inside the process, so what
// a buffer holds before it is written is zero and never the bytes of an older chat. Smaller blocks come from the plain
// allocator. The memory is not initialized by the container, like DefaultInitAllocator: a HostSnap is complete or empty
// (backend_types.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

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

// Does the kernel hand out a huge page without a stall? With defrag "madvise" (the usual default) a region marked
// MADV_HUGEPAGE makes every fault compact memory directly: 1.6 GB took 0.7 to 0.9 s against 0.25 s for plain pages on
// the development PC (work/tmp/mb/alloc_bench.cpp). "never" and "defer" fall back to small pages instead of waiting.
inline bool huge_pages_without_stall() {
#if defined(__linux__)
    static const bool v = [] {
        char mode[96] = {};
        if (FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r")) {
            if (!std::fgets(mode, sizeof mode, f)) mode[0] = 0;
            std::fclose(f);
        }
        return std::strstr(mode, "[never]") || std::strstr(mode, "[defer]");
    }();
    return v;
#else
    return false;
#endif
}

// The size from which a block comes straight from the system, and its alignment: the transparent huge page of this
// system when it is used (Linux, read from sysfs), else 64 pages of the system (the size from which a fresh mapping
// pays; macOS and Windows hand out whole pages).
inline size_t system_block_bytes() {
    static const size_t v = [] {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return 16 * static_cast<size_t>(si.dwAllocationGranularity);
#else
        const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        size_t n = pg;
#if defined(__linux__)
        if (huge_pages_without_stall()) {
            if (FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r")) {
                unsigned long long x = 0;
                if (std::fscanf(f, "%llu", &x) == 1 && x > pg && (x & (x - 1)) == 0) n = static_cast<size_t>(x);
                std::fclose(f);
            }
        }
#endif
        return n > pg ? n : 64 * pg;
#endif
    }();
    return v;
}

// Wraps the allocator `Base`. Stateless, so all instances are equal. allocate and deallocate decide by `n` alone, so a
// block always goes back where it came from.
template <class T, class Base>
struct HugeAllocator : Base {
    template <class U>
    struct rebind {
        using other = HugeAllocator<U, typename std::allocator_traits<Base>::template rebind_alloc<U>>;
    };
    using Base::Base;

    T* allocate(size_t n) {
        const size_t unit = system_block_bytes(), bytes = n * sizeof(T);
        if (bytes < unit) return Base::allocate(n);
        const size_t len = (bytes + unit - 1) & ~(unit - 1);
#if defined(_WIN32)
        void* p = ::VirtualAlloc(nullptr, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
#else
        void* raw = ::mmap(nullptr, len + unit, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) throw std::bad_alloc();
        const uintptr_t lo = reinterpret_cast<uintptr_t>(raw), a = (lo + unit - 1) & ~(unit - 1), hi = lo + len + unit;
        if (a > lo) ::munmap(raw, a - lo);
        if (hi > a + len) ::munmap(reinterpret_cast<void*>(a + len), hi - (a + len));
#if defined(__linux__)
        if (huge_pages_without_stall()) ::madvise(reinterpret_cast<void*>(a), len, MADV_HUGEPAGE);
#endif
        return reinterpret_cast<T*>(a);
#endif
    }

    void deallocate(T* p, size_t n) {
        const size_t unit = system_block_bytes(), bytes = n * sizeof(T);
        if (bytes < unit) return Base::deallocate(p, n);
#if defined(_WIN32)
        ::VirtualFree(p, 0, MEM_RELEASE);
#else
        ::munmap(p, (bytes + unit - 1) & ~(unit - 1));
#endif
    }
};

template <class T, class B, class U, class C>
bool operator==(const HugeAllocator<T, B>&, const HugeAllocator<U, C>&) {
    return true;
}

}  // namespace tona::backend
