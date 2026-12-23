// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Memory for the big host buffers of a stash (HostSnap::kv, state, pool): blocks of 64 pages or more come straight from
// the system (mmap on Linux and macOS, VirtualAlloc on Windows), not from the process heap. Fresh pages are zero, so
// the container needs no second fill; a block goes back to the system on deallocate and is never reused inside the
// process, so a buffer holds zeros or its own bytes and never those of an older chat. Smaller blocks come from the
// plain allocator. The memory is not initialized by the container, like DefaultInitAllocator: a HostSnap is complete or
// empty (backend_types.h).
// Not done, measured: MADV_HUGEPAGE. With THP defrag "madvise" (the default on the development PC and the rented
// machine) every fault of such a region compacts memory: 1.6 GB took 0.7 to 0.9 s against 0.25 s for plain pages
// (research/measurements/2026-12-23-stash-fresh-pages.md).
#pragma once

#include <cstddef>
#include <cstdint>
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

// The size from which a block comes straight from the system: 64 pages, where a fresh mapping starts to pay
inline size_t fresh_block_bytes() {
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

// Wraps the allocator `Base`. Stateless, so all instances are equal. allocate and deallocate decide by `n` alone, so a
// block always goes back where it came from.
template <class T, class Base>
struct FreshPagesAllocator : Base {
    template <class U>
    struct rebind {
        using other = FreshPagesAllocator<U, typename std::allocator_traits<Base>::template rebind_alloc<U>>;
    };
    using Base::Base;

    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes < fresh_block_bytes()) return Base::allocate(n);
#if defined(_WIN32)
        void* p = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
#else
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
#endif
        return static_cast<T*>(p);
    }

    void deallocate(T* p, size_t n) {
        if (n * sizeof(T) < fresh_block_bytes()) return Base::deallocate(p, n);
#if defined(_WIN32)
        ::VirtualFree(p, 0, MEM_RELEASE);
#else
        ::munmap(p, n * sizeof(T));
#endif
    }
};

template <class T, class B, class U, class C>
bool operator==(const FreshPagesAllocator<T, B>&, const FreshPagesAllocator<U, C>&) {
    return true;
}

}  // namespace tona::backend
