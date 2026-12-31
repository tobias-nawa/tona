// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The driver calls of the pool of device memory pages (page_pool.h).
#include "backends/cuda/vmm/page_pool.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>

namespace tona::cuda {
namespace {

using tona::backend::PageOp;

// The driver functions of virtual memory management, found by name through the runtime (no libcuda link)
struct Driver {
    CUresult (*get_attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*free_address)(CUdeviceptr, size_t) = nullptr;
    CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F>
bool entry(const char* name, F& fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion(name, &p, CUDA_VERSION, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
        return false;
    fn = reinterpret_cast<F>(p);
    return fn != nullptr;
}

const Driver& driver() {
    static const Driver d = [] {
        Driver x;
        x.ok = entry("cuDeviceGetAttribute", x.get_attribute) &&
               entry("cuMemGetAllocationGranularity", x.granularity) && entry("cuMemCreate", x.create) &&
               entry("cuMemRelease", x.release) && entry("cuMemAddressReserve", x.reserve) &&
               entry("cuMemAddressFree", x.free_address) && entry("cuMemMap", x.map) && entry("cuMemUnmap", x.unmap) &&
               entry("cuMemSetAccess", x.set_access);
        return x;
    }();
    return d;
}

CUmemAllocationProp prop_of(int device) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = device;
    return p;
}

}  // namespace

bool CudaPagePool::supported(int device) {
    const Driver& d = driver();
    int v = 0;
    return d.ok &&
           d.get_attribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device) == CUDA_SUCCESS &&
           v != 0;
}

size_t CudaPagePool::granule_of(int device) {
    size_t g = 0;
    if (!supported(device)) return 0;
    const CUmemAllocationProp prop = prop_of(device);
    return driver().granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS ? g : 0;
}

bool CudaPagePool::init(int device, int pages) {
    if (books_ != nullptr || pages < 0 || !supported(device)) return false;
    const Driver& d = driver();
    device_ = device;
    const CUmemAllocationProp prop = prop_of(device);
    if (d.granularity(&granule_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || granule_ == 0)
        return false;
    for (int i = 0; i < pages; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (d.create(&h, granule_, &prop, 0) != CUDA_SUCCESS) {
            release_all();
            return false;
        }
        handles_.push_back(h);
    }
    books_ = new tona::backend::PagePool(pages);
    return true;
}

int CudaPagePool::add_range(int max_pages) {
    if (books_ == nullptr || faulted_ || max_pages <= 0) return -1;
    CUdeviceptr base = 0;
    if (driver().reserve(&base, static_cast<size_t>(max_pages) * granule_, granule_, 0, 0) != CUDA_SUCCESS) return -1;
    bases_.push_back(base);
    max_pages_.push_back(max_pages);
    return books_->add_range(max_pages);
}

bool CudaPagePool::map_one(const PageOp& op) {
    const Driver& d = driver();
    const CUdeviceptr at = bases_[static_cast<size_t>(op.range)] + static_cast<size_t>(op.index) * granule_;
    if (d.map(at, granule_, 0, handles_[static_cast<size_t>(op.handle)], 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = device_;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (d.set_access(at, granule_, &acc, 1) == CUDA_SUCCESS) return true;
    const CUresult unmap_err = d.unmap(at, granule_);
    if (unmap_err != CUDA_SUCCESS) {
        std::fprintf(stderr, "CUDA VMM page pool: rollback unmap failed (CUresult %d) at range %d index %d\n",
                     static_cast<int>(unmap_err), op.range, op.index);
    }
    return false;
}

bool CudaPagePool::unmap_one(const PageOp& op) {
    const CUdeviceptr at = bases_[static_cast<size_t>(op.range)] + static_cast<size_t>(op.index) * granule_;
    return driver().unmap(at, granule_) == CUDA_SUCCESS;
}

bool CudaPagePool::apply(const std::vector<PageOp>& ops, size_t& done) {
    for (done = 0; done < ops.size(); ++done) {
        const PageOp& op = ops[done];
        if (!(op.kind == PageOp::Map ? map_one(op) : unmap_one(op))) return false;
    }
    return true;
}

bool CudaPagePool::run(const std::vector<PageOp>& ops) {
    if (faulted_) {
        std::fprintf(stderr, "CUDA VMM page pool: refusing operation on faulted pool\n");
        return false;
    }
    if (books_ == nullptr) return false;
    size_t done = 0;
    if (apply(ops, done)) {
        books_->commit();
        return true;
    }
    std::vector<PageOp> undo;
    books_->rollback(done, undo);
    size_t undone = 0;
    if (!apply(undo, undone)) {
        // Unrolling failed: driver mappings may diverge from books_, so refuse every later move on this pool
        faulted_ = true;
        std::fprintf(stderr, "CUDA VMM page pool: rollback failed at op %zu of %zu; marking pool faulted\n", undone,
                     undo.size());
    }
    return false;
}

void CudaPagePool::release_all() {
    const Driver& d = driver();
    if (books_ != nullptr) {
        for (int r = 0; r < static_cast<int>(bases_.size()); ++r)
            for (int i = books_->mapped(r) - 1; i >= 0; --i)
                d.unmap(bases_[static_cast<size_t>(r)] + static_cast<size_t>(i) * granule_, granule_);
    }
    for (size_t r = 0; r < bases_.size(); ++r) d.free_address(bases_[r], static_cast<size_t>(max_pages_[r]) * granule_);
    for (const auto h : handles_) d.release(h);
    bases_.clear(), max_pages_.clear(), handles_.clear();
    delete books_;
    books_ = nullptr;
    granule_ = 0;
}

void CudaPagePool::reset() {
    release_all();
    faulted_ = false;
}

CudaPagePool::~CudaPagePool() { release_all(); }

}  // namespace tona::cuda
