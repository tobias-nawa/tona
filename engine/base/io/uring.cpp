// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "base/io/uring.h"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(leak_sanitizer)
#define TONA_HAS_LSAN 1
#endif
#endif
#if !defined(TONA_HAS_LSAN) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_LEAK__))
#define TONA_HAS_LSAN 1
#endif
#ifdef TONA_HAS_LSAN
#include <sanitizer/lsan_interface.h>
#endif

namespace tona {

namespace {
template <class T>
T load_acq(const unsigned* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
void store_rel(unsigned* p, unsigned v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
}  // namespace

DirectRows::DirectRows(const std::string& path, uint64_t base, uint32_t row_bytes, bool direct, unsigned depth)
    : base_(base), rb_(row_bytes), align_(direct ? 4096 : 1), depth_(depth) {  // btrfs: direct I/O in 4 KiB sectors
    slot_ = (((row_bytes + 4095) / 4096 + 1) * 4096);
    try {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
        if (fd_ < 0) throw std::runtime_error(std::format("{}: {}", path, std::strerror(errno)));
        if (!direct) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
        setup_rings(depth);
        buf_ = static_cast<uint8_t*>(std::aligned_alloc(4096, static_cast<size_t>(depth_) * slot_));
        if (!buf_) throw std::runtime_error("DirectRows: out of memory");
    } catch (...) {
        cleanup();
        throw;
    }
}

void DirectRows::setup_rings(unsigned depth) {
    io_uring_params p{};
    ring_ = static_cast<int>(syscall(__NR_io_uring_setup, depth, &p));
    if (ring_ < 0) throw std::runtime_error(std::format("io_uring_setup: {}", std::strerror(errno)));
    depth_ = p.sq_entries;
    sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) sq_sz_ = cq_sz_ = std::max(sq_sz_, cq_sz_);
    sq_ptr_ = mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_, IORING_OFF_SQ_RING);
    cq_ptr_ = single
                  ? sq_ptr_
                  : mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_, IORING_OFF_CQ_RING);
    sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ptr_ = mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_, IORING_OFF_SQES);
    if (sq_ptr_ == MAP_FAILED || cq_ptr_ == MAP_FAILED || sqes_ptr_ == MAP_FAILED)
        throw std::runtime_error("io_uring: mmap failed");
    auto* sq = static_cast<uint8_t*>(sq_ptr_);
    auto* cq = static_cast<uint8_t*>(cq_ptr_);
    sq_head_ = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
    sq_tail_ = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask_ = reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    cq_head_ = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail_ = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask_ = reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cqes_ = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
    sqes_ = static_cast<io_uring_sqe*>(sqes_ptr_);
}

void DirectRows::cleanup(bool free_buf) noexcept {
    // Unmap rings and close ring_ before freeing buf_ so the kernel stops all DMA into buf_ first.
    if (sqes_ptr_ && sqes_ptr_ != MAP_FAILED) munmap(sqes_ptr_, sqes_sz_);
    if (cq_ptr_ && cq_ptr_ != MAP_FAILED && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
    if (sq_ptr_ && sq_ptr_ != MAP_FAILED) munmap(sq_ptr_, sq_sz_);
    sqes_ptr_ = cq_ptr_ = sq_ptr_ = nullptr;
    if (ring_ >= 0) ::close(ring_);
    ring_ = -1;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    if (free_buf) {
        std::free(buf_);
    } else if (buf_) {
#ifdef TONA_HAS_LSAN
        __lsan_ignore_object(buf_);
#endif
    }
    buf_ = nullptr;
}

DirectRows::~DirectRows() { cleanup(); }

void DirectRows::evict() const {
    if (fd_ >= 0) posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
}

long DirectRows::enter_ring(unsigned to_submit, unsigned min_complete, unsigned flags) const {
    if (enter_fn_) return enter_fn_(ring_, to_submit, min_complete, flags);
    return syscall(__NR_io_uring_enter, ring_, to_submit, min_complete, flags, nullptr, 0);
}

namespace {

std::string format_cqe_error(int res) {
    return std::format("DirectRows: read failed ({})", res < 0 ? std::strerror(-res) : "short read");
}

void prep_read_sqe(io_uring_sqe& q, int fd, const uint8_t* dst, uint64_t off, uint32_t len, unsigned slot) {
    std::memset(&q, 0, sizeof q);
    q.opcode = IORING_OP_READ;
    q.fd = fd;
    q.addr = reinterpret_cast<uint64_t>(dst);
    q.len = len;
    q.off = off;
    q.user_data = slot;
}

void finish_cqe(const io_uring_cqe& c, const uint8_t* src, uint32_t skip, size_t rb, uint8_t* dst, std::string& err) {
    if (c.res < static_cast<int>(skip + rb)) {
        if (err.empty()) err = format_cqe_error(c.res);
    } else if (err.empty()) {
        std::memcpy(dst, src + skip, rb);
    }
}

struct ReadBatch {
    std::vector<unsigned> free_slots;
    std::vector<uint32_t> skip;
    std::vector<size_t> which;
    size_t next = 0;
    size_t done = 0;
    unsigned inflight = 0;
    std::string err;

    explicit ReadBatch(unsigned depth) : free_slots(depth), skip(depth), which(depth) {
        for (unsigned i = 0; i < depth; i++) free_slots[i] = depth - 1 - i;
    }
};

}  // namespace

void DirectRows::read(const int64_t* rows, size_t n, uint8_t* out) {
    std::lock_guard lk(mu_);
    if (ring_ < 0) throw std::runtime_error("DirectRows: io_uring closed after previous enter failure");
    if (n == 0) return;
    ReadBatch b(depth_);
    while (b.err.empty() ? (b.done < n) : (b.inflight > 0)) {
        unsigned tail = *sq_tail_;
        const unsigned mask = *sq_mask_;
        while (b.err.empty() && b.next < n && b.inflight < depth_) {
            const uint64_t off = base_ + static_cast<uint64_t>(rows[b.next]) * rb_;
            const uint64_t a = off / align_ * align_, e = (off + rb_ + align_ - 1) / align_ * align_;
            const unsigned s = b.free_slots.back();
            b.free_slots.pop_back();
            b.skip[s] = static_cast<uint32_t>(off - a), b.which[s] = b.next;
            prep_read_sqe(sqes_[tail & mask], fd_, buf_ + static_cast<size_t>(s) * slot_, a,
                          static_cast<uint32_t>(e - a), s);
            sq_array_[tail & mask] = tail & mask;
            tail++, b.inflight++, b.next++;
        }
        store_rel(sq_tail_, tail);
        // Submit every unconsumed SQE in the ring so EINTR or short submissions never stall with to_submit == 0.
        const unsigned to_submit = tail - load_acq<unsigned>(sq_head_);
        const long r = enter_ring(to_submit, 1, IORING_ENTER_GETEVENTS);
        const bool enter_failed = r < 0 && errno != EINTR;
        if (enter_failed && b.err.empty()) b.err = std::format("io_uring_enter: {}", std::strerror(errno));
        unsigned head = *cq_head_;
        const unsigned ctail = load_acq<unsigned>(cq_tail_), cmask = *cq_mask_;
        for (; head != ctail; head++) {
            const io_uring_cqe& c = cqes_[head & cmask];
            const unsigned s = static_cast<unsigned>(c.user_data);
            finish_cqe(c, buf_ + static_cast<size_t>(s) * slot_, b.skip[s], rb_, out + b.which[s] * rb_, b.err);
            b.free_slots.push_back(s);
            b.inflight--, b.done++;
        }
        store_rel(cq_head_, head);
        if (enter_failed) {
            if (b.inflight > 0) {
                // Intentionally leak buf_ on fatal ring poison: Linux ::close(ring_) schedules async io_ring_exit_work
                // without waiting for in-flight io-wq buffered reads, so freeing buf_ could cause heap UAF.
                cleanup(/*free_buf=*/false);
            }
            break;
        }
    }
    if (!b.err.empty()) throw std::runtime_error(b.err);
}

}  // namespace tona
