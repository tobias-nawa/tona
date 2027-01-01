// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Background loader for layered prefill when some experts are not pinned in RAM: overlaps parallel GGUF reads into a
// cacheable non-coherent pinned bounce buffer and async H2D copies into lbuf[l & 1] with GPU compute on the previous
// layer. Included only by prefill_moe_run.cpp.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/runtime/mega_util.h"
#include "backends/hip/runtime/pin/expert_parts.h"

namespace tona::gpu {

struct PrefillRun::LayerLoader {
    Mega& M;
    const std::vector<uint8_t*>* lbuf;
    size_t max_sb;
    int half;
    uint8_t* bounce = nullptr;
    hipEvent_t ev_stg[2]{nullptr, nullptr};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<uint32_t> q;
    std::vector<bool> ready;
    std::exception_ptr err;
    bool stop = false;
    std::thread worker;

    LayerLoader(Mega& m, const std::vector<uint8_t*>* lb, size_t msb)
        : M(m), lbuf(lb), max_sb(msb), ready(m.h_.n_layer, false) {
        int max_ne = 1;
        for (const LayerCache& LC : M.cache_) max_ne = std::max(max_ne, LC.n_used);
        const size_t stg_slots = M.staging_slots_ ? M.staging_slots_ : mega_staging_slots(max_ne, MEGA_BMAX, MEGA_UMAX);
        half = std::max(1, (int)(stg_slots / 2));
        // Non-coherent pinned bounce buffer: CPU pread writes at full cached RAM speed instead of uncached coherent
        // staging_ writes, while hipMemcpyAsync DMAs it over PCIe into lbuf[l & 1].
        if (hipHostMalloc(reinterpret_cast<void**>(&bounce), 2 * (size_t)half * max_sb, hipHostMallocNonCoherent) !=
            hipSuccess)
            bounce = nullptr;
        for (hipEvent_t& ev : ev_stg) HIPCHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
        worker = std::thread([this] { loop(); });
    }

    ~LayerLoader() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        for (hipEvent_t ev : ev_stg)
            if (ev) (void)hipEventDestroy(ev);
        if (bounce) (void)hipHostFree(bounce);
    }

    void enqueue_layer(uint32_t l, std::vector<const uint8_t*>& out_res) {
        const int b = (int)(l & 1);
        const LayerCache& LC = M.cache_[l];
        const size_t sb = LC.slot_bytes;
        const int E = (int)M.experts_.experts(l);
        for (int e = 0; e < E; e++) {
            auto it = LC.where.find(e);
            out_res[e] = it != LC.where.end() ? LC.slots + (size_t)it->second.first * sb : lbuf[b][e];
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(l);
        }
        cv.notify_one();
    }

    void wait(uint32_t l) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return ready[l] || err; });
        if (err) std::rethrow_exception(std::exchange(err, nullptr));
    }

    // Stop the worker cleanly before returning borrowed slots, rethrowing any I/O error the worker recorded.
    void stop_and_check() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (err) std::rethrow_exception(std::exchange(err, nullptr));
    }

private:
    void copy_pinned_and_collect(uint32_t l, int b, std::vector<int>& unpin) {
        const LayerCache& LC = M.cache_[l];
        const size_t sb = LC.slot_bytes;
        const int E = (int)M.experts_.experts(l);
        for (int e = 0; e < E;) {
            if (LC.where.contains(e)) {
                e++;
                continue;
            }
            if (M.pin_[l].idx[e] < 0) {
                unpin.push_back(e++);
                continue;
            }
            int r = 1;
            while (sb == max_sb && e + r < E && !LC.where.contains(e + r) && M.pin_[l].idx[e + r] >= 0 &&
                   M.pin_[l].idx[e + r] == M.pin_[l].idx[e] + r && lbuf[b][e + r] == lbuf[b][e] + (size_t)r * sb)
                r++;
            HIPCHECK(hipMemcpyAsync(lbuf[b][e], M.pin_[l].host + (size_t)M.pin_[l].idx[e] * sb, (size_t)r * sb,
                                    hipMemcpyHostToDevice, M.pf_cs_));
            e += r;
        }
    }

    void read_batch_parallel(const ExpertParts& P, size_t sb, const std::vector<int>& unpin, size_t i0, int m,
                             uint8_t* stg) {
        const int nt = std::min(12, m);
        std::atomic<int> next{0};
        std::mutex emu;
        std::exception_ptr rerr;
        auto fn = [&] {
            try {
                for (int s = next.fetch_add(1); s < m; s = next.fetch_add(1))
                    for (int k = 0; k < P.n; k++) {
                        const size_t per = P.t[k]->bytes / P.t[k]->dims[2];
                        M.m_.gguf().read(*P.t[k], (size_t)unpin[i0 + s] * per, stg + (size_t)s * sb + P.off[k], per);
                    }
            } catch (...) {
                std::lock_guard<std::mutex> lk(emu);
                if (!rerr) rerr = std::current_exception();
            }
        };
        std::vector<std::thread> ts;
        ts.reserve((size_t)(nt - 1));
        for (int t = 1; t < nt; t++) ts.emplace_back(fn);
        fn();
        for (std::thread& th : ts) th.join();
        if (rerr) std::rethrow_exception(rerr);
    }

    void stream_unpinned(uint32_t l, int b, const std::vector<int>& unpin) {
        const LayerCache& LC = M.cache_[l];
        const size_t sb = LC.slot_bytes;
        const ExpertParts P = expert_parts(M.moe_.moe_weights(l), LC);
        uint8_t* base = bounce ? bounce : M.staging_;
        for (size_t i0 = 0; i0 < unpin.size(); i0 += (size_t)half) {
            const int h = (int)((i0 / (size_t)half) & 1);
            if (i0 >= 2 * (size_t)half) HIPCHECK(hipEventSynchronize(ev_stg[h]));
            const int m = (int)std::min<size_t>((size_t)half, unpin.size() - i0);
            uint8_t* stg = base + (size_t)h * half * sb;
            read_batch_parallel(P, sb, unpin, i0, m, stg);
            for (int s = 0; s < m; s++)
                HIPCHECK(
                    hipMemcpyAsync(lbuf[b][unpin[i0 + s]], stg + (size_t)s * sb, sb, hipMemcpyHostToDevice, M.pf_cs_));
            HIPCHECK(hipEventRecord(ev_stg[h], M.pf_cs_));
        }
    }

    void load_one(uint32_t l) {
        const int b = (int)(l & 1);
        HIPCHECK(hipEventSynchronize(M.pf_lev_[b]));
        std::vector<int> unpin;
        copy_pinned_and_collect(l, b, unpin);
        if (!unpin.empty()) stream_unpinned(l, b, unpin);
        HIPCHECK(hipEventRecord(M.pf_lev_[2 + b], M.pf_cs_));
        {
            std::lock_guard<std::mutex> lk(mu);
            ready[l] = true;
        }
        cv.notify_all();
        if (!unpin.empty()) {
            HIPCHECK(hipEventSynchronize(ev_stg[0]));
            if (unpin.size() > (size_t)half) HIPCHECK(hipEventSynchronize(ev_stg[1]));
        }
    }

    void loop() {
        for (;;) {
            uint32_t l = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop) return;
                l = q.front();
                q.pop_front();
            }
            try {
                load_one(l);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                err = std::current_exception();
                cv.notify_all();
                return;
            }
        }
    }
};

}  // namespace tona::gpu
