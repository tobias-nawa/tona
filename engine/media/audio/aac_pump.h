// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The two ends of the helper pipe protocol (aac_proto.h) that do not depend on the platform: the server-side input
// queue (config, then access units, then the end marker) and the validating reader of the helper's records. The
// platform files (aac_isolate.cpp, aac_isolate_win.cpp) only move bytes.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "media/audio/aac_isolate.h"
#include "media/audio/aac_proto.h"
#include "media/audio/wav.h"

namespace tona::audio::isolate {

namespace aac = tona::audio::aac;

constexpr size_t kInputChunk = 256U << 10;

// Input side: the config, then units, as long as there is room in one chunk.
class Feeder {
public:
    explicit Feeder(const Job& job) : job_(job) {
        put32(static_cast<uint32_t>(job.asc.size()));
        buf_ += job.asc;
    }
    bool pending() const { return pos_ < buf_.size(); }
    const char* data() const { return buf_.data() + pos_; }
    size_t size() const { return buf_.size() - pos_; }
    void consumed(size_t n) { pos_ += n; }
    // Refills the buffer when it is empty; false once the end marker is queued and sent.
    void refill() {
        if (pending() || done_) return;
        buf_.clear();
        pos_ = 0;
        std::string unit;
        while (buf_.size() < kInputChunk) {
            if (!job_.next_unit(unit)) {
                put32(aac::kEndOfUnits);
                done_ = true;
                return;
            }
            put32(static_cast<uint32_t>(unit.size()));
            buf_ += unit;
        }
    }

private:
    void put32(uint32_t v) { buf_.append(reinterpret_cast<const char*>(&v), sizeof v); }
    const Job& job_;
    std::string buf_;
    size_t pos_ = 0;
    bool done_ = false;
};

// Output side: validates records and passes them on.
class Reader {
public:
    explicit Reader(const Emit& emit) : emit_(emit) {}
    void add(const char* p, size_t n) { buf_.append(p, n); }
    // Handles every complete record; returns Ok while more is expected.
    enum class State { More, Finished, Damaged, Stopped };
    State parse(bool& status_ok) {
        for (;;) {
            if (buf_.size() < sizeof(aac::FrameHeader)) return State::More;
            aac::FrameHeader h{};
            std::memcpy(&h, buf_.data(), sizeof h);
            if (h.frames == 0) {
                status_ok = h.channels == 0;
                return State::Finished;
            }
            // The helper is untrusted once it has seen hostile audio: every number is checked here again.
            if (h.frames < 0 || h.frames > aac::kMaxRecordFrames || h.channels < 1 ||
                h.channels > aac::kMaxRecordChannels || h.rate < kMinSampleRate || h.rate > kMaxSampleRate) {
                return State::Damaged;
            }
            const size_t bytes = static_cast<size_t>(h.frames) * static_cast<size_t>(h.channels) * sizeof(int16_t);
            if (buf_.size() < sizeof h + bytes) return State::More;
            std::vector<int16_t> pcm(bytes / sizeof(int16_t));
            std::memcpy(pcm.data(), buf_.data() + sizeof h, bytes);
            buf_.erase(0, sizeof h + bytes);
            if (!emit_(pcm.data(), h.frames, h.channels, h.rate)) return State::Stopped;
        }
    }

private:
    const Emit& emit_;
    std::string buf_;
};

}  // namespace tona::audio::isolate
