// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The card as the engine that owns it shows it to the page reader. The reader never holds device memory between two
// requests of a chat: it gets a range the engine lends between passes, builds its parts in it, and drops them when the
// engine takes the range back for a chat. A page that has moved to the CPU path stays there until its end, so one page
// never switches back and forth.
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <stdexcept>

#include "models/mineru/gpu_reader.h"

namespace tona::mineru {

// A running batch lost the card to a chat; the request is read again on the CPU path (not a failure of the card)
struct GpuYielded : std::runtime_error {
    GpuYielded() : std::runtime_error("the card went back to a chat") {}
};

// What fn sees on the thread that owns the card
class CardCtx {
public:
    virtual ~CardCtx() = default;
    // `bytes` of device memory for the reader's parts. base set: a range lent by the engine. base null and bytes > 0:
    // nothing is lent and the reader allocates for itself within the reserve. bytes == 0: refused.
    virtual GpuArena lend(size_t bytes) = 0;
    // The most `lend` can give now (0: none, or not known), for the log line of a refusal
    virtual size_t lendable() const { return 0; }
    // Turns true when a chat wants the card: a long call (the image tower) stops between its layers. Null: none.
    virtual const std::atomic<bool>* yield_flag() const { return nullptr; }
};

// A chat model is loading on the card the reader borrows from: `remaining_ms` is the time left when it is known, else <
// 0
struct HostLoad {
    bool loading = false;
    double remaining_ms = -1;
};

class GpuHost {
public:
    virtual ~GpuHost() = default;
    // Runs fn on the thread that owns the card. false: the card is not free (a chat runs or waits) and fn did not run.
    virtual bool run(const std::function<void(CardCtx&)>& fn) = 0;
    // `drop` runs on the card's thread before the owner takes the lent range back: it destroys what was built in it
    virtual void on_take_back(std::function<void()> drop) = 0;
    // Blocks up to `max` until the card is free; true: it is
    virtual bool wait_free(std::chrono::milliseconds max) = 0;
    // A chat model is loading: the card has no engine yet and the memory is about to be taken
    virtual HostLoad load_state() { return {}; }
    // Blocks up to `max` until no load runs (or the request stopped); true: none does
    virtual bool wait_loaded(std::chrono::milliseconds) { return true; }
    // The time the last return of the lent range took (0: not measured), for the decision to ask for the card again
    virtual double return_ms() const { return 0; }
};

// What a range holds: where the tower weights sit and how many sequences the text cache is sized for
struct ReaderShape {
    GpuPlacement placement = GpuPlacement::Resident;
    int seqs = 1;
};
// Builds the parts in a range of the given shape, and tells how many bytes that range must have
using PartsMaker = std::function<GpuParts(const GpuArena&, const ReaderShape&)>;
using BytesFor = std::function<size_t(const ReaderShape&)>;

// The engine for a reader whose parts live in memory lent by `host`: they are built on first use and rebuilt after the
// host took the range back. Every call that finds the card busy moves the page to the CPU path; begin_page() clears
// that. `need` gives the bytes of both placements.
// What a leased reader needs besides the host: how to build the parts and what they cost, the sequences planned, and
// the vocabulary (the CPU engine reports none)
struct LeasedPlan {
    PartsMaker make;
    BytesFor bytes;
    int max_seqs = 1;
    size_t n_vocab = 0;
};
std::unique_ptr<Engine> make_leased_engine(std::unique_ptr<Engine> cpu, std::shared_ptr<GpuHost> host, LeasedPlan plan,
                                           const VisionHparams& vision);

}  // namespace tona::mineru
