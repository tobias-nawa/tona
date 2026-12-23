// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A checkpoint file written over many calls (issue #1644): the head and the open file stay in the job, every step()
// writes one piece of the KV rows, the last one writes the tail and publishes the file. The owner decides when to step
// (between two passes) and when the restore point is no longer the one the job began with; it then drops the job, which
// removes the half file and frees the name.
#pragma once

#include <chrono>
#include <cstdio>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/backend_types.h"
#include "server/cache/checkpoint_put.h"
#include "server/cache/kv_pieces.h"
#include "server/checkpoint_file.h"
#include "server/disk_writer.h"

namespace tona::server {

class PiecesJob {
public:
    struct Spec {
        DiskCacheWriter& writer;
        uint64_t fingerprint;
        std::vector<float> logits;
        backend::HostSnap head;  // everything but the KV rows, image_tags set
        KvPieces kv;
        int slot = 0;
        double deadline_s = 0;  // wall clock from open(): longer than computing the tokens again is not worth the file
    };
    enum class Step { More, Done, Dropped };

    // Reserves the name and writes the head. Null if the writer refuses (disabled or the file exists) or the file
    // cannot be created.
    static std::unique_ptr<PiecesJob> open(Spec s) {
        auto path = s.writer.open_file(s.head.tokens, s.head.image_tags);
        if (!path) return nullptr;
        std::unique_ptr<PiecesJob> j(new PiecesJob(std::move(s), std::move(*path)));
        return j->out_ && j->out_->ok() ? std::move(j) : nullptr;  // a null return drops j, which removes the name
    }
    ~PiecesJob() {
        if (!sealed_) finish(false);
    }
    PiecesJob(const PiecesJob&) = delete;
    PiecesJob& operator=(const PiecesJob&) = delete;

    int slot() const { return s_.slot; }
    int64_t pos() const { return s_.head.pos; }
    const std::vector<int32_t>& tokens() const { return s_.head.tokens; }
    size_t kv_written() const { return w_->written(); }
    double kv_busy_s() const { return w_->busy_s(); }

    // One piece. Dropped: no file (a failed read or write, over the budget or the deadline); Done: published.
    bool expired() const { return elapsed_s() > s_.deadline_s; }
    // Why the job ended without a file, for the log (empty while it goes on or after Done)
    const std::string& why() const { return why_; }
    std::string deadline_text() const {
        return std::format("{:.1f} s taken, {:.1f} s to compute again", elapsed_s(), s_.deadline_s);
    }
    Step step() {
        if (expired()) return drop("over the time that computing the tokens again takes: " + deadline_text());
        try {
            if (!w_->step(*out_) || !out_->ok())
                return drop(
                    out_->ok()
                        ? std::format("at the rate of the first pieces ({:.0f} MB in {:.2f} s) the file would take "
                                      "{:.1f} s, computing the tokens again takes {:.1f} s",
                                      static_cast<double>(w_->written()) / 1e6, w_->busy_s(), w_->projected_s(),
                                      w_->budget_s())
                        : "the write to the SSD failed");

            out_->release();
            if (!w_->done()) return Step::More;
            return finish(put_checkpoint_tail(*out_, s_.head)) ? Step::Done : Step::Dropped;
        } catch (const std::exception& e) {
            return drop(std::string("reading the rows from the backend failed: ") + e.what());
        }
    }
    Step drop(std::string why = {}) {
        why_ = std::move(why);
        finish(false);
        return Step::Dropped;
    }

private:
    PiecesJob(Spec s, std::string path)
        : s_(std::move(s)), path_(std::move(path)), t0_(std::chrono::steady_clock::now()) {
        size_t n_kv = 0;
        for (const KvPlane& p : s_.kv.planes) n_kv += p.row_bytes * p.rows;
        out_ = std::make_unique<NewFile>(path_ + ".tmp");  // 0600: the content is a function of the prompt text
        if (out_->ok()) put_checkpoint_head(*out_, s_.fingerprint, s_.logits, s_.head, n_kv);
        w_ = std::make_unique<PieceWriter>(s_.kv);
    }
    double elapsed_s() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(); }
    // The file is closed before the rename (Windows cannot rename an open file)
    bool finish(bool ok) {
        sealed_ = true;
        ok = ok && out_ && out_->ok();
        out_.reset();
        return s_.writer.close_file(path_, ok, s_.head.tokens, !s_.logits.empty(), s_.head.image_tags);
    }

    Spec s_;
    std::string path_;
    std::chrono::steady_clock::time_point t0_;
    std::unique_ptr<NewFile> out_;
    std::unique_ptr<PieceWriter> w_;
    bool sealed_ = false;
    std::string why_;
};

// Ends a job that will write no file and says why with the numbers the caller has: the line is the only trace of it
inline void end_pieces_job(std::unique_ptr<PiecesJob>& job, const std::string& why) {
    if (!job) return;
    fprintf(stderr, "Checkpoint of %zu tokens in pieces not written: %s\n", job->tokens().size(),
            why.empty() ? job->why().c_str() : why.c_str());
    job.reset();
}

}  // namespace tona::server
