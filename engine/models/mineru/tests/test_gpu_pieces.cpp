// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The list of the reader's device allocations (gpu_pieces.h): starts are aligned in list order, the total is the end of
// the last piece, and a build that takes a piece wrongly (unlisted, twice, another size, or not at all) throws.
#include <vector>

#include "models/mineru/gpu_pieces.h"
#include "testing/test_support.h"

using namespace tona::mineru;

namespace {

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const GpuFailed&) {
        return true;
    }
    return false;
}

void test_offsets_and_total() {
    const std::vector<ReaderPiece> list = {{"a", 100}, {"b", 256}, {"c", 10, 16}};
    const std::vector<int64_t> at = piece_offsets(list);
    EXPECT(at[0] == 0 && at[1] == 256 && at[2] == 512);
    EXPECT(pieces_bytes(list) == 522 && pieces_bytes({}) == 0);
}

void test_build_checks() {
    const std::vector<ReaderPiece> list = {{"a", 40}, {"b", 80}};
    alignas(256) static char range[1024];
    {
        PieceMap m(list, range, 1024);
        float* a = m.take<float>("a", 10);
        double* b = m.take<double>("b", 10);
        EXPECT(reinterpret_cast<char*>(a) == range && reinterpret_cast<char*>(b) == range + 256);
        m.done();
    }
    {
        PieceMap m(list, range, 1024);
        EXPECT(throws([&] { m.take<float>("zz", 10); }));  // not listed
        EXPECT(throws([&] { m.take<float>("a", 11); }));   // another size
        m.take<float>("a", 10);
        EXPECT(throws([&] { m.take<float>("a", 10); }));  // twice
        EXPECT(throws([&] { m.done(); }));                // "b" never taken
    }
    EXPECT(throws([&] { PieceMap(list, range, 300); }));                   // the range is too small
    EXPECT(throws([&] { PieceMap({{"a", 4}, {"a", 4}}, range, 1024); }));  // listed twice
}

}  // namespace

int main() {
    return tona::test::run("test_gpu_pieces", [] {
        test_offsets_and_total();
        test_build_checks();
    });
}
