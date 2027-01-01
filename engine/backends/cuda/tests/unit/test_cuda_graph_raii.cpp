// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for CUDA RAII stream capture and graph handle templates (no CUDA SDK required).
#include <stdexcept>
#include <vector>

#include "backends/cuda/graph_raii.h"
#include "testing/test_support.h"

namespace {

using tona::cuda::GraphHandleT;
using tona::cuda::StreamCaptureGuardT;

struct FakeGraph {
    int id = 0;
};

struct FakeState {
    int end_calls = 0;
    std::vector<int> destroyed;
    FakeGraph* next_graph = nullptr;
};

void test_normal_capture_and_destroy() {
    FakeState st;
    FakeGraph g1{11};
    st.next_graph = &g1;
    auto end_fn = [&](int, FakeGraph** out) {
        st.end_calls++;
        *out = st.next_graph;
        return 0;
    };
    auto destroy_fn = [&](FakeGraph* g) { st.destroyed.push_back(g->id); };

    {
        GraphHandleT<FakeGraph*, decltype(destroy_fn)> handle{destroy_fn};
        {
            StreamCaptureGuardT<int, FakeGraph*, decltype(end_fn), decltype(destroy_fn)> cap{1, end_fn, destroy_fn};
            EXPECT(cap.end(handle) == 0);
        }
        EXPECT(st.end_calls == 1);
        EXPECT(handle.get() == &g1);
        EXPECT(st.destroyed.empty());
    }
    EXPECT(st.destroyed.size() == 1 && st.destroyed[0] == 11);
}

void test_unwind_ends_capture_and_destroys_abandoned_graph() {
    FakeState st;
    FakeGraph g2{22};
    st.next_graph = &g2;
    auto end_fn = [&](int, FakeGraph** out) {
        st.end_calls++;
        *out = st.next_graph;
        return 0;
    };
    auto destroy_fn = [&](FakeGraph* g) { st.destroyed.push_back(g->id); };

    bool caught = false;
    try {
        StreamCaptureGuardT<int, FakeGraph*, decltype(end_fn), decltype(destroy_fn)> cap{1, end_fn, destroy_fn};
        throw std::runtime_error("simulated kernel launch failure during capture");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught);
    EXPECT(st.end_calls == 1);
    EXPECT(st.destroyed.size() == 1 && st.destroyed[0] == 22);
}

void test_unwind_with_null_abandoned_graph_skips_destroy() {
    FakeState st;
    st.next_graph = nullptr;
    auto end_fn = [&](int, FakeGraph** out) {
        st.end_calls++;
        *out = nullptr;
        return 0;
    };
    auto destroy_fn = [&](FakeGraph* g) { st.destroyed.push_back(g->id); };

    bool caught = false;
    try {
        StreamCaptureGuardT<int, FakeGraph*, decltype(end_fn), decltype(destroy_fn)> cap{1, end_fn, destroy_fn};
        throw std::runtime_error("simulated capture abort");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught);
    EXPECT(st.end_calls == 1);
    EXPECT(st.destroyed.empty());
}

void test_handle_replaces_and_destroys_on_instantiate_throw() {
    FakeState st;
    FakeGraph g3{33}, g4{44};
    auto destroy_fn = [&](FakeGraph* g) { st.destroyed.push_back(g->id); };

    bool caught = false;
    try {
        GraphHandleT<FakeGraph*, decltype(destroy_fn)> handle{destroy_fn};
        *handle.put() = &g3;
        *handle.put() = &g4;
        EXPECT(st.destroyed.size() == 1 && st.destroyed[0] == 33);
        throw std::runtime_error("simulated instantiate failure");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT(caught);
    EXPECT(st.destroyed.size() == 2 && st.destroyed[1] == 44);
}

}  // namespace

int main() {
    test_normal_capture_and_destroy();
    test_unwind_ends_capture_and_destroys_abandoned_graph();
    test_unwind_with_null_abandoned_graph_skips_destroy();
    test_handle_replaces_and_destroys_on_instantiate_throw();
    return tona::test::finish("cuda_graph_raii");
}
