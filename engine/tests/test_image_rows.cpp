// A virtual token id never reaches an embedding table: the row lookup of the backends either serves it from the
// encoder's rows or throws.
#include <vector>

#include "backend/image_rows.h"
#include "tests/test_support.h"
#include "vision/image_tokens.h"

using namespace tona;

int main() {
    return tona::test::run("image_rows", [] {
        vision::Digest h{};
        h[0] = 7;
        vision::Plan plan;
        plan.px_w = 32, plan.px_h = 32, plan.grid_w = 2, plan.grid_h = 2;
        const int32_t id = vision::virtual_id(h, plan, 0);
        EXPECT(backend::is_virtual_token(id) && vision::is_virtual_id(id));
        EXPECT(!backend::is_virtual_token(151935) && !backend::is_virtual_token(0));
        const std::vector<float> row = {1.0f, 2.0f};
        backend::ImageRows rows;
        rows.width = 2;
        rows.lookup = [&](int32_t i) { return i == id ? row.data() : nullptr; };
        EXPECT(backend::image_row(&rows, id) == row.data());
        EXPECT(tona::test::throws([&] { backend::image_row(&rows, id + 1); }));  // not registered
        EXPECT(tona::test::throws([&] { backend::image_row(nullptr, id); }));    // backend without image rows
        backend::ImageRows empty;
        EXPECT(tona::test::throws([&] { backend::image_row(&empty, id); }));
    });
}
