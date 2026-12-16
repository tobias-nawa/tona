// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image digests of cached prompt states: a state serves a prompt only if every image of the matched prefix has the
// same full digest, however the 30-bit virtual token ids compare.
#include <vector>

#include "server/cache/image_tags.h"
#include "testing/test_support.h"

using tona::backend::ImageTag;
using namespace tona::server;

namespace {

ImageTag tag(uint64_t begin, uint8_t seed) {
    ImageTag t;
    t.begin = begin, t.rows = 16, t.px_w = 224, t.px_h = 224;
    t.hash[0] = seed;
    return t;
}

void test_text_only_always_matches() {
    EXPECT(image_prefix_ok({}, {}, 100));
    EXPECT(image_prefix_ok({tag(10, 1)}, {}, 100));  // a prompt without images can use any prefix of its own tokens
}

void test_same_and_forged_digest() {
    EXPECT(image_prefix_ok({tag(10, 1)}, {tag(10, 1)}, 100));
    EXPECT(!image_prefix_ok({tag(10, 1)}, {tag(10, 2)}, 100));  // same ids, other pixels
    EXPECT(!image_prefix_ok({}, {tag(10, 1)}, 100));            // state without digests (old or forged) is refused
}

void test_only_images_inside_the_prefix_count() {
    EXPECT(image_prefix_ok({tag(10, 1)}, {tag(10, 1), tag(500, 9)}, 100));  // second image lies behind the match
    EXPECT(!image_prefix_ok({tag(10, 1)}, {tag(10, 1), tag(50, 9)}, 100));
    EXPECT(image_prefix_ok({}, {tag(100, 1)}, 100));  // starts exactly at the end: no row inside the prefix
}

void test_position_and_size_are_part_of_the_identity() {
    ImageTag moved = tag(11, 1), wider = tag(10, 1);
    wider.px_w = 448;
    EXPECT(!image_prefix_ok({tag(10, 1)}, {moved}, 100));
    EXPECT(!image_prefix_ok({tag(10, 1)}, {wider}, 100));
}

void test_tags_upto_and_hash() {
    const ImageTags all = {tag(10, 1), tag(50, 2)};
    EXPECT(image_tags_upto(all, 10).empty());
    EXPECT(image_tags_upto(all, 11).size() == 1);
    EXPECT(image_tags_upto(all, 1000) == all);
    EXPECT(image_tags_hash({}) == 0);
    EXPECT(image_tags_hash({tag(10, 1)}) != image_tags_hash({tag(10, 2)}));
    EXPECT(image_tags_hash(all) == image_tags_hash(all));
}

void test_tags_from_spans() {
    tona::vision::ImageSpan sp;
    sp.begin = 7, sp.rows = 4, sp.plan.px_w = 28, sp.plan.px_h = 56, sp.hash[3] = 5;
    const ImageTags t = image_tags_of({sp});
    EXPECT(t.size() == 1 && t[0].begin == 7 && t[0].rows == 4 && t[0].px_w == 28 && t[0].px_h == 56 &&
           t[0].hash[3] == 5);
}

}  // namespace

int main() {
    return tona::test::run("test_image_tags", [] {
        test_text_only_always_matches();
        test_same_and_forged_digest();
        test_only_images_inside_the_prefix_count();
        test_position_and_size_are_part_of_the_identity();
        test_tags_upto_and_hash();
        test_tags_from_spans();
    });
}
