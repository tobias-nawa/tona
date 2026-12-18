// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "tests/walk/walk_screens.h"

namespace tona::walk {

std::vector<Screen> all_screens() {
    std::vector<Screen> all;
    for (auto* group : {&welcome_screens, &model_screens, &run_screens, &fault_screens}) {
        std::vector<Screen> part = group();
        all.insert(all.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
    }
    return all;
}

}  // namespace tona::walk
