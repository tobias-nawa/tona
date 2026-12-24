// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a drafter gives a model, measured: how many tokens one verify pass yields and how much longer that pass is than
// a plain step at the slot count of the measurement. Every number is a measurement of a text class (a table entry per
// model, models/<arch>/drafter_gain_data.h, like the miss curves); core/memory/drafter_choice.h turns it into a price.
#pragma once

namespace tona {

struct DrafterGain {
    int width = 0;               // drafts per pass the measurement ran with
    double tokens_per_pass = 1;  // tokens one verify pass yields (accepted drafts and the token after them)
    double pass_ratio = 1;       // pass time over plain step time at `at_slots` (1: the widening was not separated out)
    int at_slots = 0;            // expert slots of every layer in that measurement
    const char* source = "";     // the measurement, for the reader
};

}  // namespace tona
