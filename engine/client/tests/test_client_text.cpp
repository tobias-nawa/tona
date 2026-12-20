// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Texts and number formats of the client: no empty text, no duplicate keys, number format
#include <set>

#include "client/commands/doctor.h"
#include "client/views/text.h"
#include "testing/test_support.h"

using namespace tona::client;
using namespace tona::test;

namespace {

void test_every_key_has_a_text() {
    std::set<std::string> seen;
    for (size_t i = 0; i < text_count(); i++) {
        EXPECT(text_complete(i));
        EXPECT(seen.insert(text_key(i)).second);  // a key twice would silently hide the second text
    }
    EXPECT(text_count() > 200);
}

void test_lookup_and_fill() {
    EXPECT(tr("tab_models") == "Models");
    EXPECT(tr("no_such_key_x") == "no_such_key_x");  // a missing key shows itself, so it is found
    EXPECT(fill("{} of {} GB", "14", "16") == "14 of 16 GB");
    EXPECT(fill("{} left", "1", "2") == "1 left");  // surplus arguments are ignored
}

void test_numbers() {
    EXPECT(fnum(2900) == "2,900" && fnum(-1234567) == "-1,234,567" && fnum(0) == "0");
    EXPECT(fdec(14.1) == "14.1" && fdec(14.0, 0) == "14");
}

void test_doctor_win32_details() {
    Facts f;
    tona::install::Hardware wh;
    wh.os = "windows";
    apply_hw_facts(wh, f);
    f.server_binary_exists = true, f.model_present = true, f.drafter_present = true;
    std::string models_detail, unit_detail;
    for (const Check& c : run_checks(f)) {
        if (c.name == "models") models_detail = c.detail;
        if (c.name == "unit") unit_detail = c.detail;
    }
    EXPECT(models_detail == "none installed" && unit_detail == "no service manager");
    f.windows = false;
    for (const Check& c : run_checks(f))
        if (c.name == "unit") unit_detail = c.detail;
    EXPECT(unit_detail == "no systemd");
}

}  // namespace

int main() {
    return run("client_text", [] {
        test_every_key_has_a_text();
        test_lookup_and_fill();
        test_numbers();
        test_doctor_win32_details();
    });
}
