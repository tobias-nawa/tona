// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What tona ocr says when tona-parse ends with an error and wrote nothing to stderr.
#include <string>

#include "client/commands/ocr_parse_proc.h"
#include "testing/test_support.h"

using namespace tona::client;

int main() {
    return tona::test::run("client_ocr_exit", [] {
        const std::string dll = detail::describe_silent_parse_exit(static_cast<int>(0xC0000142u));
        EXPECT(dll.find("0xC0000142") != std::string::npos);
        EXPECT(dll.find("signed-in desktop session") != std::string::npos);
        EXPECT(detail::describe_silent_parse_exit(7) == "exit code 7");
    });
}
