// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Visual C++ runtime step of the Windows install: what the script does before it runs Microsoft's installer, and
// that the plan carries the step on Windows only. Nothing is downloaded or run.
#include <algorithm>
#include <string>

#include "core/flow.h"
#include "core/release_steps.h"
#include "core/win/vcredist.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

bool has(const std::string& text, const std::string& part) { return text.contains(part); }

void test_script_checks_the_signature_before_it_runs() {
    const std::string s = in::vcredist_script("C:\\x\\vc_redist.x64.exe");
    const size_t sig = s.find("Get-AuthenticodeSignature");
    const size_t run = s.find("Start-Process");
    EXPECT(has(s, in::kVcRedistUrl) && has(s, "C:\\x\\vc_redist.x64.exe"));
    EXPECT(sig != std::string::npos && run != std::string::npos && sig < run);
    EXPECT(has(s, "-ne 'Valid'") && has(s, R"((?:^|,\s*)O=Microsoft Corporation(?:,|$))") && has(s, "throw"));
    EXPECT(has(s, "/quiet") && has(s, "/norestart") && has(s, "3010"));
    EXPECT(has(s, "https://") && !has(s, "http://"));
    // Single quotes in the path must be doubled for PowerShell single-quoted strings
    const std::string ap = in::vcredist_script(R"(C:\Users\O'Connor\tona\vc_redist.x64.exe)");
    EXPECT(has(ap, R"($f = 'C:\Users\O''Connor\tona\vc_redist.x64.exe')"));

    // Direct PowerShell invocation resolves under SystemRoot\System32\WindowsPowerShell\v1.0
    EXPECT(in::windows_powershell_exe(R"(C:\Windows)") ==
           R"(C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe)");
    EXPECT(in::windows_powershell_exe(R"(D:\Win\)") == R"(D:\Win\System32\WindowsPowerShell\v1.0\powershell.exe)");
    EXPECT(in::windows_powershell_exe("") == R"(C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe)");
}

void test_the_step_is_part_of_the_windows_plan_only() {
    in::Target t = in::release_target("/tmp/tona-vcredist-test");
    in::Settings s;
    s.model = "coder-iq1_m";
    const auto has_step = [&] {
        const auto steps = in::plan_release_steps({}, s, t, {});
        return std::any_of(steps.begin(), steps.end(),
                           [](const in::Step& st) { return has(st.title, "Visual C++ runtime"); });
    };
    // Only a Windows PC without the runtime gets the step: it is not planned when nothing is to be done
    t.windows = true;
    EXPECT(has_step() == !in::vc_runtime_present());
    t.windows = false;
    EXPECT(!has_step());
    EXPECT(in::vcredist_step(t).done == in::vc_runtime_present());
#ifndef _WIN32
    EXPECT(in::vc_runtime_present());
#endif
}

}  // namespace

int main() {
    return tona::test::guard("vcredist", [&] {
        return run("vcredist", [&] {
            test_script_checks_the_signature_before_it_runs();
            test_the_step_is_part_of_the_windows_plan_only();
        });
    });
}
