// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Microsoft Visual C++ runtime on Windows. The release programs link the C runtime statically, but OpenMP (the
// threads of the CPU parts) lives in vcomp140.dll of the Visual C++ Redistributable, which Tona does not ship. If it is
// missing, the setup downloads vc_redist.x64.exe from Microsoft, checks its Authenticode signature (valid, signed by
// Microsoft) and runs it; Windows asks the user for administrator rights then. Elsewhere there is nothing to do.
#pragma once

#include <string>

#include "core/steps.h"

namespace tona::install {

// Microsoft's permanent link to the latest Visual C++ 2015-2022 Redistributable for x64
constexpr const char* kVcRedistUrl = "https://aka.ms/vs/17/release/vc_redist.x64.exe";

// True when vcomp140.dll loads from System32 (always true off Windows)
bool vc_runtime_present();

// The PowerShell text of the step: download to `file`, refuse unless the signature is valid and Microsoft's, run it
// quietly without a restart (exit codes 0 and 3010 count), delete the file
std::string vcredist_script(const std::string& file);

// Canonical path to Windows PowerShell under %SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe.
std::string windows_powershell_exe(const std::string& system_root);

// The plan step; `done` when the runtime is present
Step vcredist_step(const Target& t);

}  // namespace tona::install
