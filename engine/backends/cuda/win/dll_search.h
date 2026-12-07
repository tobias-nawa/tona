// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the Windows build looks for the optional cuBLASLt library. No bare file name goes to LoadLibrary: that would
// search the current directory and PATH, where another program's file could stand in for NVIDIA's. Only absolute paths
// in the folder of the application and in %CUDA_PATH%\bin are tried, one at a time. Plain C++ so that a test without
// CUDA covers the choice (engine/backends/cuda/tests/test_dll_search.cpp).
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace tona::cuda::dll {

// The files to try, in order: every name in `app_dir` first, then in `cuda_path`/bin. A name with a separator or a
// drive gives nothing; an empty or relative folder gives nothing for that folder.
inline std::vector<std::filesystem::path> candidates(const std::filesystem::path& app_dir,
                                                     const std::filesystem::path& cuda_path,
                                                     const std::vector<std::string>& names) {
    std::vector<std::filesystem::path> dirs;
    if (app_dir.is_absolute()) dirs.push_back(app_dir);
    if (cuda_path.is_absolute()) dirs.push_back(cuda_path / "bin");
    std::vector<std::filesystem::path> out;
    for (const auto& dir : dirs)
        for (const std::string& name : names)
            if (!name.empty() && name.find_first_of("/\\:") == std::string::npos) out.push_back(dir / name);
    return out;
}

}  // namespace tona::cuda::dll
