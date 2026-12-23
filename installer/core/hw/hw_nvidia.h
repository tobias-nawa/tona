// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NVIDIA cards from nvidia-smi (hw_nvidia.cpp): shared by the Linux and the Windows detection.
#pragma once

#include <string>
#include <vector>

#include "core/hw.h"
#include "core/parse.h"

namespace tona::install {

// Fills the NVIDIA cards of `gpus` from the rows of nvidia-smi: a card of sysfs without memory gets the first row, with
// `add_missing` (Windows has no sysfs) a row without a card becomes one
void apply_nvidia_rows(std::vector<Gpu>& gpus, const std::vector<parse::NvidiaRow>& rows, bool add_missing);
// The slot links from the output of "--query-gpu=pcie.link.gen.max,pcie.link.width.max" (one "4, 16" line per card);
// any line that is not two plain numbers leaves the links unknown
void apply_link_rows(std::vector<Gpu>& gpus, const std::string& csv);
// nvidia-smi, when present, into h.gpus
void detect_nvidia(Hardware& h, bool add_missing);

}  // namespace tona::install
