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
// The driver's reserved memory per card from "--query-gpu=memory.reserved" (one number in MiB per line; documented by
// nvidia-smi --help-query-gpu as "memory reserved by the NVIDIA driver and firmware", NVML memory_v2 "reserved"). An
// older driver does not know the field: then `free_csv`, the output of "--query-gpu=memory.free", gives it as total
// less used less free. Any line that is not a plain number leaves the card as it was.
void apply_reserved_rows(std::vector<Gpu>& gpus, const std::string& reserved_csv, const std::string& free_csv);
// nvidia-smi, when present, into h.gpus
void detect_nvidia(Hardware& h, bool add_missing);

}  // namespace tona::install
