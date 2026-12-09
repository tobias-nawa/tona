// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AMD cards from rocminfo (hw_rocm.cpp): fallback for WSL2 where /sys/bus/pci and /sys/class/drm are absent.
#pragma once

#include <vector>

#include "core/hw.h"
#include "core/parse.h"

namespace tona::install {

// Adds AMD GPUs parsed from rocminfo when no matching AMD card is already present in `gpus`.
void apply_rocm_rows(std::vector<Gpu>& gpus, const std::vector<parse::RocmRow>& rows);

// Runs rocminfo (from PATH or /opt/rocm/bin) when present and adds any missing AMD GPUs to h.gpus.
void detect_rocm(Hardware& h);

}  // namespace tona::install
