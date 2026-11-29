// Whether this machine has a GPU the HIP backend can run on, without starting the HIP runtime: the kernel driver's
// device node and topology in sysfs (the same source as gpu/cu_mask.h), compared with the targets this build has code
// for. Plain C++ so the check is unit-tested on any machine.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace tona::gpu {

// "gfx1200" from the gfx_target_version of a KFD node's properties (major * 10000 + minor * 100 + stepping, minor and
// stepping in hex in the name); "" for a node without a GPU
std::string kfd_gfx_target(std::string_view properties);

// True if a node below `nodes` (/sys/class/kfd/kfd/topology/nodes) is one of `targets`; otherwise false and `why` names
// the GPUs found
bool has_gfx_target(const std::string& nodes, const std::vector<std::string>& targets, std::string& why);

// /dev/kfd opens for reading and writing and a GPU of the build's targets (TONA_HIP_TARGETS, comma-separated) is in the
// topology
bool hip_device_present(std::string& why);

}  // namespace tona::gpu
