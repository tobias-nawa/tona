// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for Linux DRM sysfs PCI bus ID matching used by HIP vram_info_sysfs().
#include <filesystem>
#include <fstream>
#include <string>

#include "backends/hip/platform/sysfs_vram.h"
#include "testing/test_support.h"

using namespace tona::gpu;

namespace {

void write_uevent(const std::filesystem::path& card_dir, const std::string& content) {
    std::filesystem::create_directories(card_dir / "device");
    std::ofstream(card_dir / "device" / "uevent") << content;
}

}  // namespace

int main() {
    EXPECT(pci_bus_id_equal("0000:03:00.0", "0000:03:00.0"));
    EXPECT(pci_bus_id_equal("0000:0a:00.0", "0000:0A:00.0"));
    EXPECT(pci_bus_id_equal(" 0000:c1:00.0\r\n", "0000:C1:00.0"));
    EXPECT(!pci_bus_id_equal("0000:03:00.0", "0000:04:00.0"));
    EXPECT(!pci_bus_id_equal("", "0000:03:00.0"));

    const auto slot = extract_pci_slot_name("DRIVER=amdgpu\nPCI_CLASS=30000\nPCI_SLOT_NAME=0000:0a:00.0\n");
    EXPECT(slot.has_value() && *slot == "0000:0a:00.0");
    const auto slot_crlf = extract_pci_slot_name("PCI_SLOT_NAME=0000:03:00.0\r\nMODALIAS=pci:v0\r\n");
    EXPECT(slot_crlf.has_value() && *slot_crlf == "0000:03:00.0");
    EXPECT(!extract_pci_slot_name("DRIVER=amdgpu\nPCI_CLASS=30000\n").has_value());
    EXPECT(!extract_pci_slot_name("PCI_SLOT_NAME=\n").has_value());

    const tona::test::TempDir dir("sysfs_vram");
    write_uevent(dir.path() / "card0", "DRIVER=i915\nPCI_SLOT_NAME=0000:00:02.0\n");
    write_uevent(dir.path() / "card1", "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0a:00.0\n");
    write_uevent(dir.path() / "card1-DP-1", "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0a:00.0\n");

    const auto match = find_drm_card_by_pci("0000:0A:00.0", dir.path());
    EXPECT(match.has_value() && match->filename() == "card1");

    const auto igpu = find_drm_card_by_pci("0000:00:02.0", dir.path());
    EXPECT(igpu.has_value() && igpu->filename() == "card0");

    EXPECT(!find_drm_card_by_pci("0000:ff:00.0", dir.path()).has_value());
    EXPECT(!find_drm_card_by_pci("", dir.path()).has_value());
    EXPECT(!find_drm_card_by_pci("0000:0a:00.0", dir.path() / "missing").has_value());

    return tona::test::finish("sysfs_vram");
}
