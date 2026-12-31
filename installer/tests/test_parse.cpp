// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parsers for system text (core/parse.h) on invented machines: cpuinfo, os-release, meminfo, mountinfo, KFD node
// properties and nvidia-smi output.
#include <cstdio>
#include <cstring>
#include <exception>
#include <utility>
#include <vector>

#include "core/parse.h"

using namespace tona::install::parse;

namespace {

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}

const char* const kCpuInfo =
    "processor\t: 0\n"
    "vendor_id\t: AuthenticAMD\n"
    "cpu family\t: 26\n"
    "model name\t: AMD Ryzen 5 9600X 6-Core Processor\n"
    "cpu cores\t: 6\n"
    "flags\t\t: fpu vme avx2 avx512f avx512dq avx512_vnni avx512_bf16\n"
    "\n"
    "processor\t: 1\n"
    "model name\t: second block is never read\n";

void test_field() {
    expect(field(kCpuInfo, "vendor_id", ':') == "AuthenticAMD", "key with tab before the colon");
    expect(field(kCpuInfo, "model name", ':') == "AMD Ryzen 5 9600X 6-Core Processor", "the first block wins");
    expect(field(kCpuInfo, "cpu", ':').empty(), "a prefix of a key is not the key");
    expect(field(kCpuInfo, "missing", ':').empty(), "missing key");
    expect(field("", "x", ':').empty(), "empty text");
    const char* osr =
        "NAME=\"Fedora Linux\"\nID=fedora\nID_LIKE=\"rhel centos\"\nPRETTY_NAME=\"Fedora Linux 44\"\nVERSION='x'\n";
    expect(field(osr, "ID", '=') == "fedora" && field(osr, "ID_LIKE", '=') == "rhel centos",
           "os-release ID and ID_LIKE");
    expect(field(osr, "PRETTY_NAME", '=') == "Fedora Linux 44", "quotes are removed");
    expect(field(osr, "VERSION", '=') == "'x'", "single quotes stay");
    expect(field("a = \"\"\n", "a", '=').empty(), "empty quoted value");
    expect(field("key=\"\n", "key", '=') == "\"", "a lone quote stays");
    expect(field("MemTotal:       65718552 kB\nMemAvailable:   52000000 kB\n", "MemAvailable", ':') == "52000000 kB",
           "meminfo keeps the unit");
    expect(field("gfx_target_version 120000\ndrm_render_minor 128\n", "drm_render_minor", ' ') == "128",
           "KFD properties use a space");
}

void test_num() {
    expect(num("42") == 42 && num("-7") == -7, "decimal");
    expect(num("0x1002") == 0x1002 && num("0x10de") == 0x10de, "hexadecimal, as in the sysfs vendor files");
    expect(num("65718552 kB") == 65718552, "trailing unit is ignored");
    expect(num("") == 0 && num("abc") == 0, "no number: 0");
    expect(num("010") == 8, "leading zero is octal (stoll base 0)");
}

void test_flags() {
    const std::string flags = field(kCpuInfo, "flags", ':');
    expect(has_flag(flags, "avx2") && has_flag(flags, "avx512f") && has_flag(flags, "avx512_vnni") &&
               has_flag(flags, "fpu"),
           "present flags");
    expect(!has_flag(flags, "avx512") && !has_flag(flags, "avx") && !has_flag(flags, "vnni"), "no partial matches");
    expect(!has_flag("", "avx512f"), "no flags");
    expect(has_flag("avx512f", "avx512f"), "single flag");
}

const char* const kMountInfo =
    "22 1 0:21 / /sys rw,nosuid shared:2 - sysfs sysfs rw\n"
    "30 1 259:3 /root / rw,relatime shared:1 - btrfs /dev/nvme0n1p3 rw,subvol=/root\n"
    "31 30 259:3 /home /home rw,relatime shared:1 - btrfs /dev/nvme0n1p3 rw,subvol=/home\n"
    "40 30 8:17 / /mnt/data rw,relatime - ext4 /dev/sdb1 rw\n"
    "41 30 0:44 / /mnt/data2 rw - tmpfs tmpfs rw\n"
    "42 30 253:0 / /srv rw,relatime shared:5 master:9 - xfs /dev/mapper/vg-srv rw\n";

void test_mount_source() {
    expect(mount_source(kMountInfo, "/") == "/dev/nvme0n1p3", "the root file system");
    expect(mount_source(kMountInfo, "/usr/lib") == "/dev/nvme0n1p3", "a path below the root");
    expect(mount_source(kMountInfo, "/home/user/work") == "/dev/nvme0n1p3", "a nested mount");
    expect(mount_source(kMountInfo, "/mnt/data") == "/dev/sdb1", "the mount point itself");
    expect(mount_source(kMountInfo, "/mnt/data/models/x.gguf") == "/dev/sdb1", "below a mount point");
    expect(mount_source(kMountInfo, "/mnt/data2/x") == "tmpfs",
           "a mount point that only shares a prefix is another one");
    expect(mount_source(kMountInfo, "/mnt/dat") == "/dev/nvme0n1p3", "a prefix of a mount point is not inside it");
    expect(mount_source(kMountInfo, "/srv/a") == "/dev/mapper/vg-srv",
           "optional fields before the dash (shared, master)");
    expect(mount_source("", "/x").empty(), "no mounts");
    expect(mount_source("garbage line\n\n", "/x").empty(), "unparsable lines");
}

void test_gfx_name() {
    expect(gfx_name(120000) == "gfx1200", "RDNA4 (reference)");
    expect(gfx_name(120001) == "gfx1201", "RDNA4 (RX 9070 / R9700)");
    expect(gfx_name(110000) == "gfx1100", "RDNA3");
    expect(gfx_name(90010) == "gfx90a", "CDNA-style versions use hex digits");
    expect(gfx_name(100302) == "gfx1032", "RDNA2");
    expect(gfx_name(90012) == "gfx90c", "hex minor");
}

void test_nvidia_display() {
    const auto full = nvidia_rows("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 441, 12.0, 0x2BB510DE\n");
    const auto shown = nvidia_rows("NVIDIA GeForce RTX 5060 Ti, 16311, 900, 12.0, 0x2D0410DE, Enabled\n");
    const auto bare = nvidia_rows("NVIDIA RTX PRO 6000, 97887, 441, 12.0, 0x2BB510DE, Disabled\n");
    expect(shown.size() == 1 && !shown[0].headless && bare.size() == 1 && bare[0].headless && !full[0].headless,
           "display_active: only a reported Disabled counts as headless");
}

void test_nvidia_rows() {
    const auto rows = nvidia_rows("NVIDIA GeForce RTX 4090, 24564, 1021\nNVIDIA RTX A2000, 12282, 0\n");
    expect(rows.size() == 2, "two cards");
    expect(rows[0].name == "NVIDIA GeForce RTX 4090" && rows[0].total_mib == 24564 && rows[0].used_mib == 1021,
           "first");
    expect(rows[1].name == "NVIDIA RTX A2000" && rows[1].total_mib == 12282 && rows[1].used_mib == 0, "second");
    expect(nvidia_rows("").empty(), "no output");
    const auto odd = nvidia_rows("only a name\n");
    expect(odd.size() == 1 && odd[0].total_mib == 0, "a short line gives zeros, not a crash");
    expect(rows[0].arch.empty() && rows[0].pci_device == 0, "a driver without compute_cap and pci.device_id");
    const auto full = nvidia_rows("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 441, 12.0, 0x2BB510DE\n");
    expect(full.size() == 1 && full[0].arch == "sm120" && full[0].pci_device == 0x2BB5, "compute_cap and device id");
    expect(sm_name("8.9") == "sm89" && sm_name("").empty() && sm_name("[N/A]").empty(), "sm_name");
    expect(pci_device_of("0x1F9510DE") == 0x1F95 && pci_device_of("[N/A]") == 0, "pci_device_of");
}

void test_wsl_kernel() {
    expect(is_wsl_kernel("Linux version 6.6.36.3-microsoft-standard-WSL2 (root@build) #1 SMP"), "standard WSL2");
    expect(is_wsl_kernel("Linux version 5.15.153.1-Microsoft-Standard (gcc)"), "mixed case Microsoft");
    expect(is_wsl_kernel("Linux version 6.1.21-custom-wsl"), "lowercase wsl");
    expect(!is_wsl_kernel("Linux version 6.14.2-300.fc44.x86_64 (mockbuild@host)"), "native Linux");
    expect(!is_wsl_kernel(""), "empty proc version");
}

const char* const kRocmInfo =
    "*******\n"
    "Agent 1\n"
    "*******\n"
    "  Name:                    AMD Ryzen 9 9950X 16-Core Processor\n"
    "  Marketing Name:          AMD Ryzen 9 9950X 16-Core Processor\n"
    "  Device Type:             CPU\n"
    "  Pool Info:\n"
    "    Pool 1\n"
    "      Segment:                 GLOBAL; FLAGS: FINE GRAINED\n"
    "      Size:                    63391112(0x3c74588) KB\n"
    "*******\n"
    "Agent 2\n"
    "*******\n"
    "  Name:                    gfx1200\n"
    "  Marketing Name:          AMD Radeon RX 9060 XT\n"
    "  Vendor Name:             AMD\n"
    "  Device Type:             GPU\n"
    "  Chip ID:                 30096(0x7590)\n"
    "  Pool Info:\n"
    "    Pool 1\n"
    "      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n"
    "      Size:                    16695296(0xfec000) KB\n"
    "    Pool 2\n"
    "      Segment:                 GROUP\n"
    "      Size:                    64(0x40) KB\n"
    "  ISA Info:\n"
    "    ISA 1\n"
    "      Name:                    amdgcn-amd-amdhsa--gfx1200\n";

void test_rocm_rows() {
    const auto rows = rocm_rows(kRocmInfo);
    expect(rows.size() == 1, "only GPU agents returned");
    expect(rows[0].arch == "gfx1200", "gfx arch kept before ISA Name");
    expect(rows[0].name == "AMD Radeon RX 9060 XT", "marketing name");
    expect(rows[0].pci_device == 0x7590, "Chip ID parsed as PCI device");
    expect(rows[0].vram_bytes == 16695296LL * 1024LL, "GLOBAL pool KB converted to bytes");
    expect(rocm_rows("").empty(), "empty rocminfo");
}

// Records as Windows writes them: {Relationship, Size, payload}; 0 is a processor core
std::vector<unsigned char> core_records(const std::vector<std::pair<uint32_t, uint32_t>>& records) {
    std::vector<unsigned char> buf;
    for (const auto& [relationship, size] : records) {
        std::vector<unsigned char> rec(size, 0);
        std::memcpy(rec.data(), &relationship, 4);
        std::memcpy(rec.data() + 4, &size, 4);
        buf.insert(buf.end(), rec.begin(), rec.end());
    }
    return buf;
}

void test_core_records() {
    // 6 cores without SMT: 6 core records of 48 bytes, plus a cache record and a package record that are no cores
    auto six = core_records({{0, 48}, {0, 48}, {0, 48}, {0, 48}, {0, 48}, {0, 48}, {2, 56}, {3, 64}});
    expect(count_core_records(six.data(), six.size()) == 6, "six cores without SMT are six, not three");
    // 8 cores with SMT are still 8 records: the threads sit inside the core record
    auto eight = core_records({{3, 64}, {0, 48}, {0, 48}, {0, 48}, {0, 48}, {0, 48}, {0, 48}, {0, 48}, {0, 48}});
    expect(count_core_records(eight.data(), eight.size()) == 8, "SMT threads are not counted");
    expect(count_core_records(nullptr, 0) == 0, "empty buffer");
    auto cut = core_records({{0, 48}, {0, 48}});
    expect(count_core_records(cut.data(), cut.size() - 8) == 1, "a cut-off record is not counted");
    auto zero = core_records({{0, 48}, {0, 8}});
    std::memset(zero.data() + 48 + 4, 0, 4);
    expect(count_core_records(zero.data(), zero.size()) == 1, "a record of size 0 ends the walk");
}

}  // namespace

int main() {
    try {
        test_field();
        test_num();
        test_flags();
        test_mount_source();
        test_gfx_name();
        test_nvidia_rows();
        test_nvidia_display();
        test_wsl_kernel();
        test_rocm_rows();
        test_core_records();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 1;
    }
    if (!fails) std::printf("ok\n");
    return fails ? 1 : 0;
}
