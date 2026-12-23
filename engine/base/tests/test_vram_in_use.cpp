// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the adapter-wide VRAM figure: the parsing of the counter instance names, the choice of the counters of
// one adapter (several adapters, linked adapters, missing counter) and, on Windows, a read of the real counters.
#include "base/vram_in_use.h"
#include "testing/test_support.h"

#ifdef _WIN32
#include "base/vram_win32.h"
#endif

using namespace tona::base;

namespace {

AdapterId adapter(uint32_t high, uint32_t low) {
    AdapterId id;
    id.has_luid = true;
    id.luid_high = high;
    id.luid_low = low;
    return id;
}

void test_instance_names() {
    const auto a = parse_adapter_instance("luid_0x00000000_0x0000FB33_phys_0");
    EXPECT(a && a->luid_high == 0 && a->luid_low == 0xFB33 && a->phys == 0);
    const auto b = parse_adapter_instance("luid_0x00000001_0xdeadbeef_phys_12");  // lower case digits, phys 12
    EXPECT(b && b->luid_high == 1 && b->luid_low == 0xDEADBEEF && b->phys == 12);
    // not adapter instances: the per-process layout, a short or damaged name, a number that does not fit
    EXPECT(!parse_adapter_instance("pid_4242_luid_0x00000000_0x0000FB33_phys_0"));
    EXPECT(!parse_adapter_instance("luid_0x00000000_0x0000FB33"));
    EXPECT(!parse_adapter_instance("luid_0x00000000_0x0000FB3G_phys_0"));
    EXPECT(!parse_adapter_instance("luid_0x000000000_0x0000FB33_phys_0"));
    EXPECT(!parse_adapter_instance("luid_0x00000000_0x0000FB33_phys_"));
    EXPECT(!parse_adapter_instance("luid_0x00000000_0x0000FB33_phys_1x"));
    EXPECT(!parse_adapter_instance("_Total"));
    EXPECT(!parse_adapter_instance(""));
}

void test_luid_from_hip_bytes() {
    // LowPart 0x0000FB33 then HighPart 0x00000001, little endian, as hipDeviceProp_t::luid holds a Windows LUID
    const unsigned char bytes[8] = {0x33, 0xFB, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00};
    const AdapterId id = with_luid_bytes({}, bytes);
    EXPECT(id.has_luid && id.luid_low == 0xFB33 && id.luid_high == 1);
}

void test_several_adapters() {
    const std::vector<CounterSample> samples = {{"luid_0x00000000_0x0000AAAA_phys_0", 3'000'000'000},
                                                {"luid_0x00000000_0x0000BBBB_phys_0", 7'000'000'000},
                                                {"luid_0x00000001_0x0000AAAA_phys_0", 11'000'000'000}};
    EXPECT(dedicated_usage_of(adapter(0, 0xAAAA), samples) == 3'000'000'000);
    EXPECT(dedicated_usage_of(adapter(0, 0xBBBB), samples) == 7'000'000'000);
    EXPECT(dedicated_usage_of(adapter(1, 0xAAAA), samples) == 11'000'000'000);  // the high part counts
}

void test_linked_adapters_add_up() {
    const std::vector<CounterSample> samples = {{"luid_0x00000000_0x0000AAAA_phys_0", 2'000'000'000},
                                                {"luid_0x00000000_0x0000AAAA_phys_1", 5'000'000'000}};
    EXPECT(dedicated_usage_of(adapter(0, 0xAAAA), samples) == 7'000'000'000);
}

void test_missing_counter_is_unknown_not_zero() {
    const std::vector<CounterSample> samples = {{"luid_0x00000000_0x0000AAAA_phys_0", 0}};
    EXPECT(dedicated_usage_of(adapter(0, 0xCCCC), samples) == std::nullopt);  // another adapter only
    EXPECT(dedicated_usage_of(adapter(0, 0xAAAA), {}) == std::nullopt);       // no counter at all
    EXPECT(dedicated_usage_of(AdapterId{}, samples) == std::nullopt);         // no LUID to look for
    EXPECT(dedicated_usage_of(adapter(0, 0xAAAA), samples) == 0);             // an idle adapter reads 0, and is known
    const std::vector<CounterSample> junk = {{"_Total", 5}, {"pid_1_luid_0x00000000_0x0000AAAA_phys_0", 5}};
    EXPECT(dedicated_usage_of(adapter(0, 0xAAAA), junk) == std::nullopt);
}

#ifdef _WIN32
// The real counters of this machine (any adapter, also a virtual one): every instance parses, and the adapter found
// by its description reads a plausible number
void test_real_counters() {
    std::vector<CounterSample> samples;
    long code = 0;
    if (!win_vram_detail::read_samples(samples, code)) {
        std::printf("no GPU Adapter Memory counter on this machine (0x%lx): live test skipped\n", code);
        return;
    }
    for (const CounterSample& s : samples) EXPECT(parse_adapter_instance(s.instance) && s.bytes >= 0);
    EXPECT(!samples.empty());
    const auto inst = parse_adapter_instance(samples.front().instance);
    AdapterId id = adapter(inst->luid_high, inst->luid_low);
    EXPECT(dedicated_vram_in_use(id).has_value());
    AdapterId unknown = adapter(0x7FFFFFFF, 0x12345678);
    EXPECT(!dedicated_vram_in_use(unknown).has_value());
}
#endif

}  // namespace

int main() {
    return tona::test::run("test_vram_in_use", [] {
        test_instance_names();
        test_luid_from_hip_bytes();
        test_several_adapters();
        test_linked_adapters_add_up();
        test_missing_counter_is_unknown_not_zero();
#ifdef _WIN32
        test_real_counters();
#endif
    });
}
