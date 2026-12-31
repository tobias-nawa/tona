// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows reader of the dedicated video memory in use on one adapter by all processes (base/vram_in_use.h explains why
// this is a performance counter). pdh.dll and dxgi.dll are loaded from System32 at the first call, so no import library
// is needed and no other folder is searched.
#pragma once

#include <windows.h>

// Keep <windows.h> above these headers so clang-format does not reorder them
#include <dxgi.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <cstdio>
#include <string>
#include <vector>

#include "base/vram_in_use.h"

namespace tona::base {

namespace win_vram_detail {

template <class Fn>
Fn proc(HMODULE m, const char* name) {
    return reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(m, name)));
}

struct Pdh {
    HMODULE mod = nullptr;
    decltype(&PdhOpenQueryW) open = nullptr;
    decltype(&PdhCloseQuery) close = nullptr;
    decltype(&PdhAddEnglishCounterW) add_english = nullptr;
    decltype(&PdhAddCounterW) add = nullptr;
    decltype(&PdhGetCounterInfoW) info = nullptr;
    decltype(&PdhExpandWildCardPathW) expand = nullptr;
    decltype(&PdhCollectQueryData) collect = nullptr;
    decltype(&PdhGetFormattedCounterValue) value = nullptr;

    bool load() {
        mod = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!mod) return false;
        open = proc<decltype(open)>(mod, "PdhOpenQueryW");
        close = proc<decltype(close)>(mod, "PdhCloseQuery");
        add_english = proc<decltype(add_english)>(mod, "PdhAddEnglishCounterW");
        add = proc<decltype(add)>(mod, "PdhAddCounterW");
        info = proc<decltype(info)>(mod, "PdhGetCounterInfoW");
        expand = proc<decltype(expand)>(mod, "PdhExpandWildCardPathW");
        collect = proc<decltype(collect)>(mod, "PdhCollectQueryData");
        value = proc<decltype(value)>(mod, "PdhGetFormattedCounterValue");
        return open && close && add_english && add && info && expand && collect && value;
    }
};

// One line on stderr per reason and process: the planner asks again and again, the log must not fill up.
inline void log_unknown(const char* why, long code) {
    static volatile LONG logged = 0;
    if (InterlockedExchange(&logged, 1) == 0)
        std::fprintf(stderr, "VRAM in use on this adapter is unknown: %s (0x%lx)\n", why,
                     static_cast<unsigned long>(code));
}

inline std::string narrow(const wchar_t* w, size_t n) {
    if (n == 0) return {};
    std::string out(
        static_cast<size_t>(WideCharToMultiByte(CP_UTF8, 0, w, static_cast<int>(n), nullptr, 0, nullptr, nullptr)),
        '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, static_cast<int>(n), out.data(), static_cast<int>(out.size()), nullptr, nullptr);
    return out;
}

// "\\HOST\GPU Adapter Memory(luid_0x..._phys_0)\Dedicated Usage": the text between the first '(' and the last ')'.
inline std::string instance_of(const std::string& path) {
    const size_t a = path.find('('), b = path.rfind(')');
    return a == std::string::npos || b == std::string::npos || b < a ? std::string{} : path.substr(a + 1, b - a - 1);
}

// The paths of all instances of the counter, in the language of this Windows. The English path with the wildcard is
// turned into the local one by PdhGetCounterInfo, and that one is expanded (the documented procedure of
// PdhAddEnglishCounter for wildcards).
inline bool expand_paths(const Pdh& p, PDH_HQUERY q, std::vector<std::wstring>& out, long& code) {
    PDH_HCOUNTER wild = nullptr;
    if ((code = p.add_english(q, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &wild)) != ERROR_SUCCESS) return false;
    DWORD size = 0;
    if ((code = p.info(wild, FALSE, &size, nullptr)) != static_cast<long>(PDH_MORE_DATA)) return false;
    std::vector<char> buf(size);
    auto* ci = reinterpret_cast<PDH_COUNTER_INFO_W*>(buf.data());
    if ((code = p.info(wild, FALSE, &size, ci)) != ERROR_SUCCESS) return false;
    DWORD len = 0;
    if ((code = p.expand(nullptr, ci->szFullPath, nullptr, &len, 0)) != static_cast<long>(PDH_MORE_DATA)) return false;
    std::vector<wchar_t> list(len);
    if ((code = p.expand(nullptr, ci->szFullPath, list.data(), &len, 0)) != ERROR_SUCCESS) return false;
    for (const wchar_t* s = list.data(); *s; s += wcslen(s) + 1) out.emplace_back(s);
    return true;
}

// All instances of "GPU Adapter Memory\Dedicated Usage" with their value in bytes.
inline bool read_samples(std::vector<CounterSample>& samples, long& code) {
    Pdh p;
    if (!p.load()) {
        code = static_cast<long>(GetLastError());
        return false;
    }
    PDH_HQUERY q = nullptr;
    if ((code = p.open(nullptr, 0, &q)) != ERROR_SUCCESS) return false;
    std::vector<std::wstring> paths;
    std::vector<PDH_HCOUNTER> counters;
    bool ok = expand_paths(p, q, paths, code);
    for (size_t i = 0; ok && i < paths.size(); ++i) {
        PDH_HCOUNTER c = nullptr;
        if (p.add(q, paths[i].c_str(), 0, &c) == ERROR_SUCCESS)
            counters.push_back(c);
        else
            counters.push_back(nullptr);
    }
    ok = ok && (code = p.collect(q)) == ERROR_SUCCESS;
    for (size_t i = 0; ok && i < counters.size(); ++i) {
        PDH_FMT_COUNTERVALUE v{};
        if (!counters[i] || p.value(counters[i], PDH_FMT_LARGE, nullptr, &v) != ERROR_SUCCESS ||
            v.CStatus != ERROR_SUCCESS)
            continue;
        samples.push_back({instance_of(narrow(paths[i].c_str(), paths[i].size())), static_cast<int64_t>(v.largeValue)});
    }
    p.close(q);
    FreeLibrary(p.mod);
    return ok;
}

// The LUID of the adapter whose description is `name`, for a caller that has none (DXGI AdapterLuid).
inline bool luid_by_name(const std::string& name, AdapterId& id) {
    HMODULE mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return false;
    using CreateFn = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = proc<CreateFn>(mod, "CreateDXGIFactory1");
    IDXGIFactory1* factory = nullptr;
    bool found = false;
    if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
        for (UINT i = 0; !found; ++i) {
            IDXGIAdapter1* a = nullptr;
            if (!SUCCEEDED(factory->EnumAdapters1(i, &a)) || !a) break;
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d)) && narrow(d.Description, wcslen(d.Description)) == name) {
                id.has_luid = true;
                id.luid_high = static_cast<uint32_t>(d.AdapterLuid.HighPart);
                id.luid_low = d.AdapterLuid.LowPart;
                found = true;
            }
            a->Release();
        }
        factory->Release();
    }
    FreeLibrary(mod);
    return found;
}

}  // namespace win_vram_detail

// Dedicated video memory in use on `id` by all processes, in bytes; nullopt when it cannot be told (logged once).
inline std::optional<int64_t> dedicated_vram_in_use(AdapterId id) {
    if (!id.has_luid && (id.name.empty() || !win_vram_detail::luid_by_name(id.name, id))) {
        win_vram_detail::log_unknown("no LUID for the adapter", 0);
        return std::nullopt;
    }
    std::vector<CounterSample> samples;
    long code = 0;
    if (!win_vram_detail::read_samples(samples, code)) {
        win_vram_detail::log_unknown("the performance counter cannot be read", code);
        return std::nullopt;
    }
    const auto used = dedicated_usage_of(id, samples);
    if (!used) win_vram_detail::log_unknown("the performance counter has no instance for this adapter", 0);
    return used;
}

}  // namespace tona::base
