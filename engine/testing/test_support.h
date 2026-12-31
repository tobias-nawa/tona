// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared by the unit tests: expectations, a temporary directory and a hand-written GGUF writer that is independent of
// the loader under test.
#pragma once

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "testing/test_guard.h"

namespace tona::test {

inline int pid() {
#ifdef _WIN32
    return _getpid();
#else
    return getpid();
#endif
}

inline void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    setenv(name, value, 1);
#endif
}

// Where the settings of a release installation are when HOME (and on Windows LOCALAPPDATA) point at `home`
inline std::filesystem::path config_dir_of(const std::filesystem::path& home) {
#ifdef _WIN32
    return home / "AppData/Local/tona/config";
#else
    return home / ".config/tona";
#endif
}

inline void unset_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

inline void set_home(const std::filesystem::path& home) {
    set_env("HOME", home.string().c_str());
#ifdef _WIN32
    set_env("LOCALAPPDATA", (home / "AppData/Local").string().c_str());
#endif
}

inline int g_fail = 0;

// A function, not an if inside the macro: every EXPECT would add to the cognitive complexity of its test
inline void check(bool ok, const char* file, int line, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "%s:%d: expectation violated: %s\n", file, line, what);
    g_fail++;
}

// Exit code of a test program: 1 if any expectation was violated
inline int finish(const char* name) {
    if (g_fail) {
        std::fprintf(stderr, "%s: %d expectations violated\n", name, g_fail);
        return 1;
    }
    std::printf("%s: ok\n", name);
    return 0;
}

// A private home for the life of a test program: HOME, the XDG folders and on Windows the profile folders point into
// a folder of its own, so a test that starts a Tona program or writes settings never touches the real ones of whoever
// runs it. Child processes inherit it. A test that needs a real path (toolchain, ccache, model folder) gets it from
// its own variable. The folder is removed at the end.
class PrivateHome {
public:
    PrivateHome() {
        std::error_code ec;
        const std::filesystem::path base = std::filesystem::temp_directory_path(ec);
        path_ = (ec ? std::filesystem::path(".") : base) / ("tona-test-home-" + std::to_string(pid()));
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
        set_env("HOME", path_.string().c_str());
        set_env("XDG_CONFIG_HOME", (path_ / ".config").string().c_str());
        set_env("XDG_DATA_HOME", (path_ / ".local/share").string().c_str());
        set_env("XDG_STATE_HOME", (path_ / ".local/state").string().c_str());
        set_env("XDG_CACHE_HOME", (path_ / ".cache").string().c_str());
#ifdef _WIN32
        set_env("USERPROFILE", path_.string().c_str());
        set_env("APPDATA", (path_ / "AppData/Roaming").string().c_str());
        set_env("LOCALAPPDATA", (path_ / "AppData/Local").string().c_str());
#endif
    }
    ~PrivateHome() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    PrivateHome(const PrivateHome&) = delete;
    PrivateHome& operator=(const PrivateHome&) = delete;

private:
    std::filesystem::path path_;
};

// Runs the tests of a program; an exception that escapes a test fails the program instead of terminating it
template <class F>
int run(const char* name, F&& tests) noexcept {
    try {
        const PrivateHome home;
        tests();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: exception: %s\n", name, e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "%s: unknown exception\n", name);
        return 1;
    }
    return finish(name);
}

inline bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// Directory below the system temp dir, removed again at the end of the test. Canonical: on macOS the temp dir is
// under /var, a link to /private/var, and a test that compares with what a child's `pwd -P` sees would differ
class TempDir {
public:
    explicit TempDir(const std::string& name)
        : path_(std::filesystem::canonical(std::filesystem::temp_directory_path()) /
                ("tona-test-" + name + "-" + std::to_string(pid()))) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

// Sets an environment variable for the life of the object and restores the old value (or its absence) after
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name) {
        if (const char* old = std::getenv(name)) had_ = true, old_ = old;
        put(value.c_str());
    }
    ~ScopedEnv() { put(had_ ? old_.c_str() : nullptr); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void put(const char* value) const {
#ifdef _WIN32
        _putenv_s(name_.c_str(), value ? value : "");
#else
        if (value)
            ::setenv(name_.c_str(), value, 1);
        else
            ::unsetenv(name_.c_str());
#endif
    }
    std::string name_, old_;
    bool had_ = false;
};

// HOME of a test (USERPROFILE and LOCALAPPDATA on Windows) for the life of the object: a release Env and
// save_settings then resolve the config inside the test's own directory
class ScopedHome {
public:
    explicit ScopedHome(const std::filesystem::path& dir)
        : home_("HOME", dir.string())
#ifdef _WIN32
          ,
          profile_("USERPROFILE", dir.string()),
          local_("LOCALAPPDATA", dir.string())
#endif
    {
    }

private:
    ScopedEnv home_;
#ifdef _WIN32
    ScopedEnv profile_, local_;
#endif
};

// GGUF v3 bytes. Value type numbers are those of the GGUF specification.
struct GgufWriter {
    enum Type : uint32_t { U16 = 2, I32 = 5, U32 = 4, F32 = 6, BOOL = 7, STR = 8, ARR = 9 };
    std::vector<uint8_t> b;

    template <class T>
    void put(T v) {
        const size_t at = b.size();
        b.resize(at + sizeof(T));
        std::memcpy(b.data() + at, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void header(uint64_t n_tensors, uint64_t n_kv) {
        b.insert(b.end(), {'G', 'G', 'U', 'F'});
        put<uint32_t>(3);
        put<uint64_t>(n_tensors);
        put<uint64_t>(n_kv);
    }
    void kv_u32(const std::string& k, uint32_t v) {
        str(k);
        put<uint32_t>(U32);
        put<uint32_t>(v);
    }
    void kv_u16(const std::string& k, uint16_t v) {
        str(k);
        put<uint32_t>(U16);
        put<uint16_t>(v);
    }
    void kv_f32(const std::string& k, float v) {
        str(k);
        put<uint32_t>(F32);
        put<float>(v);
    }
    void kv_bool(const std::string& k, bool v) {
        str(k);
        put<uint32_t>(BOOL);
        put<uint8_t>(v);
    }
    void kv_str(const std::string& k, const std::string& v) {
        str(k);
        put<uint32_t>(STR);
        str(v);
    }
    void kv_arr_i32(const std::string& k, const std::vector<int32_t>& v) {
        str(k);
        put<uint32_t>(ARR);
        put<uint32_t>(I32);
        put<uint64_t>(v.size());
        for (auto x : v) put<int32_t>(x);
    }
    void kv_arr_str(const std::string& k, const std::vector<std::string>& v) {
        str(k);
        put<uint32_t>(ARR);
        put<uint32_t>(STR);
        put<uint64_t>(v.size());
        for (const auto& x : v) str(x);
    }
    void tensor(const std::string& name, const std::vector<uint64_t>& dims, uint32_t type, uint64_t offset) {
        str(name);
        put<uint32_t>(dims.size());
        for (auto d : dims) put<uint64_t>(d);
        put<uint32_t>(type);
        put<uint64_t>(offset);
    }
    void align(size_t a = 32) { b.resize((b.size() + a - 1) / a * a, 0); }
    void save(const std::filesystem::path& p) const {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    }
};

}  // namespace tona::test

#define EXPECT(c) tona::test::check((c), __FILE__, __LINE__, #c)
