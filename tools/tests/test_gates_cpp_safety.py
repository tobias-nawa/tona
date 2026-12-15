# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/cpp_safety.py."""

import cpp_safety as gate
import pytest
from conftest import commit_all, write


@pytest.mark.parametrize(
    "src",
    [
        """\
bool KolibriSeqState::snap_fits(const Layout& sl, const backend::HostSnap& in) const {
    if (in.pos < 0 || in.pos > max_ctx) return false;
    return in.state.size() == sl.bytes;
}
""",
        """\
struct BadBackend {
    bool snap_fits(const HostSnap& s) const override {
        return s.tokens.size() <= 128 && s.state.empty();
    }
};
""",
        """\
bool snap_fits_seq(const SeqLayout& l, const HostSnap& in, int64_t max_ctx) noexcept {
    return in.state.size() == l.bytes;
}
""",
    ],
)
def test_rule1_flags_snap_fits_without_token_pos_parity(src):
    problems = gate.check_file("engine/backends/cuda/models/kolibri1/state.cu", src)
    assert len(problems) == 1
    assert "token/pos parity" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        """\
bool KolibriSeqState::snap_fits(const Layout& sl, const backend::HostSnap& in) const {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    return in.state.size() == sl.bytes;
}
""",
        """\
struct GoodBackend {
    bool snap_fits(const backend::HostSnap& s) const override {
        return s.pos >= 0 && s.pos <= max_ctx_ && s.tokens.size() == static_cast<size_t>(s.pos);
    }
};
""",
        """\
struct DelegatingBackend {
    bool snap_fits(const backend::HostSnap& s) const override { return run_->snap_fits(s); }
    bool snap_fits(const backend::HostSnap& s) const;
};
""",
        """\
bool Runner::snap_fits(const backend::HostSnap& in) const {
    return in.commit == 0 && metal::snap_fits(layout_, in, max_ctx_);
}
""",
    ],
)
def test_rule1_allows_valid_snap_fits_and_delegators(src):
    assert gate.check_file("engine/backends/metal/models/qwen4exp/runner.mm", src) == []


def test_rule1_ignores_non_backend_and_test_files():
    src = "bool snap_fits(const HostSnap&) const { return false; }\n"
    assert gate.check_file("engine/core/backend_facets.h", src) == []
    assert gate.check_file("engine/backends/hip/tests/test_snap.cpp", src) == []
    assert gate.check_file("engine/testing/lilicorr_fixture.h", src) == []


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        ("installer/core/win/win_proc.cpp", 'void f() { SetEnvironmentVariableW(L"K", L"V"); }\n'),
        ("engine/client/app.cpp", 'void f() { SetEnvironmentVariableA("K", "V"); }\n'),
        ("engine/client/app.cpp", 'void f() { SetEnvironmentVariable("K", "V"); }\n'),
    ],
)
def test_rule2_flags_set_environment_variable(rel, src):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1
    assert "SetEnvironmentVariable" in problems[0]


def test_rule2_ignores_comments_strings_and_tests():
    src = """\
// Never call SetEnvironmentVariableW() in production code.
/* SetEnvironmentVariableA("A", "B") */
const char* msg = "avoid SetEnvironmentVariableW()";
const char* raw = R"doc(SetEnvironmentVariableA("X", "Y"))doc";
"""
    assert gate.check_file("installer/core/win/win_proc.cpp", src) == []
    bad = 'void f() { SetEnvironmentVariableW(L"K", L"V"); }\n'
    assert gate.check_file("installer/tests/test_sys.cpp", bad) == []
    assert gate.check_file("engine/third_party/foo.cpp", bad) == []


@pytest.mark.parametrize(
    "src",
    [
        """\
void load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(f)), {});
}
""",
        """\
std::string load_temp(const char* path) {
    return std::string(std::istreambuf_iterator<char>(std::ifstream(path).rdbuf()), {});
}
""",
        """\
void load_two(const char* a, const char* b) {
    std::ifstream f1(a);
    if (!f1) return;
    std::ifstream f2(b);
    std::string s((std::istreambuf_iterator<char>(f2)), {});
}
""",
        """\
void load_separate_blocks(const char* a, const char* b) {
    {
        std::ifstream f(a);
        if (!f) return;
    }
    {
        std::ifstream f(b);
        std::string s((std::istreambuf_iterator<char>(f)), {});
    }
}
""",
    ],
)
def test_rule3_flags_unchecked_ifstream_istreambuf_reads(src):
    problems = gate.check_file("engine/apps/tool.cpp", src)
    assert len(problems) == 1
    assert "istreambuf_iterator" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        """\
std::string read_text(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
""",
        """\
std::string read_fstream(const char* path) {
    std::fstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
""",
        """\
std::string read_temp_rdbuf(const char* path) {
    std::ostringstream ss;
    ss << std::ifstream(path).rdbuf();
    return ss.str();
}
""",
        """\
void read_separate_blocks(const char* a, const char* b) {
    {
        std::ifstream f(a);
        if (!f) return;
    }
    {
        std::ifstream f(b);
        std::ostringstream ss;
        ss << f.rdbuf();
    }
}
""",
    ],
)
def test_rule3_flags_unchecked_rdbuf_reads(src):
    problems = gate.check_file("engine/client/agents/agent_pi.cpp", src)
    assert len(problems) == 1
    assert "<< .rdbuf()" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        """\
std::string load_rdbuf_checked(const char* path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
""",
        """\
std::string load_rdbuf_bad_checked(const char* path) {
    std::fstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    if (f.bad()) return {};
    return ss.str();
}
""",
        """\
std::string load_rdbuf_non_file(std::istream& in) {
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
""",
    ],
)
def test_rule3_allows_checked_and_non_file_rdbuf_reads(src):
    assert gate.check_file("engine/client/agents/agent_pi.cpp", src) == []


@pytest.mark.parametrize(
    "src",
    [
        """\
std::string load_bang(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return {std::istreambuf_iterator<char>(f), {}};
}
""",
        """\
std::string load_is_open(const char* path) {
    std::ifstream in(path);
    if (!in.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
""",
        """\
std::string load_good(const char* path) {
    std::ifstream in(path);
    if (in.good()) return std::string((std::istreambuf_iterator<char>(in)), {});
    return {};
}
""",
        """\
std::string load_if_var(const char* path) {
    std::ifstream in(path);
    if (in) {
        return std::string((std::istreambuf_iterator<char>(in)), {});
    }
    return {};
}
""",
        """\
std::string load_cpp17_init(const char* path) {
    if (std::ifstream in(path); in) {
        return std::string((std::istreambuf_iterator<char>(in)), {});
    }
    return {};
}
""",
        """\
std::string load_bool_and_ternary(const char* path) {
    std::ifstream a(path);
    std::string x = a ? std::string((std::istreambuf_iterator<char>(a)), {}) : "";
    std::ifstream b(path);
    if (static_cast<bool>(b)) x += std::string((std::istreambuf_iterator<char>(b)), {});
    return x;
}
""",
        """\
void load_non_ifstream(std::istream& in) {
    std::string a((std::istreambuf_iterator<char>(std::cin)), {});
    std::string b((std::istreambuf_iterator<char>(in)), {});
}
""",
        """\
namespace ns {
template <typename T>
struct Reader {
    int x;
    Reader(int v) : x{v} {
        std::ifstream f("x");
        if (!f) return;
        std::string s((std::istreambuf_iterator<char>(f)), {});
    }
};
}
""",
    ],
)
def test_rule3_allows_checked_ifstream_and_non_ifstream_streams(src):
    assert gate.check_file("engine/apps/tool.cpp", src) == []


@pytest.mark.parametrize(
    "src",
    [
        """\
int spawn_win32() {
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(app.c_str(), cmd, nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) return 127;
    WaitForSingleObject(pi.hProcess, INFINITE);
    return 0;
}
""",
        """\
int wait_missing_restore(HANDLE proc) {
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(proc, INFINITE);
    return 0;
}
""",
    ],
)
def test_rule4_flags_unguarded_interactive_wait(src):
    problems = gate.check_file("engine/client/app.cpp", src)
    assert len(problems) == 1
    assert "SetConsoleCtrlHandler" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "engine/client/app.cpp",
            """\
int spawn_win32() {
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(app.c_str(), cmd, nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) return 127;
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(pi.hProcess, INFINITE);
    SetConsoleCtrlHandler(nullptr, FALSE);
    return 0;
}
""",
        ),
        (
            "engine/client/foreground.cpp",
            """\
int run_in_job() {
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(app.c_str(), cmd, nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi)) return 1;
    WaitForSingleObject(pi.hProcess, INFINITE);
    return 0;
}
""",
        ),
        (
            "engine/client/commands/app_cmd_proc.h",
            """\
void wait_bounded(HANDLE proc, HANDLE event_) {
    WaitForSingleObject(proc, 5000);
    WaitForSingleObject(event_, INFINITE);
}
""",
        ),
        (
            "installer/core/win/win_proc.cpp",
            """\
void run_helper() {
    PROCESS_INFORMATION pi{};
    WaitForSingleObject(pi.hProcess, INFINITE);
}
""",
        ),
    ],
)
def test_rule4_allows_guarded_non_interactive_bounded_and_non_client_waits(rel, src):
    assert gate.check_file(rel, src) == []


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        ("engine/client/history.cpp", 'std::string f(const json& j) { return j.value("agent", ""); }\n'),
        ("engine/client/agents/agent_pi.cpp", 'bool f(const json* j) { return j->value("ready", false); }\n'),
        ("installer/core/policy/use_policy.cpp", 'int f(const json& j) { return j.value<int>("count", 0); }\n'),
        ("installer/core/config.cpp", "std::string f(const json& j, const char* k) { return j.value(k, def); }\n"),
    ],
)
def test_rule5_flags_throwing_json_value_in_client_and_installer(rel, src):
    problems = gate.check_file(rel, src)
    assert len(problems) == 1
    assert "nlohmann::json::value" in problems[0]


@pytest.mark.parametrize(
    ("rel", "src"),
    [
        (
            "engine/client/history.cpp",
            """\
int f(std::optional<int> opt, std::map<std::string, json>::iterator it, Hasher& h) {
    int a = opt.value();
    int b = opt.value_or(0);
    h.value(a);
    return it.value().is_string() ? a : b;
}
""",
        ),
        (
            "installer/core/config.cpp",
            """\
// Never call j.value("key", "default") on untrusted JSON.
const char* note = "j.value(\\"key\\", 0)";
""",
        ),
        ("engine/client/tests/test_history.cpp", 'std::string f(const json& j) { return j.value("a", ""); }\n'),
        ("installer/tests/test_cfg.cpp", 'std::string f(const json& j) { return j.value("a", ""); }\n'),
        ("engine/server/api.cpp", 'std::string f(const json& j) { return j.value("type", ""); }\n'),
    ],
)
def test_rule5_allows_zero_one_arg_comments_tests_and_other_dirs(rel, src):
    assert gate.check_file(rel, src) == []


def test_main_runs_across_tmp_repo(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    write(
        repo,
        "engine/client/good.cpp",
        """\
#include <fstream>
std::string read_it(const char* p) {
    std::ifstream f(p);
    if (!f) return {};
    return {std::istreambuf_iterator<char>(f), {}};
}
""",
    )
    commit_all(repo)
    assert gate.main([]) == 0
    assert "cpp-safety: ok (1 checked)" in capsys.readouterr().out

    write(
        repo,
        "engine/client/bad.cpp",
        'void mutate() { SetEnvironmentVariableW(L"A", L"B"); }\n',
    )
    commit_all(repo)
    assert gate.main(["engine/client/bad.cpp"]) == 1
    assert "SetEnvironmentVariable" in capsys.readouterr().err


def test_main_fails_on_empty_repo(repo, monkeypatch):
    monkeypatch.chdir(repo)
    write(repo, "README.md", "hi\n")
    commit_all(repo)
    with pytest.raises(SystemExit) as exc:
        gate.main([])
    assert exc.value.code == 2
