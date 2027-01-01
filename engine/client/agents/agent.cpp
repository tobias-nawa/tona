// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent.h"

#include <algorithm>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <unordered_set>

#include "base/json_safe.h"
#include "core/catalog.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

#ifdef _WIN32
int write_handle_all(HANDLE h, const std::string& content) {
    size_t written = 0;
    while (written < content.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(content.size() - written, 0x7fffffffU));
        DWORD n = 0;
        if (!WriteFile(h, content.data() + written, chunk, &n, nullptr) || n == 0)
            return static_cast<int>(GetLastError());
        written += n;
    }
    return 0;
}
#else
int write_fd_all(int fd, const std::string& content) {
    size_t written = 0;
    int code = 0;
    while (written < content.size() && code == 0) {
        const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0)
            code = n < 0 ? errno : ENOSPC;
        else
            written += static_cast<size_t>(n);
    }
    if (::close(fd) != 0 && code == 0) code = errno;
    return code;
}
#endif

// 0 when written, else the system error code of the first failure (errno, or GetLastError on Windows)
int write_temp_private(const fs::path& tmp, const std::string& content) {
#ifdef _WIN32
    DeleteFileW(tmp.c_str());
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return static_cast<int>(GetLastError());
    const int code = write_handle_all(h, content);
    CloseHandle(h);
    if (code != 0) DeleteFileW(tmp.c_str());
    return code;
#else
    (void)::unlink(tmp.c_str());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, static_cast<mode_t>(0600));
    if (fd < 0) return errno;
    (void)::fchmod(fd, static_cast<mode_t>(0600));
    const int code = write_fd_all(fd, content);
    if (code != 0) (void)::unlink(tmp.c_str());
    return code;
#endif
}

}  // namespace

std::string agent_usage(const std::string& agent) {
    return "usage: tona " + agent + " [folder] [" + agent + " options]\nRuns " + agent +
           " in the folder (default: here) against the local server, starting the server first if none runs.\n"
           "Options after the folder go to " +
           agent + " as they are.\nExample: tona " + agent + " ~/project\n";
}

std::span<const char* const> agent_names() {
    static constexpr const char* kNames[] = {"claude", "opencode", "junie", "pi"};
    return kNames;
}

bool is_agent(const std::string& word) {
    const auto names = agent_names();
    return std::any_of(names.begin(), names.end(), [&](const char* n) { return word == n; });
}

std::string agent_command(const std::string& agent, const AgentContext& c, const std::vector<std::string>& user_args,
                          AgentCommand& out) {
    if (agent == "claude") return claude_command(c, user_args, out);
    if (agent == "opencode") return opencode_command(c, user_args, out);
    if (agent == "junie") return junie_command(c, user_args, out);
    if (agent == "pi") return pi_command(c, user_args, out);
    return "unknown agent: " + agent;
}

std::string hint_text(int port, bool memory) {
    const std::string p = std::to_string(port);
    std::string text = "The language model you are talking to is served by tona-server on 127.0.0.1:" + p +
                       " on this machine. Never stop, kill or restart that process (shown as tona-server), and do not "
                       "bind your own apps or tests to port " +
                       p + "; pick another port for them.";
    // Only when the memory is on for this project: with it off, the prompt stays as it was
    if (memory)
        text +=
            " The user keeps notes for this project; start the first message of a helper that must work without "
            "them with [tona:no-memory].";
    return text;
}

bool has_arg_with_prefix(const std::vector<std::string>& args, const std::string& prefix) {
    for (const std::string& a : args)
        if (a.starts_with(prefix)) return true;
    return false;
}

bool is_chat_model_id(std::string_view id) {
    if (id.empty() || install::is_side_model(id)) return false;
    if (const install::CatalogEntry* e = install::find_entry(std::string(id)); e && e->kind != "model") return false;
    if (id.ends_with("-mmproj") || id.contains("mmproj") || id.contains("embed")) return false;
    if (id.starts_with("mtp-") || id.starts_with("dflash-") || id.starts_with("lilicorr-") ||
        id.starts_with("dspark-") || id.contains("drafter"))
        return false;
    return true;
}

namespace {

void append_unique_chat_model(std::vector<AgentModel>& dst, std::unordered_set<std::string>& seen, AgentModel m) {
    if (!is_chat_model_id(m.id) || !seen.insert(m.id).second) return;
    dst.push_back(std::move(m));
}

void merge_catalog_json_models(const std::string& state_dir, std::vector<AgentModel>& dst,
                               std::unordered_set<std::string>& seen) {
    if (state_dir.empty()) return;
    std::ifstream in(fs::path(state_dir) / "models-catalog.json", std::ios::binary);
    if (!in) return;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const nlohmann::json doc = tona::safe_json_parse(text);
    if (!doc.is_object() || !doc.contains("models") || !doc["models"].is_array()) return;
    for (const nlohmann::json& item : doc["models"]) {
        if (!item.is_object() || !item.contains("id") || !item["id"].is_string()) continue;
        AgentModel m;
        m.id = item["id"].get<std::string>();
        if (item.contains("display_name") && item["display_name"].is_string())
            m.name = item["display_name"].get<std::string>();
        if (m.name.empty()) m.name = m.id;
        if (item.contains("n_ctx") && item["n_ctx"].is_number_integer()) m.n_ctx = item["n_ctx"].get<int64_t>();
        append_unique_chat_model(dst, seen, std::move(m));
    }
}

void merge_installed_dir_models(const std::string& models_dir, std::vector<AgentModel>& dst,
                                std::unordered_set<std::string>& seen) {
    if (models_dir.empty()) return;
    std::error_code ec;
    for (const install::CatalogEntry& e : install::embedded_catalog()) {
        if (!is_chat_model_id(e.id) || e.files.empty()) continue;
        const fs::path file = install::model_dir(models_dir, e) / e.files[0].name();
        if (!fs::is_regular_file(file, ec)) continue;
        append_unique_chat_model(dst, seen, AgentModel{e.id, e.title, 0, true, false, false, false});
    }
}

}  // namespace

void merge_catalog_chat_models(const std::string& state_dir, const std::string& models_dir, AgentContext& c) {
    std::vector<AgentModel> merged;
    std::unordered_set<std::string> seen;
    for (const AgentModel& m : c.models)
        if (m.active || m.id == c.model_id) append_unique_chat_model(merged, seen, m);
    for (const AgentModel& m : c.models) append_unique_chat_model(merged, seen, m);
    merge_catalog_json_models(state_dir, merged, seen);
    merge_installed_dir_models(models_dir, merged, seen);
    if (!merged.empty() && is_chat_model_id(c.model_id) && seen.insert(c.model_id).second) {
        AgentModel active{c.model_id, c.model_name.empty() ? c.model_id : c.model_name, c.n_ctx, true, c.vision, true,
                          true};
        merged.insert(merged.begin(), std::move(active));
    }
    c.models = std::move(merged);
}

std::string write_file_atomic(const std::string& path, const std::string& content) {
    std::error_code ec;
    const fs::path target(path);
    fs::create_directories(target.parent_path(), ec);
    if (ec) return target.parent_path().string() + ": " + ec.message();
    // The pid in the name: two tona invocations never write the same temporary file
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = ::getpid();
#endif
    const fs::path tmp = target.string() + "." + std::to_string(pid) + ".tmp";
    // The system's words (permission denied, no space left) tell the user what to change
    if (const int code = write_temp_private(tmp, content); code != 0)
        return tmp.string() + ": cannot write: " + std::error_code(code, std::system_category()).message();
    fs::rename(tmp, target, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return path + ": cannot replace: " + ec.message();
    }
    return {};
}

}  // namespace tona::client
