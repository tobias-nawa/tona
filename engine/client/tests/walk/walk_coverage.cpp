// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/tests/walk/walk_coverage.h"

#include <set>

#include "client/views/view.h"

namespace tona::walk {

using namespace tona::client;

namespace {

// The state of the server as the Start page tells it (the order of view.cpp: content() and status_badge())
enum class ServerKind { FirstStart, Restarting, Down, RemoteDown, Loading, LoadFailed, Unloaded, Running };
enum class UpdateKind { None, Checking, Downloading, Ready, Security, Failed };

// No default in the switches: a new enumerator is a compile error (-Wswitch, -Werror) until it is named here
std::string name_of(Tab t) {
    switch (t) {
        case Tab::Start:
            return "tab start";
        case Tab::Models:
            return "tab models";
        case Tab::Agents:
            return "tab agents";
        case Tab::Settings:
            return "tab settings";
    }
    return "";
}
std::string name_of(Modal m) {
    switch (m) {
        case Modal::None:
            return "no dialog";
        case Modal::Help:
            return "dialog help";
        case Modal::Close:
            return "dialog close";
        case Modal::Confirm:
            return "dialog question";
        case Modal::Policy:
            return "dialog use policy";
    }
    return "";
}
std::string name_of(Ask a) {
    switch (a) {
        case Ask::None:
            return "no question";
        case Ask::SwitchModel:
            return "question switch";
        case Ask::Restart:
            return "question restart";
        case Ask::Update:
            return "question update";
        case Ask::Remove:
            return "question remove";
        case Ask::StopServer:
            return "question stop";
        case Ask::Download:
            return "question download";
        case Ask::Recommendation:
            return "question recommendation";
        case Ask::LeaveSettings:
            return "question leave settings";
    }
    return "";
}
std::string name_of(PolicyView::State p) {
    switch (p) {
        case PolicyView::State::Loading:
            return "policy loading";
        case PolicyView::State::Failed:
            return "policy failed";
        case PolicyView::State::Ready:
            return "policy ready";
    }
    return "";
}
std::string name_of(ServerKind k) {
    switch (k) {
        case ServerKind::FirstStart:
            return "server first start";
        case ServerKind::Restarting:
            return "server restarting";
        case ServerKind::Down:
            return "server down";
        case ServerKind::RemoteDown:
            return "server remote down";
        case ServerKind::Loading:
            return "server loading";
        case ServerKind::LoadFailed:
            return "server load failed";
        case ServerKind::Unloaded:
            return "server unloaded";
        case ServerKind::Running:
            return "server running";
    }
    return "";
}
std::string name_of(UpdateKind k) {
    switch (k) {
        case UpdateKind::None:
            return "update none";
        case UpdateKind::Checking:
            return "update checking";
        case UpdateKind::Downloading:
            return "update downloading";
        case UpdateKind::Ready:
            return "update ready";
        case UpdateKind::Security:
            return "update security";
        case UpdateKind::Failed:
            return "update failed";
    }
    return "";
}

constexpr Tab kTabs[] = {Tab::Start, Tab::Models, Tab::Agents, Tab::Settings};
constexpr Modal kModals[] = {Modal::None, Modal::Help, Modal::Close, Modal::Confirm, Modal::Policy};
constexpr Ask kAsks[] = {Ask::SwitchModel, Ask::Restart, Ask::Update, Ask::Remove, Ask::StopServer, Ask::Download};
constexpr PolicyView::State kPolicies[] = {PolicyView::State::Loading, PolicyView::State::Failed,
                                           PolicyView::State::Ready};
constexpr ServerKind kServers[] = {ServerKind::FirstStart, ServerKind::Restarting, ServerKind::Down,
                                   ServerKind::RemoteDown, ServerKind::Loading,    ServerKind::LoadFailed,
                                   ServerKind::Unloaded,   ServerKind::Running};
constexpr UpdateKind kUpdates[] = {UpdateKind::None,  UpdateKind::Checking, UpdateKind::Downloading,
                                   UpdateKind::Ready, UpdateKind::Security, UpdateKind::Failed};

static_assert(std::size(kTabs) == (size_t)Tab::Settings + 1);
static_assert(std::size(kModals) == (size_t)Modal::Policy + 1);
static_assert(std::size(kAsks) == (size_t)Ask::Download);
static_assert(std::size(kPolicies) == (size_t)PolicyView::State::Failed + 1);
static_assert(std::size(kServers) == (size_t)ServerKind::Running + 1);
static_assert(std::size(kUpdates) == (size_t)UpdateKind::Failed + 1);

ServerKind server_kind(const UiState& s) {
    if (nothing_installed(s)) return ServerKind::FirstStart;
    if (!s.server.up) {
        if (restarting(s)) return ServerKind::Restarting;
        return s.local ? ServerKind::Down : ServerKind::RemoteDown;
    }
    if (s.server.unloaded) return ServerKind::Unloaded;
    if (s.server.loading()) return ServerKind::Loading;
    return s.server.error.empty() ? ServerKind::Running : ServerKind::LoadFailed;
}

UpdateKind update_kind(const UiState& s) {
    const UpdateInfo& u = s.update;
    if (u.failed) return UpdateKind::Failed;
    if (u.downloading) return UpdateKind::Downloading;
    if (u.available) return u.security ? UpdateKind::Security : UpdateKind::Ready;
    return u.checking ? UpdateKind::Checking : UpdateKind::None;
}

template <class E, size_t N>
void require(const std::set<std::string>& seen, const E (&all)[N], test::screen::Findings& out) {
    for (const E& e : all)
        if (!seen.contains(name_of(e))) out.push_back("screen list: no screen reaches \"" + name_of(e) + "\"");
}

}  // namespace

test::screen::Findings check_screen_list(const std::vector<Screen>& screens, const std::vector<UiState>& reached) {
    test::screen::Findings out;
    std::set<std::string> seen, paths;
    for (size_t i = 0; i < screens.size(); i++) {
        if (!paths.insert(screens[i].path).second) out.push_back("screen list: \"" + screens[i].path + "\" twice");
        const UiState& s = reached[i];
        seen.insert(name_of(s.tab)), seen.insert(name_of(s.modal)), seen.insert(name_of(s.ask));
        seen.insert(name_of(server_kind(s))), seen.insert(name_of(update_kind(s)));
        if (s.modal == Modal::Policy) seen.insert(name_of(s.policy.state));
        if (s.modal == Modal::Help) seen.insert("help of " + name_of(s.tab));
    }
    require(seen, kTabs, out);
    require(seen, kModals, out);
    require(seen, kAsks, out);
    require(seen, kPolicies, out);
    require(seen, kServers, out);
    require(seen, kUpdates, out);
    for (const Tab t : kTabs)
        if (!seen.contains("help of " + name_of(t)))
            out.push_back("screen list: no help page of \"" + name_of(t) + "\"");
    return out;
}

}  // namespace tona::walk
