// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for native OS WebView window helpers: loopback URL allowlist, sizing, launch mode, and Linux dlopen
// loader.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "client/window/window.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"

#ifdef __linux__
#include "client/window/window_linux_internal.h"
#endif

using namespace tona::client::window;
using namespace tona::test;

namespace {

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) old_ = old;
        set_value(value);
    }

    ~ScopedEnv() { set_value(old_ ? old_->c_str() : nullptr); }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    static void set_env_impl(const char* name, const char* value) {
#ifdef _WIN32
        _putenv_s(name, value != nullptr ? value : "");
#else
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
#endif
    }

    void set_value(const char* value) const { set_env_impl(name_, value); }

    const char* name_;
    std::optional<std::string> old_;
};

void test_loopback_url_allowlist() {
    EXPECT(is_allowed_loopback_url("http://127.0.0.1:8667"));
    EXPECT(is_allowed_loopback_url("http://127.0.0.1:8667/"));
    EXPECT(is_allowed_loopback_url("http://127.0.0.1:8667/#token=sample"));
    EXPECT(is_allowed_loopback_url("http://127.0.0.1:8667/?mode=chat"));
    EXPECT(is_allowed_loopback_url("http://localhost:8667/#token=abc"));
    EXPECT(is_allowed_loopback_url("http://localhost:1"));
    EXPECT(is_allowed_loopback_url("http://127.0.0.1:65535/notes"));
    EXPECT(is_allowed_loopback_url("https://127.0.0.1:8667"));
    EXPECT(is_allowed_loopback_url("https://127.0.0.1:8667/"));
    EXPECT(is_allowed_loopback_url("https://127.0.0.1:8667/#token=sample"));
    EXPECT(is_allowed_loopback_url("https://localhost:8667/#token=abc"));

    EXPECT(!is_allowed_loopback_url(""));
    EXPECT(!is_allowed_loopback_url("https://example.com:8667/"));
    EXPECT(!is_allowed_loopback_url("https://192.168.1.10:8667/"));
    EXPECT(!is_allowed_loopback_url("https://127.0.0.1"));
    EXPECT(!is_allowed_loopback_url("file:///etc/passwd"));
    EXPECT(!is_allowed_loopback_url("javascript:alert(1)"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:/"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:0/"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:65536/"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:999999/"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:abc/"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:8667@evil.example/"));
    EXPECT(!is_allowed_loopback_url("http://localhost:8667.evil.example/"));
    EXPECT(!is_allowed_loopback_url("http://192.168.1.10:8667/"));
    EXPECT(!is_allowed_loopback_url("http://example.com:8667/"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:8667/ bad"));
    EXPECT(!is_allowed_loopback_url("http://127.0.0.1:8667/\n"));

    // Exact pinned origin checks (scheme + host + port)
    const std::string_view origin = "http://127.0.0.1:8667/#token=secret";
    EXPECT(is_same_loopback_origin("http://127.0.0.1:8667/chat", origin));
    EXPECT(is_same_loopback_origin("http://127.0.0.1:8667", origin));
    EXPECT(!is_same_loopback_origin("http://127.0.0.1:8662/", origin));
    EXPECT(!is_same_loopback_origin("http://localhost:8667/", origin));
    EXPECT(!is_same_loopback_origin("https://127.0.0.1:8667/", origin));
    EXPECT(!is_same_loopback_origin("file:///etc/passwd", origin));
    EXPECT(!is_same_loopback_origin("https://example.com/", origin));
    const std::string_view tls_origin = "https://127.0.0.1:8667/#token=secret";
    EXPECT(is_same_loopback_origin("https://127.0.0.1:8667/chat", tls_origin));
    EXPECT(!is_same_loopback_origin("http://127.0.0.1:8667/chat", tls_origin));
    EXPECT(!is_same_loopback_origin("https://localhost:8667/chat", tls_origin));
    EXPECT(!is_same_loopback_origin("https://example.com/", tls_origin));

    // Navigation classification: same origin & about:blank allowed, external http(s) opened externally, all else
    // blocked
    EXPECT(classify_navigation("http://127.0.0.1:8667/settings", origin) == NavAction::Allow);
    EXPECT(classify_navigation("about:blank", origin) == NavAction::Allow);
    EXPECT(classify_navigation("https://example.com/docs", origin) == NavAction::OpenExternal);
    EXPECT(classify_navigation("http://127.0.0.1:8662/status", origin) == NavAction::OpenExternal);
    EXPECT(classify_navigation("file:///etc/passwd", origin) == NavAction::Block);
    EXPECT(classify_navigation("javascript:alert(1)", origin) == NavAction::Block);
    EXPECT(classify_navigation("data:text/html,<script>", origin) == NavAction::Block);
    EXPECT(classify_navigation("", origin) == NavAction::Block);
}

void test_clamp_spec() {
    const Spec def = clamp_spec(Spec{.url = "http://127.0.0.1:8667/"});
    EXPECT(def.title == "tona");
    EXPECT(def.width == kDefaultWidth && def.height == kDefaultHeight);
    EXPECT(def.min_width == kDefaultMinWidth && def.min_height == kDefaultMinHeight);

    const Spec tiny = clamp_spec(Spec{
        .url = "http://127.0.0.1:8667/", .title = "", .width = 100, .height = 100, .min_width = 50, .min_height = 50});
    EXPECT(tiny.title == "tona");
    EXPECT(tiny.min_width == kMinWindowWidth && tiny.min_height == kMinWindowHeight);
    EXPECT(tiny.width == kMinWindowWidth && tiny.height == kMinWindowHeight);

    const Spec huge = clamp_spec(Spec{.url = "http://127.0.0.1:8667/",
                                      .title = "Tona",
                                      .width = 9999,
                                      .height = 9999,
                                      .min_width = 5000,
                                      .min_height = 5000});
    EXPECT(huge.title == "Tona");
    EXPECT(huge.width == kMaxWindowWidth && huge.height == kMaxWindowHeight);
    EXPECT(huge.min_width == kMaxWindowWidth && huge.min_height == kMaxWindowHeight);

    const Spec inverted = clamp_spec(
        Spec{.url = "http://127.0.0.1:8667/", .width = 400, .height = 500, .min_width = 600, .min_height = 700});
    EXPECT(inverted.width == 600 && inverted.height == 700);
}

void test_display_env_and_mode() {
    const DisplayEnv linux_x11{.is_linux = true, .has_display = true};
    const DisplayEnv linux_wl{.is_linux = true, .has_wayland = true};
    const DisplayEnv linux_headless{.is_linux = true};
    const DisplayEnv linux_suppressed{.is_linux = true, .has_display = true, .no_window_env = true};
    const DisplayEnv desktop_other{.is_linux = false};
    const DisplayEnv desktop_suppressed{.is_linux = false, .no_window_env = true};

    EXPECT(can_open_native(linux_x11));
    EXPECT(can_open_native(linux_wl));
    EXPECT(!can_open_native(linux_headless));
    EXPECT(!can_open_native(linux_suppressed));
    EXPECT(can_open_native(desktop_other));
    EXPECT(!can_open_native(desktop_suppressed));

    EXPECT(select_launch_mode({}, linux_x11) == LaunchMode::Native);
    EXPECT(select_launch_mode({"--port", "8668"}, linux_wl) == LaunchMode::Native);
    EXPECT(select_launch_mode({}, linux_headless) == LaunchMode::Browser);
    EXPECT(select_launch_mode({}, linux_suppressed) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"--browser"}, linux_x11) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"-browser", "--port", "8668"}, desktop_other) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"--open"}, linux_x11) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"--open=true"}, linux_x11) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"--no-open"}, linux_x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"-no-open"}, desktop_other) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--open=false"}, linux_x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--server-only"}, linux_x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--server-only", "--lan"}, desktop_other) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--server-only", "--browser"}, linux_x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--server-only", "--help"}, linux_x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"url"}, linux_x11) == LaunchMode::UrlOnly);
    EXPECT(select_launch_mode({"url", "--port", "8668"}, linux_x11) == LaunchMode::UrlOnly);
    EXPECT(select_launch_mode({"backup", "create", "--out", "/backups"}, linux_x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"--help"}, linux_x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"--browser", "-h"}, linux_x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"--version"}, linux_x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"-version"}, desktop_other) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"--server-only", "--version"}, linux_x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"--tls-cert", "c.pem", "--tls-key", "k.pem"}, linux_x11) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"--tls-cert=c.pem", "--tls-key=k.pem"}, desktop_other) == LaunchMode::Browser);
    EXPECT(select_launch_mode({"--server-only", "--tls-cert", "c.pem"}, linux_x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--no-open", "--tls-cert=c.pem"}, linux_x11) == LaunchMode::Headless);
}

void test_parse_sign_in_line() {
    const auto ok = parse_sign_in_line("Sign in: http://127.0.0.1:8667/#token=abc123\r\n");
    EXPECT(ok.has_value() && *ok == "http://127.0.0.1:8667/#token=abc123");

    const auto spaces = parse_sign_in_line("Sign in:   http://localhost:8668/#token=xyz  \n");
    EXPECT(spaces.has_value() && *spaces == "http://localhost:8668/#token=xyz");

    const auto tls_ip = parse_sign_in_line("Sign in: https://127.0.0.1:8667/#token=tls123\r\n");
    EXPECT(tls_ip.has_value() && *tls_ip == "https://127.0.0.1:8667/#token=tls123");

    const auto tls_host = parse_sign_in_line("Sign in: https://localhost:8667/#token=tls456\n");
    EXPECT(tls_host.has_value() && *tls_host == "https://localhost:8667/#token=tls456");

    EXPECT(!parse_sign_in_line("tona-app on http://127.0.0.1:8667, engine http://127.0.0.1:8662\n").has_value());
    EXPECT(!parse_sign_in_line("Sign in: https://evil.example/#token=abc\n").has_value());
    EXPECT(!parse_sign_in_line("Sign in: \n").has_value());
}

void test_open_native_guards() {
    std::string reason;
    EXPECT(open_native(Spec{.url = "https://example.com/"}, reason) == Result::Failed);
    EXPECT(!reason.empty());

    {
        ScopedEnv no_win("TONA_APP_NO_WINDOW", "1");
        EXPECT(current_display_env().no_window_env);
        reason.clear();
        EXPECT(open_native(Spec{.url = "http://127.0.0.1:8667/#token=test"}, reason) == Result::Unavailable);
        EXPECT(!reason.empty());
    }
    {
        ScopedEnv no_win("TONA_APP_NO_WINDOW", "0");
        EXPECT(!current_display_env().no_window_env);
    }
}

#ifdef __linux__

struct FakeGtkState {
    int init_result = 1;
    bool fail_window = false;
    bool fail_view = false;
    std::string title;
    std::string icon_name;
    std::string prgname;
    int width = 0;
    int height = 0;
    int min_width = 0;
    int min_height = 0;
    std::string uri;
    std::string signal;
    std::vector<std::string> signals;
    int dev_extras = -1;
    bool showed = false;
    bool ran_main = false;
    int dummy_win = 1;
    int dummy_view = 2;
    int dummy_settings = 3;
    int dummy_decision = 4;
    int dummy_action = 5;
    int dummy_req = 6;
    std::string nav_uri;
    int policy_uses = 0;
    int policy_ignores = 0;
    std::vector<std::string> external_uris;
    using DecideFn = int (*)(void*, void*, int, void*);
    using CreateFn = void* (*)(void*, void*, void*);
    DecideFn decide_cb = nullptr;
    void* decide_data = nullptr;
    CreateFn create_cb = nullptr;
    void* create_data = nullptr;
    bool probe_policy_in_main = false;
};

FakeGtkState* g_fake = nullptr;

int fake_gtk_init_check(int*, char***) { return g_fake->init_result; }
void* fake_gtk_window_new(int) { return g_fake->fail_window ? nullptr : &g_fake->dummy_win; }
void fake_gtk_window_set_title(void*, const char* title) { g_fake->title = title; }
void fake_gtk_window_set_icon_name(void*, const char* name) { g_fake->icon_name = name; }
void fake_g_set_prgname(const char* name) { g_fake->prgname = name; }
void fake_gtk_window_set_default_size(void*, int w, int h) {
    g_fake->width = w;
    g_fake->height = h;
}
void fake_gtk_widget_set_size_request(void*, int w, int h) {
    g_fake->min_width = w;
    g_fake->min_height = h;
}
void fake_gtk_container_add(void*, void*) {}
void fake_gtk_widget_show_all(void*) { g_fake->showed = true; }
int fake_gtk_show_uri_on_window(void*, const char* uri, uint32_t, void**) {
    g_fake->external_uris.emplace_back(uri);
    return 1;
}
void fake_gtk_main() {
    g_fake->ran_main = true;
    if (!g_fake->probe_policy_in_main || g_fake->decide_cb == nullptr || g_fake->create_cb == nullptr) return;
    g_fake->nav_uri = "http://127.0.0.1:8667/chat";
    (void)g_fake->decide_cb(&g_fake->dummy_view, &g_fake->dummy_decision, detail::kWebKitPolicyNavigationAction,
                            g_fake->decide_data);
    g_fake->nav_uri = "https://example.com/";
    (void)g_fake->decide_cb(&g_fake->dummy_view, &g_fake->dummy_decision, detail::kWebKitPolicyNavigationAction,
                            g_fake->decide_data);
    g_fake->nav_uri = "file:///etc/passwd";
    (void)g_fake->decide_cb(&g_fake->dummy_view, &g_fake->dummy_decision, detail::kWebKitPolicyNavigationAction,
                            g_fake->decide_data);
    g_fake->nav_uri = "http://127.0.0.1:8662/status";
    (void)g_fake->decide_cb(&g_fake->dummy_view, &g_fake->dummy_decision, detail::kWebKitPolicyNavigationAction,
                            g_fake->decide_data);
    g_fake->nav_uri = "https://external.example/";
    (void)g_fake->create_cb(&g_fake->dummy_view, &g_fake->dummy_action, g_fake->create_data);
    g_fake->nav_uri = "file:///etc/shadow";
    (void)g_fake->create_cb(&g_fake->dummy_view, &g_fake->dummy_action, g_fake->create_data);
}
void fake_gtk_main_quit() {}
void* fake_webkit_web_view_new() { return g_fake->fail_view ? nullptr : &g_fake->dummy_view; }
void fake_webkit_web_view_load_uri(void*, const char* uri) { g_fake->uri = uri; }
void* fake_webkit_web_view_get_settings(void*) { return &g_fake->dummy_settings; }
void fake_webkit_settings_set_enable_developer_extras(void*, int enabled) { g_fake->dev_extras = enabled; }
void fake_webkit_policy_decision_use(void*) { g_fake->policy_uses++; }
void fake_webkit_policy_decision_ignore(void*) { g_fake->policy_ignores++; }
void* fake_webkit_nav_action(void*) { return &g_fake->dummy_action; }
void* fake_webkit_action_req(void*) { return &g_fake->dummy_req; }
const char* fake_webkit_req_uri(void*) { return g_fake->nav_uri.c_str(); }
unsigned long fake_g_signal_connect_data(void*, const char* sig, detail::GCallback cb, void* data, void*, int) {
    g_fake->signal = sig;
    g_fake->signals.emplace_back(sig);
    if (std::string_view(sig) == "decide-policy") {
        g_fake->decide_cb = reinterpret_cast<FakeGtkState::DecideFn>(cb);
        g_fake->decide_data = data;
    } else if (std::string_view(sig) == "create") {
        g_fake->create_cb = reinterpret_cast<FakeGtkState::CreateFn>(cb);
        g_fake->create_data = data;
    }
    return 1;
}

struct FakeDlState {
    bool allow_gtk = true;
    bool allow_webkit41 = true;
    bool allow_webkit40 = true;
    bool allow_gobject = true;
    bool allow_glib = true;
    std::string missing_sym{};
    int closes = 0;
    int h_gtk = 1;
    int h_webkit = 2;
    int h_gobject = 3;
    int h_glib = 4;
};

FakeDlState* g_dl = nullptr;

void* fake_open_lib(const char* name) {
    const std::string_view sv(name);
    if (sv == "libgtk-3.so.0") return g_dl->allow_gtk ? &g_dl->h_gtk : nullptr;
    if (sv == "libwebkit2gtk-4.1.so.0") return g_dl->allow_webkit41 ? &g_dl->h_webkit : nullptr;
    if (sv == "libwebkit2gtk-4.0.so.37") return g_dl->allow_webkit40 ? &g_dl->h_webkit : nullptr;
    if (sv == "libgobject-2.0.so.0") return g_dl->allow_gobject ? &g_dl->h_gobject : nullptr;
    if (sv == "libglib-2.0.so.0") return g_dl->allow_glib ? &g_dl->h_glib : nullptr;
    return nullptr;
}

void* fake_find_sym(void*, const char* name) {
    const std::string_view sv(name);
    if (sv == g_dl->missing_sym) return nullptr;
    struct SymEntry {
        std::string_view name;
        void* fn;
    };
    static const SymEntry kSyms[] = {
        {"gtk_init_check", reinterpret_cast<void*>(&fake_gtk_init_check)},
        {"gtk_window_new", reinterpret_cast<void*>(&fake_gtk_window_new)},
        {"gtk_window_set_title", reinterpret_cast<void*>(&fake_gtk_window_set_title)},
        {"gtk_window_set_icon_name", reinterpret_cast<void*>(&fake_gtk_window_set_icon_name)},
        {"gtk_window_set_default_size", reinterpret_cast<void*>(&fake_gtk_window_set_default_size)},
        {"gtk_widget_set_size_request", reinterpret_cast<void*>(&fake_gtk_widget_set_size_request)},
        {"gtk_container_add", reinterpret_cast<void*>(&fake_gtk_container_add)},
        {"gtk_widget_show_all", reinterpret_cast<void*>(&fake_gtk_widget_show_all)},
        {"gtk_main", reinterpret_cast<void*>(&fake_gtk_main)},
        {"gtk_main_quit", reinterpret_cast<void*>(&fake_gtk_main_quit)},
        {"gtk_show_uri_on_window", reinterpret_cast<void*>(&fake_gtk_show_uri_on_window)},
        {"webkit_web_view_new", reinterpret_cast<void*>(&fake_webkit_web_view_new)},
        {"webkit_web_view_load_uri", reinterpret_cast<void*>(&fake_webkit_web_view_load_uri)},
        {"webkit_web_view_get_settings", reinterpret_cast<void*>(&fake_webkit_web_view_get_settings)},
        {"webkit_settings_set_enable_developer_extras",
         reinterpret_cast<void*>(&fake_webkit_settings_set_enable_developer_extras)},
        {"webkit_policy_decision_use", reinterpret_cast<void*>(&fake_webkit_policy_decision_use)},
        {"webkit_policy_decision_ignore", reinterpret_cast<void*>(&fake_webkit_policy_decision_ignore)},
        {"webkit_navigation_policy_decision_get_navigation_action", reinterpret_cast<void*>(&fake_webkit_nav_action)},
        {"webkit_navigation_action_get_request", reinterpret_cast<void*>(&fake_webkit_action_req)},
        {"webkit_uri_request_get_uri", reinterpret_cast<void*>(&fake_webkit_req_uri)},
        {"g_signal_connect_data", reinterpret_cast<void*>(&fake_g_signal_connect_data)},
        {"g_set_prgname", reinterpret_cast<void*>(&fake_g_set_prgname)},
    };
    for (const SymEntry& e : kSyms) {
        if (e.name == sv) return e.fn;
    }
    return nullptr;
}

void fake_close_lib(void*) { g_dl->closes++; }

void test_linux_loader_paths() {
    detail::DynLoader loader{&fake_open_lib, &fake_find_sym, &fake_close_lib};
    detail::LoadedGtkWebKit loaded;
    std::string reason;

    EXPECT(!detail::load_gtk_webkit(detail::DynLoader{}, loaded, reason));

    FakeDlState dl;
    g_dl = &dl;
    dl.allow_gtk = false;
    EXPECT(!detail::load_gtk_webkit(loader, loaded, reason));
    EXPECT(reason.contains("GTK 3"));

    dl = FakeDlState{.allow_webkit41 = false, .allow_webkit40 = false};
    EXPECT(!detail::load_gtk_webkit(loader, loaded, reason));
    EXPECT(reason.contains("WebKitGTK") && dl.closes == 1);

    // Fallback to libwebkit2gtk-4.0.so.37 and g_signal_connect_data/g_set_prgname from gtk_handle when gobject/glib
    // absent
    dl = FakeDlState{.allow_webkit41 = false, .allow_gobject = false, .allow_glib = false};
    EXPECT(detail::load_gtk_webkit(loader, loaded, reason));
    loaded.close();
    EXPECT(dl.closes == 2);

    // Missing symbol fails cleanly and closes all opened handles
    dl = FakeDlState{.missing_sym = "webkit_web_view_load_uri"};
    EXPECT(!detail::load_gtk_webkit(loader, loaded, reason));
    EXPECT(reason.contains("webkit_web_view_load_uri") && dl.closes == 4);

    // Full load + fake GTK lifecycle
    dl = FakeDlState{};
    EXPECT(detail::load_gtk_webkit(loader, loaded, reason));
    FakeGtkState gtk;
    g_fake = &gtk;

    EXPECT(detail::run_gtk_window(loaded.api, Spec{.url = "https://bad.example/"}, reason) == Result::Failed);

    gtk.init_result = 0;
    EXPECT(detail::run_gtk_window(loaded.api, Spec{.url = "http://127.0.0.1:8667/"}, reason) == Result::Unavailable);

    gtk.init_result = 1;
    gtk.fail_window = true;
    EXPECT(detail::run_gtk_window(loaded.api, Spec{.url = "http://127.0.0.1:8667/"}, reason) == Result::Failed);

    gtk.fail_window = false;
    gtk.fail_view = true;
    EXPECT(detail::run_gtk_window(loaded.api, Spec{.url = "http://127.0.0.1:8667/"}, reason) == Result::Failed);

    gtk.fail_view = false;
    gtk.probe_policy_in_main = true;
    EXPECT(detail::run_gtk_window(loaded.api, Spec{.url = "http://127.0.0.1:8667/#token=xyz"}, reason) ==
           Result::Closed);
    EXPECT(gtk.title == "tona" && gtk.icon_name == "tona" && gtk.prgname == "tona");
    EXPECT(gtk.width == 1200 && gtk.height == 800);
    EXPECT(gtk.min_width == 420 && gtk.min_height == 560);
    EXPECT(gtk.uri == "http://127.0.0.1:8667/#token=xyz" && gtk.signal == "destroy");
    EXPECT(gtk.dev_extras == 0);
    EXPECT(gtk.policy_uses == 1 && gtk.policy_ignores == 3);
    EXPECT(gtk.external_uris.size() == 3 && gtk.external_uris[0] == "https://example.com/" &&
           gtk.external_uris[1] == "http://127.0.0.1:8662/status" &&
           gtk.external_uris[2] == "https://external.example/");
    EXPECT(gtk.showed && gtk.ran_main);
    loaded.close();
    g_fake = nullptr;
    g_dl = nullptr;
}

void test_linux_real_dlopen_smoke() {
    // Exercise posix_dl_loader() on hosts with GTK 3 and WebKitGTK installed; skipped cleanly in minimal containers.
    detail::LoadedGtkWebKit real;
    std::string reason;
    // The constructors of GTK and WebKit allocate in the system libraries (glib) and are unloaded again; the leak
    // report cannot name an owner in our code for them.
    [[maybe_unused]] const tona::test::ScopedLeakCheckOff system_libraries;
    const bool loaded = detail::load_gtk_webkit(detail::posix_dl_loader(), real, reason);
    if (loaded) {
        EXPECT(real.api.gtk_init_check != nullptr && real.api.gtk_window_new != nullptr);
        EXPECT(real.api.webkit_web_view_new != nullptr && real.api.webkit_web_view_load_uri != nullptr);
        EXPECT(real.api.g_signal_connect_data != nullptr);
        real.close();
    } else {
        EXPECT(!reason.empty());
    }
}

#endif

}  // namespace

int main() {
    return run("client_window", [] {
        test_loopback_url_allowlist();
        test_clamp_spec();
        test_display_env_and_mode();
        test_parse_sign_in_line();
        test_open_native_guards();
#ifdef __linux__
        test_linux_loader_paths();
        test_linux_real_dlopen_smoke();
#endif
    });
}
