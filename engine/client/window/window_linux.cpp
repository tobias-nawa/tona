// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Linux native WebView window: loads GTK 3 and WebKitGTK at runtime via dlopen with zero build-time dependencies.
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>
#include <string_view>

#include "client/window/window.h"
#include "client/window/window_linux_internal.h"
#include "client/window/window_linux_tray.h"

namespace tona::client::window::detail {

namespace {

template <typename Fn>
bool resolve_sym(const DynLoader& loader, void* handle, const char* name, Fn& dst, std::string& reason) {
    void* sym = loader.find_sym(handle, name);
    if (sym == nullptr) {
        reason = std::string("missing symbol ") + name;
        return false;
    }
    dst = reinterpret_cast<Fn>(sym);
    return true;
}

template <typename Fn>
void resolve_optional_sym(const DynLoader& loader, void* handle, const char* name, Fn& dst) {
    if (handle == nullptr) return;
    if (void* sym = loader.find_sym(handle, name)) dst = reinterpret_cast<Fn>(sym);
}

bool load_gtk_symbols(const DynLoader& loader, void* gtk, GtkWebKitApi& api, std::string& reason) {
    const bool ok = resolve_sym(loader, gtk, "gtk_init_check", api.gtk_init_check, reason) &&
                    resolve_sym(loader, gtk, "gtk_window_new", api.gtk_window_new, reason) &&
                    resolve_sym(loader, gtk, "gtk_window_set_title", api.gtk_window_set_title, reason) &&
                    resolve_sym(loader, gtk, "gtk_window_set_default_size", api.gtk_window_set_default_size, reason) &&
                    resolve_sym(loader, gtk, "gtk_widget_set_size_request", api.gtk_widget_set_size_request, reason) &&
                    resolve_sym(loader, gtk, "gtk_container_add", api.gtk_container_add, reason) &&
                    resolve_sym(loader, gtk, "gtk_widget_show_all", api.gtk_widget_show_all, reason) &&
                    resolve_sym(loader, gtk, "gtk_main", api.gtk_main, reason) &&
                    resolve_sym(loader, gtk, "gtk_main_quit", api.gtk_main_quit, reason);
    if (ok) {
        resolve_optional_sym(loader, gtk, "gtk_widget_show", api.gtk_widget_show);
        resolve_optional_sym(loader, gtk, "gtk_window_deiconify", api.gtk_window_deiconify);
        resolve_optional_sym(loader, gtk, "gtk_window_present", api.gtk_window_present);
        resolve_optional_sym(loader, gtk, "gtk_window_set_icon_name", api.gtk_window_set_icon_name);
        resolve_optional_sym(loader, gtk, "gtk_show_uri_on_window", api.gtk_show_uri_on_window);
    }
    return ok;
}

bool load_webkit_symbols(const DynLoader& loader, LoadedGtkWebKit& out, std::string& reason) {
    void* wk = out.webkit_handle;
    auto& api = out.api;
    const bool ok =
        resolve_sym(loader, wk, "webkit_web_view_new", api.webkit_web_view_new, reason) &&
        resolve_sym(loader, wk, "webkit_web_view_load_uri", api.webkit_web_view_load_uri, reason) &&
        resolve_sym(loader, wk, "webkit_web_view_get_settings", api.webkit_web_view_get_settings, reason) &&
        resolve_sym(loader, wk, "webkit_settings_set_enable_developer_extras",
                    api.webkit_settings_set_enable_developer_extras, reason) &&
        resolve_sym(loader, wk, "webkit_policy_decision_use", api.webkit_policy_decision_use, reason) &&
        resolve_sym(loader, wk, "webkit_policy_decision_ignore", api.webkit_policy_decision_ignore, reason) &&
        resolve_sym(loader, wk, "webkit_navigation_policy_decision_get_navigation_action",
                    api.webkit_navigation_policy_decision_get_navigation_action, reason) &&
        resolve_sym(loader, wk, "webkit_navigation_action_get_request", api.webkit_navigation_action_get_request,
                    reason) &&
        resolve_sym(loader, wk, "webkit_uri_request_get_uri", api.webkit_uri_request_get_uri, reason);
    if (!ok) return false;
    void* gobj_src = out.gobject_handle != nullptr ? out.gobject_handle : out.gtk_handle;
    return resolve_sym(loader, gobj_src, "g_signal_connect_data", api.g_signal_connect_data, reason);
}

struct NavPolicyState {
    const GtkWebKitApi* api = nullptr;
    GtkWindow* win = nullptr;
    std::string allowed_origin;
};

void open_external_uri(const NavPolicyState& st, const char* uri) {
    if (uri == nullptr || uri[0] == '\0') return;
    if (st.api->gtk_show_uri_on_window != nullptr) {
        (void)st.api->gtk_show_uri_on_window(st.win, uri, 0, nullptr);
        return;
    }
    const pid_t pid = ::fork();
    if (pid == 0) {
        const pid_t grand = ::fork();
        if (grand == 0) {
            const char* argv[] = {"xdg-open", uri, nullptr};
            ::execvp("xdg-open", const_cast<char* const*>(argv));
            _exit(127);
        }
        _exit(0);
    }
    if (pid > 0) (void)::waitpid(pid, nullptr, 0);
}

const char* uri_from_action(const GtkWebKitApi& api, WebKitNavigationAction* action) {
    if (action == nullptr) return nullptr;
    WebKitURIRequest* req = api.webkit_navigation_action_get_request(action);
    return req != nullptr ? api.webkit_uri_request_get_uri(req) : nullptr;
}

int on_decide_policy(WebKitWebView* /*web_view*/, WebKitPolicyDecision* decision, int decision_type, void* user_data) {
    const auto* st = static_cast<const NavPolicyState*>(user_data);
    if (st == nullptr || st->api == nullptr || decision == nullptr) return 0;
    if (decision_type == kWebKitPolicyResponse) return 0;
    if (decision_type != kWebKitPolicyNavigationAction && decision_type != kWebKitPolicyNewWindowAction) {
        st->api->webkit_policy_decision_ignore(decision);
        return 1;
    }
    WebKitNavigationAction* action = st->api->webkit_navigation_policy_decision_get_navigation_action(decision);
    const char* uri = uri_from_action(*st->api, action);
    const NavAction act =
        uri != nullptr ? classify_navigation(std::string_view(uri), st->allowed_origin) : NavAction::Block;
    if (decision_type == kWebKitPolicyNavigationAction && act == NavAction::Allow) {
        st->api->webkit_policy_decision_use(decision);
        return 1;
    }
    if (act == NavAction::OpenExternal) open_external_uri(*st, uri);
    st->api->webkit_policy_decision_ignore(decision);
    return 1;
}

GtkWidget* on_create_webview(WebKitWebView* /*web_view*/, WebKitNavigationAction* action, void* user_data) {
    const auto* st = static_cast<const NavPolicyState*>(user_data);
    if (st == nullptr || st->api == nullptr) return nullptr;
    const char* uri = uri_from_action(*st->api, action);
    if (uri != nullptr && classify_navigation(std::string_view(uri), st->allowed_origin) == NavAction::OpenExternal) {
        open_external_uri(*st, uri);
    }
    return nullptr;
}

struct WindowDestroyState {
    const GtkWebKitApi* api = nullptr;
    LinuxTray* tray = nullptr;
};

void on_window_destroy(GtkWidget* /*win*/, void* user_data) {
    auto* st = static_cast<WindowDestroyState*>(user_data);
    if (st == nullptr) return;
    if (st->tray != nullptr) st->tray->stop();
    if (st->api != nullptr && st->api->gtk_main_quit != nullptr) st->api->gtk_main_quit();
}

void present_gtk_window(const GtkWebKitApi& api, GtkWidget* win) {
    if (win == nullptr) return;
    if (api.gtk_widget_show != nullptr) api.gtk_widget_show(win);
    if (api.gtk_window_deiconify != nullptr) api.gtk_window_deiconify(win);
    if (api.gtk_window_present != nullptr) api.gtk_window_present(win);
}

void* dl_open_now(const char* name) { return ::dlopen(name, RTLD_LAZY | RTLD_LOCAL); }

void* dl_find_sym(void* handle, const char* name) { return ::dlsym(handle, name); }

void dl_close_lib(void* handle) { ::dlclose(handle); }

}  // namespace

void LoadedGtkWebKit::close() {
    if (loader.close_lib == nullptr) return;
    if (glib_handle != nullptr) {
        loader.close_lib(glib_handle);
        glib_handle = nullptr;
    }
    if (gobject_handle != nullptr) {
        loader.close_lib(gobject_handle);
        gobject_handle = nullptr;
    }
    if (webkit_handle != nullptr) {
        loader.close_lib(webkit_handle);
        webkit_handle = nullptr;
    }
    if (gtk_handle != nullptr) {
        loader.close_lib(gtk_handle);
        gtk_handle = nullptr;
    }
}

DynLoader posix_dl_loader() { return {&dl_open_now, &dl_find_sym, &dl_close_lib}; }

bool load_gtk_webkit(const DynLoader& loader, LoadedGtkWebKit& out, std::string& reason) {
    out = LoadedGtkWebKit{};
    out.loader = loader;
    if (loader.open_lib == nullptr || loader.find_sym == nullptr) {
        reason = "dynamic loader unavailable";
        return false;
    }
    out.gtk_handle = loader.open_lib("libgtk-3.so.0");
    if (out.gtk_handle == nullptr) {
        reason = "GTK 3 (libgtk-3.so.0) not found";
        return false;
    }
    out.webkit_handle = loader.open_lib("libwebkit2gtk-4.1.so.0");
    if (out.webkit_handle == nullptr) out.webkit_handle = loader.open_lib("libwebkit2gtk-4.0.so.37");
    if (out.webkit_handle == nullptr) {
        out.close();
        reason = "WebKitGTK (libwebkit2gtk-4.1.so.0 or 4.0) not found";
        return false;
    }
    out.gobject_handle = loader.open_lib("libgobject-2.0.so.0");
    out.glib_handle = loader.open_lib("libglib-2.0.so.0");
    if (!load_gtk_symbols(loader, out.gtk_handle, out.api, reason) || !load_webkit_symbols(loader, out, reason)) {
        out.close();
        return false;
    }
    void* glib_src = out.glib_handle != nullptr ? out.glib_handle : out.gtk_handle;
    resolve_optional_sym(loader, glib_src, "g_set_prgname", out.api.g_set_prgname);
    return true;
}

Result run_gtk_window(const GtkWebKitApi& api, const Spec& spec, std::string& reason, const DynLoader* tray_loader) {
    if (!is_allowed_loopback_url(spec.url)) {
        reason = "URL is not an allowed loopback address";
        return Result::Failed;
    }
    const Spec s = clamp_spec(spec);
    // Match StartupWMClass=tona in tona.desktop on both X11 and Wayland.
    if (api.g_set_prgname != nullptr) api.g_set_prgname("tona");
    if (api.gtk_init_check(nullptr, nullptr) == 0) {
        reason = "GTK could not connect to the display";
        return Result::Unavailable;
    }
    // GTK_WINDOW_TOPLEVEL is 0 in GTK 3.
    GtkWidget* win = api.gtk_window_new(0);
    if (win == nullptr) {
        reason = "gtk_window_new returned null";
        return Result::Failed;
    }
    api.gtk_window_set_title(win, s.title.c_str());
    if (api.gtk_window_set_icon_name != nullptr) api.gtk_window_set_icon_name(win, "tona");
    api.gtk_window_set_default_size(win, s.width, s.height);
    api.gtk_widget_set_size_request(win, s.min_width, s.min_height);
    GtkWidget* view = api.webkit_web_view_new();
    if (view == nullptr) {
        reason = "webkit_web_view_new returned null";
        return Result::Failed;
    }
    if (WebKitSettings* settings = api.webkit_web_view_get_settings(view)) {
        api.webkit_settings_set_enable_developer_extras(settings, 0);
    }
    NavPolicyState policy{&api, win, s.url};
    api.g_signal_connect_data(view, "decide-policy", reinterpret_cast<GCallback>(&on_decide_policy), &policy, nullptr,
                              0);
    api.g_signal_connect_data(view, "create", reinterpret_cast<GCallback>(&on_create_webview), &policy, nullptr, 0);
    api.gtk_container_add(win, view);
    api.webkit_web_view_load_uri(view, s.url.c_str());
    LinuxTray tray;
    WindowDestroyState destroy_state{&api, &tray};
    api.g_signal_connect_data(win, "destroy", reinterpret_cast<GCallback>(&on_window_destroy), &destroy_state, nullptr,
                              0);
    api.gtk_widget_show_all(win);
    if (tray_loader != nullptr) {
        (void)tray.start(*tray_loader, [&api, win]() { present_gtk_window(api, win); });
    }
    api.gtk_main();
    tray.stop();
    return Result::Closed;
}

}  // namespace tona::client::window::detail

namespace tona::client::window {

Result open_native(const Spec& spec, std::string& reason) {
    reason.clear();
    if (!is_allowed_loopback_url(spec.url)) {
        reason = "URL is not an allowed loopback address";
        return Result::Failed;
    }
    if (!can_open_native(current_display_env())) {
        reason = "no graphical display (DISPLAY/WAYLAND_DISPLAY unset or TONA_APP_NO_WINDOW=1)";
        return Result::Unavailable;
    }
    const detail::DynLoader loader = detail::posix_dl_loader();
    detail::LoadedGtkWebKit loaded;
    if (!detail::load_gtk_webkit(loader, loaded, reason)) return Result::Unavailable;
    // Do not dlclose GTK/WebKit/GIO after initialization: GLib keeps static types and GDBus threads for process
    // lifetime.
    const detail::DynLoader tray_loader{loader.open_lib, loader.find_sym, nullptr};
    return detail::run_gtk_window(loaded.api, spec, reason, &tray_loader);
}

}  // namespace tona::client::window
