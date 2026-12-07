// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal dynamic-loader hooks for the Linux GTK3 + WebKitGTK native window (exposed for unit tests).
#pragma once

#include <string>

#include "client/window/window.h"

namespace tona::client::window::detail {

using GtkWidget = void;
using GtkWindow = void;
using GtkContainer = void;
using WebKitWebView = void;
using GCallback = void (*)();

struct GtkWebKitApi {
    int (*gtk_init_check)(int* argc, char*** argv) = nullptr;
    GtkWidget* (*gtk_window_new)(int type) = nullptr;
    void (*gtk_window_set_title)(GtkWindow* window, const char* title) = nullptr;
    void (*gtk_window_set_icon_name)(GtkWindow* window, const char* name) = nullptr;
    void (*gtk_window_set_default_size)(GtkWindow* window, int width, int height) = nullptr;
    void (*gtk_widget_set_size_request)(GtkWidget* widget, int width, int height) = nullptr;
    void (*gtk_container_add)(GtkContainer* container, GtkWidget* widget) = nullptr;
    void (*gtk_widget_show_all)(GtkWidget* widget) = nullptr;
    void (*gtk_main)() = nullptr;
    void (*gtk_main_quit)() = nullptr;
    void (*g_set_prgname)(const char* prgname) = nullptr;
    GtkWidget* (*webkit_web_view_new)() = nullptr;
    void (*webkit_web_view_load_uri)(WebKitWebView* web_view, const char* uri) = nullptr;
    unsigned long (*g_signal_connect_data)(void* instance, const char* detailed_signal, GCallback c_handler, void* data,
                                           void* destroy_data, int connect_flags) = nullptr;
};

struct DynLoader {
    void* (*open_lib)(const char* name) = nullptr;
    void* (*find_sym)(void* handle, const char* name) = nullptr;
    void (*close_lib)(void* handle) = nullptr;
};

struct LoadedGtkWebKit {
    GtkWebKitApi api{};
    void* gtk_handle = nullptr;
    void* webkit_handle = nullptr;
    void* gobject_handle = nullptr;
    void* glib_handle = nullptr;
    DynLoader loader{};

    void close();
};

bool load_gtk_webkit(const DynLoader& loader, LoadedGtkWebKit& out, std::string& reason);
Result run_gtk_window(const GtkWebKitApi& api, const Spec& spec, std::string& reason);
DynLoader posix_dl_loader();

}  // namespace tona::client::window::detail
