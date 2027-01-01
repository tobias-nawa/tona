// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Linux StatusNotifierItem (SNI) D-Bus tray icon loaded at runtime via dlopen(libgio-2.0.so.0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>

#include "client/window/window_linux_internal.h"

namespace tona::client::window::detail {

using GDBusConnection = void;
using GDBusNodeInfo = void;
using GDBusInterfaceInfo = void;
using GDBusMethodInvocation = void;
using GVariant = void;
using GVariantType = void;
using GCancellable = void;
using GError = void;
using GAsyncReadyCallback = void (*)(void* source, void* res, void* user_data);

// Exact ABI layout of GLib GValue (/usr/include/glib-2.0/gobject/gvalue.h).
struct GValue {
    size_t g_type = 0;
    union {
        int v_int;
        unsigned int v_uint;
        long v_long;
        unsigned long v_ulong;
        int64_t v_int64;
        uint64_t v_uint64;
        float v_float;
        double v_double;
        void* v_pointer;
    } data[2] = {};
};

struct GClosure;

// Exact ABI signature of GClosureMarshal (/usr/include/glib-2.0/gobject/gclosure.h).
using GClosureMarshal = void (*)(GClosure* closure, GValue* return_value, unsigned int n_param_values,
                                 const GValue* param_values, void* invocation_hint, void* marshal_data);

// Exact ABI layout of GLib GClosure (/usr/include/glib-2.0/gobject/gclosure.h).
struct GClosure {
    uint32_t bitfields = 0;
    GClosureMarshal marshal = nullptr;
    void* data = nullptr;
    void* notifiers = nullptr;
};

// GBusType::G_BUS_TYPE_SESSION from gioenums.h.
inline constexpr int kGBusTypeSession = 2;
// GDBusCallFlags::G_DBUS_CALL_FLAGS_NO_AUTO_START from gioenums.h.
inline constexpr int kGDbusCallFlagsNoAutoStart = 1;
// Async watcher registration timeout so a missing or stalled host never delays window display.
inline constexpr int kSniRegisterTimeoutMs = 2000;

struct GioTrayApi {
    GDBusConnection* (*g_bus_get_sync)(int bus_type, GCancellable* cancellable, GError** error) = nullptr;
    GDBusNodeInfo* (*g_dbus_node_info_new_for_xml)(const char* xml, GError** error) = nullptr;
    GDBusInterfaceInfo* (*g_dbus_node_info_lookup_interface)(GDBusNodeInfo* info, const char* name) = nullptr;
    void (*g_dbus_node_info_unref)(GDBusNodeInfo* info) = nullptr;
    const char* (*g_dbus_connection_get_unique_name)(GDBusConnection* conn) = nullptr;
    unsigned int (*g_dbus_connection_register_object_with_closures)(GDBusConnection* conn, const char* object_path,
                                                                    GDBusInterfaceInfo* interface_info,
                                                                    GClosure* method_call_closure,
                                                                    GClosure* get_property_closure,
                                                                    GClosure* set_property_closure,
                                                                    GError** error) = nullptr;
    int (*g_dbus_connection_unregister_object)(GDBusConnection* conn, unsigned int registration_id) = nullptr;
    void (*g_dbus_connection_call)(GDBusConnection* conn, const char* bus_name, const char* object_path,
                                   const char* interface_name, const char* method_name, GVariant* parameters,
                                   const GVariantType* reply_type, int flags, int timeout_msec,
                                   GCancellable* cancellable, GAsyncReadyCallback callback, void* user_data) = nullptr;
    void (*g_dbus_method_invocation_return_value)(GDBusMethodInvocation* invocation, GVariant* parameters) = nullptr;
    GClosure* (*g_closure_new_simple)(unsigned int sizeof_closure, void* data) = nullptr;
    void (*g_closure_set_marshal)(GClosure* closure, GClosureMarshal marshal) = nullptr;
    void (*g_closure_unref)(GClosure* closure) = nullptr;
    const char* (*g_value_get_string)(const GValue* value) = nullptr;
    void* (*g_value_get_object)(const GValue* value) = nullptr;
    void (*g_value_set_variant)(GValue* value, GVariant* variant) = nullptr;
    GVariant* (*g_variant_new_string)(const char* value) = nullptr;
    GVariant* (*g_variant_new_object_path)(const char* object_path) = nullptr;
    GVariant* (*g_variant_new_boolean)(int value) = nullptr;
    GVariant* (*g_variant_new_uint32)(uint32_t value) = nullptr;
    GVariant* (*g_variant_new_tuple)(GVariant* const* children, size_t n_children) = nullptr;
    void (*g_object_unref)(void* object) = nullptr;
    void (*g_error_free)(GError* error) = nullptr;
};

// Null-terminated D-Bus introspection XML for org.kde.StatusNotifierItem exported at /StatusNotifierItem.
const char* sni_introspection_xml();

// Resolve required GIO/GObject/GLib symbols from libgio-2.0.so.0 via `loader`.
bool load_gio_tray_api(const DynLoader& loader, GioTrayApi& api, void*& gio_handle);

// Build a GVariant for an SNI property name, or nullptr when unknown.
GVariant* make_sni_property(const GioTrayApi& api, std::string_view name);

// RAII owner for a Linux StatusNotifierItem session D-Bus registration. Fails silently when GIO or D-Bus is absent.
class LinuxTray {
public:
    LinuxTray() = default;
    ~LinuxTray() { stop(); }

    LinuxTray(const LinuxTray&) = delete;
    LinuxTray& operator=(const LinuxTray&) = delete;

    bool start(const DynLoader& loader, std::function<void()> on_activate);
    void stop();
    bool active() const { return reg_id_ != 0; }

private:
    static void on_method_marshal(GClosure* closure, GValue* return_value, unsigned int n_param_values,
                                  const GValue* param_values, void* invocation_hint, void* marshal_data);
    static void on_property_marshal(GClosure* closure, GValue* return_value, unsigned int n_param_values,
                                    const GValue* param_values, void* invocation_hint, void* marshal_data);
    void handle_method(std::string_view method, GDBusMethodInvocation* invocation);
    void free_error(GError*& err) const;

    DynLoader loader_{};
    GioTrayApi api_{};
    void* gio_handle_ = nullptr;
    GDBusConnection* conn_ = nullptr;
    GDBusNodeInfo* node_info_ = nullptr;
    unsigned int reg_id_ = 0;
    std::function<void()> on_activate_;
};

}  // namespace tona::client::window::detail
