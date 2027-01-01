// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Linux StatusNotifierItem (SNI) tray icon over session D-Bus via runtime-loaded libgio-2.0.so.0.
#include "client/window/window_linux_tray.h"

#include <utility>

namespace tona::client::window::detail {

namespace {

constexpr const char* kSniInterface = "org.kde.StatusNotifierItem";
constexpr const char* kSniObjectPath = "/StatusNotifierItem";
constexpr const char* kWatcherBusName = "org.kde.StatusNotifierWatcher";
constexpr const char* kWatcherObjectPath = "/StatusNotifierWatcher";
constexpr const char* kWatcherInterface = "org.kde.StatusNotifierWatcher";

constexpr const char* kSniXml =
    "<node>"
    "  <interface name='org.kde.StatusNotifierItem'>"
    "    <method name='ContextMenu'>"
    "      <arg name='x' type='i' direction='in'/>"
    "      <arg name='y' type='i' direction='in'/>"
    "    </method>"
    "    <method name='Activate'>"
    "      <arg name='x' type='i' direction='in'/>"
    "      <arg name='y' type='i' direction='in'/>"
    "    </method>"
    "    <method name='SecondaryActivate'>"
    "      <arg name='x' type='i' direction='in'/>"
    "      <arg name='y' type='i' direction='in'/>"
    "    </method>"
    "    <method name='Scroll'>"
    "      <arg name='delta' type='i' direction='in'/>"
    "      <arg name='orientation' type='s' direction='in'/>"
    "    </method>"
    "    <property name='Category' type='s' access='read'/>"
    "    <property name='Id' type='s' access='read'/>"
    "    <property name='Title' type='s' access='read'/>"
    "    <property name='Status' type='s' access='read'/>"
    "    <property name='WindowId' type='u' access='read'/>"
    "    <property name='IconName' type='s' access='read'/>"
    "    <property name='ItemIsMenu' type='b' access='read'/>"
    "    <property name='Menu' type='o' access='read'/>"
    "  </interface>"
    "</node>";

template <typename Fn>
bool resolve_gio_sym(const DynLoader& loader, void* handle, const char* name, Fn& dst) {
    void* sym = loader.find_sym(handle, name);
    if (sym == nullptr) return false;
    dst = reinterpret_cast<Fn>(sym);
    return true;
}

bool load_core_dbus_syms(const DynLoader& loader, void* gio, GioTrayApi& api) {
    const bool has_reg = resolve_gio_sym(loader, gio, "g_dbus_connection_register_object_with_closures2",
                                         api.g_dbus_connection_register_object_with_closures) ||
                         resolve_gio_sym(loader, gio, "g_dbus_connection_register_object_with_closures",
                                         api.g_dbus_connection_register_object_with_closures);
    return has_reg && resolve_gio_sym(loader, gio, "g_bus_get_sync", api.g_bus_get_sync) &&
           resolve_gio_sym(loader, gio, "g_dbus_node_info_new_for_xml", api.g_dbus_node_info_new_for_xml) &&
           resolve_gio_sym(loader, gio, "g_dbus_node_info_lookup_interface", api.g_dbus_node_info_lookup_interface) &&
           resolve_gio_sym(loader, gio, "g_dbus_node_info_unref", api.g_dbus_node_info_unref) &&
           resolve_gio_sym(loader, gio, "g_dbus_connection_get_unique_name", api.g_dbus_connection_get_unique_name) &&
           resolve_gio_sym(loader, gio, "g_dbus_connection_unregister_object",
                           api.g_dbus_connection_unregister_object) &&
           resolve_gio_sym(loader, gio, "g_dbus_connection_call", api.g_dbus_connection_call) &&
           resolve_gio_sym(loader, gio, "g_dbus_method_invocation_return_value",
                           api.g_dbus_method_invocation_return_value);
}

bool load_value_and_closure_syms(const DynLoader& loader, void* gio, GioTrayApi& api) {
    return resolve_gio_sym(loader, gio, "g_closure_new_simple", api.g_closure_new_simple) &&
           resolve_gio_sym(loader, gio, "g_closure_set_marshal", api.g_closure_set_marshal) &&
           resolve_gio_sym(loader, gio, "g_closure_unref", api.g_closure_unref) &&
           resolve_gio_sym(loader, gio, "g_value_get_string", api.g_value_get_string) &&
           resolve_gio_sym(loader, gio, "g_value_get_object", api.g_value_get_object) &&
           resolve_gio_sym(loader, gio, "g_value_set_variant", api.g_value_set_variant) &&
           resolve_gio_sym(loader, gio, "g_variant_new_string", api.g_variant_new_string) &&
           resolve_gio_sym(loader, gio, "g_variant_new_object_path", api.g_variant_new_object_path) &&
           resolve_gio_sym(loader, gio, "g_variant_new_boolean", api.g_variant_new_boolean) &&
           resolve_gio_sym(loader, gio, "g_variant_new_uint32", api.g_variant_new_uint32) &&
           resolve_gio_sym(loader, gio, "g_variant_new_tuple", api.g_variant_new_tuple) &&
           resolve_gio_sym(loader, gio, "g_object_unref", api.g_object_unref) &&
           resolve_gio_sym(loader, gio, "g_error_free", api.g_error_free);
}

}  // namespace

const char* sni_introspection_xml() { return kSniXml; }

bool load_gio_tray_api(const DynLoader& loader, GioTrayApi& api, void*& gio_handle) {
    api = GioTrayApi{};
    gio_handle = nullptr;
    if (loader.open_lib == nullptr || loader.find_sym == nullptr) return false;
    gio_handle = loader.open_lib("libgio-2.0.so.0");
    if (gio_handle == nullptr) return false;
    if (load_core_dbus_syms(loader, gio_handle, api) && load_value_and_closure_syms(loader, gio_handle, api)) {
        return true;
    }
    if (loader.close_lib != nullptr) loader.close_lib(gio_handle);
    gio_handle = nullptr;
    api = GioTrayApi{};
    return false;
}

GVariant* make_sni_property(const GioTrayApi& api, std::string_view name) {
    if (name == "Category") return api.g_variant_new_string("ApplicationStatus");
    if (name == "Id") return api.g_variant_new_string("tona");
    if (name == "Title") return api.g_variant_new_string("Tona");
    if (name == "Status") return api.g_variant_new_string("Active");
    if (name == "IconName") return api.g_variant_new_string("tona");
    if (name == "ItemIsMenu") return api.g_variant_new_boolean(0);
    if (name == "WindowId") return api.g_variant_new_uint32(0);
    if (name == "Menu") return api.g_variant_new_object_path("/NO_DBUSMENU");
    return nullptr;
}

void LinuxTray::free_error(GError*& err) const {
    if (err != nullptr && api_.g_error_free != nullptr) api_.g_error_free(err);
    err = nullptr;
}

void LinuxTray::handle_method(std::string_view method, GDBusMethodInvocation* invocation) {
    if ((method == "Activate" || method == "SecondaryActivate" || method == "ContextMenu") && on_activate_) {
        on_activate_();
    }
    if (invocation != nullptr && api_.g_dbus_method_invocation_return_value != nullptr) {
        api_.g_dbus_method_invocation_return_value(invocation, nullptr);
    }
}

void LinuxTray::on_method_marshal(GClosure* closure, GValue* /*return_value*/, unsigned int n_param_values,
                                  const GValue* param_values, void* /*invocation_hint*/, void* /*marshal_data*/) {
    if (closure == nullptr || closure->data == nullptr || param_values == nullptr || n_param_values < 7) return;
    auto* self = static_cast<LinuxTray*>(closure->data);
    // GDBus method-call closure params: [0]conn [1]sender [2]path [3]iface [4]method [5]params [6]invocation.
    const char* method = self->api_.g_value_get_string(&param_values[4]);
    auto* invocation = static_cast<GDBusMethodInvocation*>(self->api_.g_value_get_object(&param_values[6]));
    self->handle_method(method != nullptr ? std::string_view(method) : std::string_view{}, invocation);
}

void LinuxTray::on_property_marshal(GClosure* closure, GValue* return_value, unsigned int n_param_values,
                                    const GValue* param_values, void* /*invocation_hint*/, void* /*marshal_data*/) {
    if (closure == nullptr || closure->data == nullptr || return_value == nullptr || param_values == nullptr ||
        n_param_values < 5) {
        return;
    }
    auto* self = static_cast<LinuxTray*>(closure->data);
    // GDBus get-property closure params: [0]conn [1]sender [2]path [3]iface [4]property_name.
    const char* prop = self->api_.g_value_get_string(&param_values[4]);
    if (prop == nullptr) return;
    if (GVariant* val = make_sni_property(self->api_, std::string_view(prop))) {
        self->api_.g_value_set_variant(return_value, val);
    }
}

bool LinuxTray::start(const DynLoader& loader, std::function<void()> on_activate) {
    stop();
    loader_ = loader;
    if (!load_gio_tray_api(loader_, api_, gio_handle_)) return false;
    on_activate_ = std::move(on_activate);

    GError* err = nullptr;
    conn_ = api_.g_bus_get_sync(kGBusTypeSession, nullptr, &err);
    free_error(err);
    if (conn_ == nullptr) return stop(), false;

    const char* unique_name = api_.g_dbus_connection_get_unique_name(conn_);
    if (unique_name == nullptr || unique_name[0] == '\0') return stop(), false;

    node_info_ = api_.g_dbus_node_info_new_for_xml(kSniXml, &err);
    free_error(err);
    if (node_info_ == nullptr) return stop(), false;

    GDBusInterfaceInfo* iface = api_.g_dbus_node_info_lookup_interface(node_info_, kSniInterface);
    if (iface == nullptr) return stop(), false;

    GClosure* method_closure = api_.g_closure_new_simple(static_cast<unsigned int>(sizeof(GClosure)), this);
    GClosure* prop_closure = api_.g_closure_new_simple(static_cast<unsigned int>(sizeof(GClosure)), this);
    if (method_closure == nullptr || prop_closure == nullptr) {
        if (method_closure != nullptr) api_.g_closure_unref(method_closure);
        if (prop_closure != nullptr) api_.g_closure_unref(prop_closure);
        return stop(), false;
    }
    api_.g_closure_set_marshal(method_closure, &LinuxTray::on_method_marshal);
    api_.g_closure_set_marshal(prop_closure, &LinuxTray::on_property_marshal);

    reg_id_ = api_.g_dbus_connection_register_object_with_closures(conn_, kSniObjectPath, iface, method_closure,
                                                                   prop_closure, nullptr, &err);
    free_error(err);
    if (reg_id_ == 0) return stop(), false;

    GVariant* service_arg = api_.g_variant_new_string(unique_name);
    GVariant* params = service_arg != nullptr ? api_.g_variant_new_tuple(&service_arg, 1) : nullptr;
    if (params != nullptr) {
        api_.g_dbus_connection_call(conn_, kWatcherBusName, kWatcherObjectPath, kWatcherInterface,
                                    "RegisterStatusNotifierItem", params, nullptr, kGDbusCallFlagsNoAutoStart,
                                    kSniRegisterTimeoutMs, nullptr, nullptr, nullptr);
    }
    return true;
}

void LinuxTray::stop() {
    on_activate_ = nullptr;
    if (conn_ != nullptr && reg_id_ != 0 && api_.g_dbus_connection_unregister_object != nullptr) {
        (void)api_.g_dbus_connection_unregister_object(conn_, reg_id_);
        reg_id_ = 0;
    }
    if (node_info_ != nullptr && api_.g_dbus_node_info_unref != nullptr) {
        api_.g_dbus_node_info_unref(node_info_);
        node_info_ = nullptr;
    }
    if (conn_ != nullptr && api_.g_object_unref != nullptr) {
        api_.g_object_unref(conn_);
        conn_ = nullptr;
    }
    if (gio_handle_ != nullptr && loader_.close_lib != nullptr) {
        loader_.close_lib(gio_handle_);
        gio_handle_ = nullptr;
    }
    api_ = GioTrayApi{};
    loader_ = DynLoader{};
}

}  // namespace tona::client::window::detail
