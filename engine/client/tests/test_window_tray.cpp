// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the Linux StatusNotifierItem (SNI) D-Bus tray icon loader, XML, callbacks, and teardown.
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "testing/sanitizer.h"
#include "testing/test_support.h"

#ifdef __linux__
#include "client/window/window_linux_internal.h"
#include "client/window/window_linux_tray.h"
#endif

using namespace tona::test;

namespace {

#ifdef __linux__
using namespace tona::client::window;
using namespace tona::client::window::detail;

struct FakeVariant {
    std::string kind;
    std::string value;
};

struct FakeGioState {
    bool allow_gio = true;
    std::string missing_sym;
    bool fail_bus = false;
    bool fail_xml = false;
    bool fail_reg = false;
    int dummy_gio = 1;
    int dummy_conn = 2;
    int dummy_node = 3;
    int dummy_iface = 4;
    int dummy_err = 5;
    int dummy_inv = 6;
    GClosure method_closure{};
    GClosure prop_closure{};
    int closure_count = 0;
    int errors_freed = 0;
    int unregs = 0;
    int node_unrefs = 0;
    int obj_unrefs = 0;
    int lib_closes = 0;
    int returns = 0;
    std::string reg_path;
    std::string call_bus;
    std::string call_path;
    std::string call_iface;
    std::string call_method;
    int call_flags = -1;
    std::string call_arg;
    std::vector<FakeVariant> variants;
    const FakeVariant* last_set_variant = nullptr;
};

FakeGioState* g_gio = nullptr;

void* fake_gio_open(const char* name) {
    if (std::string_view(name) == "libgio-2.0.so.0" && g_gio->allow_gio) return &g_gio->dummy_gio;
    return nullptr;
}

void fake_gio_close(void*) { g_gio->lib_closes++; }

GDBusConnection* fake_bus_get_sync(int bus_type, GCancellable*, GError** err) {
    EXPECT(bus_type == kGBusTypeSession);
    if (g_gio->fail_bus) {
        if (err != nullptr) *err = &g_gio->dummy_err;
        return nullptr;
    }
    return &g_gio->dummy_conn;
}

GDBusNodeInfo* fake_node_new_xml(const char* xml, GError** err) {
    EXPECT(xml != nullptr && std::string_view(xml).contains("org.kde.StatusNotifierItem"));
    if (g_gio->fail_xml) {
        if (err != nullptr) *err = &g_gio->dummy_err;
        return nullptr;
    }
    return &g_gio->dummy_node;
}

GDBusInterfaceInfo* fake_node_lookup(GDBusNodeInfo*, const char* name) {
    return std::string_view(name) == "org.kde.StatusNotifierItem" ? &g_gio->dummy_iface : nullptr;
}

void fake_node_unref(GDBusNodeInfo*) { g_gio->node_unrefs++; }

const char* fake_unique_name(GDBusConnection*) { return ":1.42"; }

template <typename... Rest>
unsigned int fake_reg_closures(GDBusConnection*, const char* path, GDBusInterfaceInfo*, GClosure*, GClosure*,
                               Rest... rest) {
    auto tail = std::make_tuple(rest...);
    GError** err = std::get<1>(tail);
    g_gio->reg_path = path != nullptr ? path : "";
    if (g_gio->fail_reg) {
        if (err != nullptr) *err = &g_gio->dummy_err;
        return 0;
    }
    return 7;
}

int fake_unreg_object(GDBusConnection*, unsigned int id) {
    EXPECT(id == 7);
    g_gio->unregs++;
    return 1;
}

template <typename... Rest>
void fake_dbus_call(GDBusConnection*, const char* bus, const char* path, const char* iface, const char* method,
                    Rest... rest) {
    auto tail = std::make_tuple(rest...);
    GVariant* params = std::get<0>(tail);
    const int flags = std::get<2>(tail);
    g_gio->call_bus = bus != nullptr ? bus : "";
    g_gio->call_path = path != nullptr ? path : "";
    g_gio->call_iface = iface != nullptr ? iface : "";
    g_gio->call_method = method != nullptr ? method : "";
    g_gio->call_flags = flags;
    if (params != nullptr) g_gio->call_arg = static_cast<const FakeVariant*>(params)->value;
}

void fake_inv_return(GDBusMethodInvocation*, GVariant*) { g_gio->returns++; }

GClosure* fake_closure_new(unsigned int sz, void* data) {
    EXPECT(sz == sizeof(GClosure));
    GClosure* out = g_gio->closure_count == 0 ? &g_gio->method_closure : &g_gio->prop_closure;
    g_gio->closure_count++;
    out->data = data;
    return out;
}

void fake_closure_set_marshal(GClosure* c, GClosureMarshal m) { c->marshal = m; }

void fake_closure_unref(GClosure*) {}

const char* fake_val_get_string(const GValue* v) { return static_cast<const char*>(v->data[0].v_pointer); }

void* fake_val_get_object(const GValue* v) { return v->data[0].v_pointer; }

void fake_val_set_variant(GValue*, GVariant* var) { g_gio->last_set_variant = static_cast<const FakeVariant*>(var); }

GVariant* push_var(std::string kind, std::string val) {
    g_gio->variants.push_back({std::move(kind), std::move(val)});
    return &g_gio->variants.back();
}

GVariant* fake_var_string(const char* s) { return push_var("s", s != nullptr ? s : ""); }
GVariant* fake_var_obj_path(const char* s) { return push_var("o", s != nullptr ? s : ""); }
GVariant* fake_var_bool(int v) { return push_var("b", v != 0 ? "true" : "false"); }
GVariant* fake_var_u32(uint32_t v) { return push_var("u", std::to_string(v)); }

GVariant* fake_var_tuple(GVariant* const* children, size_t n) {
    std::string joined;
    for (size_t i = 0; i < n; ++i) joined += static_cast<const FakeVariant*>(children[i])->value;
    return push_var("tuple", joined);
}

void fake_obj_unref(void*) { g_gio->obj_unrefs++; }
void fake_err_free(GError*) { g_gio->errors_freed++; }

void* fake_gio_sym(void*, const char* name) {
    const std::string_view sv(name);
    if (sv == g_gio->missing_sym) return nullptr;
    struct Entry {
        std::string_view name;
        void* fn;
    };
    using RegFn = decltype(GioTrayApi{}.g_dbus_connection_register_object_with_closures);
    using CallFn = decltype(GioTrayApi{}.g_dbus_connection_call);
    const RegFn reg_fn = &fake_reg_closures<GClosure*, GError**>;
    const CallFn call_fn =
        &fake_dbus_call<GVariant*, const GVariantType*, int, int, GCancellable*, GAsyncReadyCallback, void*>;
    static const Entry kSyms[] = {
        {"g_bus_get_sync", reinterpret_cast<void*>(&fake_bus_get_sync)},
        {"g_dbus_node_info_new_for_xml", reinterpret_cast<void*>(&fake_node_new_xml)},
        {"g_dbus_node_info_lookup_interface", reinterpret_cast<void*>(&fake_node_lookup)},
        {"g_dbus_node_info_unref", reinterpret_cast<void*>(&fake_node_unref)},
        {"g_dbus_connection_get_unique_name", reinterpret_cast<void*>(&fake_unique_name)},
        {"g_dbus_connection_register_object_with_closures2", reinterpret_cast<void*>(reg_fn)},
        {"g_dbus_connection_register_object_with_closures", reinterpret_cast<void*>(reg_fn)},
        {"g_dbus_connection_unregister_object", reinterpret_cast<void*>(&fake_unreg_object)},
        {"g_dbus_connection_call", reinterpret_cast<void*>(call_fn)},
        {"g_dbus_method_invocation_return_value", reinterpret_cast<void*>(&fake_inv_return)},
        {"g_closure_new_simple", reinterpret_cast<void*>(&fake_closure_new)},
        {"g_closure_set_marshal", reinterpret_cast<void*>(&fake_closure_set_marshal)},
        {"g_closure_unref", reinterpret_cast<void*>(&fake_closure_unref)},
        {"g_value_get_string", reinterpret_cast<void*>(&fake_val_get_string)},
        {"g_value_get_object", reinterpret_cast<void*>(&fake_val_get_object)},
        {"g_value_set_variant", reinterpret_cast<void*>(&fake_val_set_variant)},
        {"g_variant_new_string", reinterpret_cast<void*>(&fake_var_string)},
        {"g_variant_new_object_path", reinterpret_cast<void*>(&fake_var_obj_path)},
        {"g_variant_new_boolean", reinterpret_cast<void*>(&fake_var_bool)},
        {"g_variant_new_uint32", reinterpret_cast<void*>(&fake_var_u32)},
        {"g_variant_new_tuple", reinterpret_cast<void*>(&fake_var_tuple)},
        {"g_object_unref", reinterpret_cast<void*>(&fake_obj_unref)},
        {"g_error_free", reinterpret_cast<void*>(&fake_err_free)},
    };
    for (const Entry& e : kSyms) {
        if (e.name == sv) return e.fn;
    }
    return nullptr;
}

GValue make_str_val(const char* s) {
    GValue v{};
    v.data[0].v_pointer = const_cast<char*>(s);
    return v;
}

GValue make_obj_val(void* obj) {
    GValue v{};
    v.data[0].v_pointer = obj;
    return v;
}

void test_sni_xml_and_abi() {
    const std::string_view xml = sni_introspection_xml();
    for (const std::string_view token :
         {"org.kde.StatusNotifierItem", "Activate", "SecondaryActivate", "ContextMenu", "Scroll", "Category", "Id",
          "Title", "Status", "IconName", "ItemIsMenu", "WindowId", "Menu"}) {
        EXPECT(xml.contains(token));
    }
    EXPECT(sizeof(GClosure) == 4 * sizeof(void*));
    EXPECT(offsetof(GClosure, data) == 2 * sizeof(void*));
    EXPECT(sizeof(GValue) >= sizeof(size_t) + 2 * sizeof(uint64_t));
}

void test_linux_tray_dlopen_failures() {
    const DynLoader loader{&fake_gio_open, &fake_gio_sym, &fake_gio_close};

    LinuxTray tray;
    EXPECT(!tray.start(DynLoader{}, nullptr));
    EXPECT(!tray.active());

    FakeGioState st;
    g_gio = &st;
    st.allow_gio = false;
    EXPECT(!tray.start(loader, nullptr) && !tray.active());
    EXPECT(st.lib_closes == 0);

    st = FakeGioState{};
    st.missing_sym = "g_bus_get_sync";
    EXPECT(!tray.start(loader, nullptr) && !tray.active());
    EXPECT(st.lib_closes == 1);
    g_gio = nullptr;
}

void test_linux_tray_dbus_failures() {
    const DynLoader loader{&fake_gio_open, &fake_gio_sym, &fake_gio_close};
    LinuxTray tray;

    FakeGioState st;
    g_gio = &st;
    st.fail_bus = true;
    EXPECT(!tray.start(loader, nullptr) && !tray.active());
    EXPECT(st.errors_freed == 1 && st.lib_closes == 1);

    st = FakeGioState{};
    st.fail_xml = true;
    EXPECT(!tray.start(loader, nullptr) && !tray.active());
    EXPECT(st.errors_freed == 1 && st.obj_unrefs == 1 && st.lib_closes == 1);

    st = FakeGioState{};
    st.fail_reg = true;
    EXPECT(!tray.start(loader, nullptr) && !tray.active());
    EXPECT(st.errors_freed == 1 && st.node_unrefs == 1 && st.obj_unrefs == 1 && st.lib_closes == 1);
    g_gio = nullptr;
}

void test_linux_tray_properties_methods_and_teardown() {
    const DynLoader loader{&fake_gio_open, &fake_gio_sym, &fake_gio_close};
    FakeGioState st;
    st.variants.reserve(64);
    g_gio = &st;

    int activates = 0;
    {
        LinuxTray tray;
        EXPECT(tray.start(loader, [&]() { activates++; }));
        EXPECT(tray.active());
        EXPECT(st.reg_path == "/StatusNotifierItem");
        EXPECT(st.call_bus == "org.kde.StatusNotifierWatcher");
        EXPECT(st.call_path == "/StatusNotifierWatcher");
        EXPECT(st.call_iface == "org.kde.StatusNotifierWatcher");
        EXPECT(st.call_method == "RegisterStatusNotifierItem");
        EXPECT(st.call_flags == kGDbusCallFlagsNoAutoStart);
        EXPECT(st.call_arg == ":1.42");

        const std::map<std::string, std::pair<std::string, std::string>> expected_props = {
            {"Category", {"s", "ApplicationStatus"}},
            {"Id", {"s", "tona"}},
            {"Title", {"s", "Tona"}},
            {"Status", {"s", "Active"}},
            {"IconName", {"s", "tona"}},
            {"ItemIsMenu", {"b", "false"}},
            {"WindowId", {"u", "0"}},
            {"Menu", {"o", "/NO_DBUSMENU"}},
        };
        for (const auto& [prop, want] : expected_props) {
            st.last_set_variant = nullptr;
            GValue ret{};
            const GValue params[5] = {{}, {}, {}, {}, make_str_val(prop.c_str())};
            st.prop_closure.marshal(&st.prop_closure, &ret, 5, params, nullptr, nullptr);
            EXPECT(st.last_set_variant != nullptr);
            EXPECT(st.last_set_variant->kind == want.first && st.last_set_variant->value == want.second);
        }
        st.last_set_variant = nullptr;
        GValue ret{};
        const GValue unknown_params[5] = {{}, {}, {}, {}, make_str_val("NoSuchProp")};
        st.prop_closure.marshal(&st.prop_closure, &ret, 5, unknown_params, nullptr, nullptr);
        EXPECT(st.last_set_variant == nullptr);

        for (const char* method : {"Activate", "SecondaryActivate", "ContextMenu", "Scroll"}) {
            const GValue mparams[7] = {{}, {}, {}, {}, make_str_val(method), {}, make_obj_val(&st.dummy_inv)};
            st.method_closure.marshal(&st.method_closure, nullptr, 7, mparams, nullptr, nullptr);
        }
        EXPECT(activates == 3 && st.returns == 4);
        tray.stop();
        tray.stop();  // idempotent
    }
    EXPECT(st.unregs == 1 && st.node_unrefs == 1 && st.obj_unrefs == 1 && st.lib_closes == 1);
    g_gio = nullptr;
}

void test_linux_real_gio_xml_smoke() {
    // Parse our actual SNI introspection XML with the host's real libgio-2.0.so.0 when installed.
    [[maybe_unused]] const tona::test::ScopedLeakCheckOff system_libraries;
    GioTrayApi api{};
    void* handle = nullptr;
    const DynLoader loader = posix_dl_loader();
    if (!load_gio_tray_api(loader, api, handle)) return;
    GError* err = nullptr;
    GDBusNodeInfo* info = api.g_dbus_node_info_new_for_xml(sni_introspection_xml(), &err);
    EXPECT(err == nullptr && info != nullptr);
    if (info != nullptr) {
        EXPECT(api.g_dbus_node_info_lookup_interface(info, "org.kde.StatusNotifierItem") != nullptr);
        api.g_dbus_node_info_unref(info);
    }
    if (err != nullptr) api.g_error_free(err);
    loader.close_lib(handle);
}

struct FakePresentGtk {
    int win = 1;
    int view = 2;
    int shown = 0;
    int deiconified = 0;
    int presented = 0;
    int quit_calls = 0;
    void (*destroy_cb)(void*, void*) = nullptr;
    void* destroy_data = nullptr;
};

FakePresentGtk* g_pgtk = nullptr;

int pgtk_init(int*, char***) { return 1; }
void* pgtk_win_new(int) { return &g_pgtk->win; }
void pgtk_noop_str(void*, const char*) {}
void pgtk_noop_sz(void*, int, int) {}
void pgtk_noop_add(void*, void*) {}
void pgtk_show(void* w) {
    if (w == &g_pgtk->win) g_pgtk->shown++;
}
void pgtk_deiconify(void* w) {
    if (w == &g_pgtk->win) g_pgtk->deiconified++;
}
void pgtk_present(void* w) {
    if (w == &g_pgtk->win) g_pgtk->presented++;
}
void pgtk_show_all(void*) {}
void pgtk_quit() { g_pgtk->quit_calls++; }
void* pgtk_view_new() { return &g_pgtk->view; }
void* pgtk_settings(void*) { return nullptr; }
unsigned long pgtk_connect(void*, const char* sig, GCallback cb, void* data, void*, int) {
    if (std::string_view(sig) == "destroy") {
        g_pgtk->destroy_cb = reinterpret_cast<void (*)(void*, void*)>(cb);
        g_pgtk->destroy_data = data;
    }
    return 1;
}
void pgtk_main() {
    // Simulate a tray Activate D-Bus call while gtk_main() is running, then window destroy.
    const GValue mparams[7] = {{}, {}, {}, {}, make_str_val("Activate"), {}, make_obj_val(&g_gio->dummy_inv)};
    g_gio->method_closure.marshal(&g_gio->method_closure, nullptr, 7, mparams, nullptr, nullptr);
    if (g_pgtk->destroy_cb != nullptr) g_pgtk->destroy_cb(&g_pgtk->win, g_pgtk->destroy_data);
}

void test_run_gtk_window_tray_integration() {
    FakeGioState gio;
    gio.variants.reserve(32);
    g_gio = &gio;
    FakePresentGtk pgtk;
    g_pgtk = &pgtk;

    GtkWebKitApi api{};
    api.gtk_init_check = &pgtk_init;
    api.gtk_window_new = &pgtk_win_new;
    api.gtk_window_set_title = &pgtk_noop_str;
    api.gtk_window_set_default_size = &pgtk_noop_sz;
    api.gtk_widget_set_size_request = &pgtk_noop_sz;
    api.gtk_container_add = &pgtk_noop_add;
    api.gtk_widget_show = &pgtk_show;
    api.gtk_widget_show_all = &pgtk_show_all;
    api.gtk_window_deiconify = &pgtk_deiconify;
    api.gtk_window_present = &pgtk_present;
    api.gtk_main = &pgtk_main;
    api.gtk_main_quit = &pgtk_quit;
    api.webkit_web_view_new = &pgtk_view_new;
    api.webkit_web_view_load_uri = &pgtk_noop_str;
    api.webkit_web_view_get_settings = &pgtk_settings;
    api.g_signal_connect_data = &pgtk_connect;

    const DynLoader loader{&fake_gio_open, &fake_gio_sym, &fake_gio_close};
    std::string reason;
    EXPECT(run_gtk_window(api, Spec{.url = "http://127.0.0.1:8667/#token=ok"}, reason, &loader) == Result::Closed);
    EXPECT(pgtk.shown == 1 && pgtk.deiconified == 1 && pgtk.presented == 1 && pgtk.quit_calls == 1);
    EXPECT(gio.unregs == 1 && gio.node_unrefs == 1 && gio.obj_unrefs == 1 && gio.lib_closes == 1);
    g_pgtk = nullptr;
    g_gio = nullptr;
}
#endif

}  // namespace

int main() {
    return run("client_window_tray", [] {
#ifdef __linux__
        test_sni_xml_and_abi();
        test_linux_tray_dlopen_failures();
        test_linux_tray_dbus_failures();
        test_linux_tray_properties_methods_and_teardown();
        test_run_gtk_window_tray_integration();
        test_linux_real_gio_xml_smoke();
#endif
    });
}
