// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows native WebView window: Win32 window hosting the pre-installed Microsoft Edge WebView2 Runtime.
#include <windows.h>

// Keep <windows.h> above COM headers so clang-format does not reorder them
#include <objbase.h>
#include <unknwn.h>

#include <cstdint>
#include <string>

#include "client/window/window.h"

namespace tona::client::window {

namespace {

// Minimal COM vtable declarations for the Microsoft Edge WebView2 ABI (avoids shipping WebView2.h or
// WebView2Loader.dll).
struct ICoreWebView2;
struct ICoreWebView2Controller;
struct ICoreWebView2Environment;

struct ICoreWebView2CreateCoreWebView2ControllerCompletedHandler : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Invoke(HRESULT result, ICoreWebView2Controller* created_controller) = 0;
};

struct ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Invoke(HRESULT result, ICoreWebView2Environment* created_environment) = 0;
};

struct ICoreWebView2Environment : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateCoreWebView2Controller(
        HWND parent_window, ICoreWebView2CreateCoreWebView2ControllerCompletedHandler* handler) = 0;
};

struct ICoreWebView2 : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_Settings(IUnknown** settings) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Source(LPWSTR* uri) = 0;
    virtual HRESULT STDMETHODCALLTYPE Navigate(LPCWSTR uri) = 0;
};

// Vtable order matches Microsoft WebView2.h IID {4d00c0d1-9434-4eb6-8078-8697a560334f}.
struct ICoreWebView2Controller : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_IsVisible(BOOL* is_visible) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsVisible(BOOL is_visible) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Bounds(RECT* bounds) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_Bounds(RECT bounds) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ZoomFactor(double* zoom) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_ZoomFactor(double zoom) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_ZoomFactorChanged(IUnknown* handler, int64_t* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_ZoomFactorChanged(int64_t token) = 0;
    virtual HRESULT STDMETHODCALLTYPE SetBoundsAndZoomFactor(RECT bounds, double zoom) = 0;
    virtual HRESULT STDMETHODCALLTYPE MoveFocus(int reason) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_MoveFocusRequested(IUnknown* handler, int64_t* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_MoveFocusRequested(int64_t token) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_GotFocus(IUnknown* handler, int64_t* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_GotFocus(int64_t token) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_LostFocus(IUnknown* handler, int64_t* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_LostFocus(int64_t token) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_AcceleratorKeyPressed(IUnknown* handler, int64_t* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_AcceleratorKeyPressed(int64_t token) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ParentWindow(HWND* parent) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_ParentWindow(HWND parent) = 0;
    virtual HRESULT STDMETHODCALLTYPE NotifyParentWindowPositionChanged() = 0;
    virtual HRESULT STDMETHODCALLTYPE Close() = 0;
    virtual HRESULT STDMETHODCALLTYPE get_CoreWebView2(ICoreWebView2** webview) = 0;
};

constexpr GUID kIidEnvHandler = {0x4e8a3389, 0xc9d8, 0x4bd2, {0xb6, 0xb5, 0x12, 0x4f, 0xee, 0x6c, 0xc1, 0x4d}};
constexpr GUID kIidCtrlHandler = {0x6c4819f3, 0xc9b7, 0x4260, {0x81, 0x27, 0xc9, 0xf5, 0xbd, 0xe7, 0xf6, 0x8c}};

using CreateEnvPublicFn = HRESULT(STDAPICALLTYPE*)(PCWSTR browser_folder, PCWSTR user_data_folder, IUnknown* options,
                                                   ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler* handler);
using CreateEnvInternalFn =
    HRESULT(STDAPICALLTYPE*)(bool check_running, int runtime_type, PCWSTR user_data_folder, IUnknown* options,
                             ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler* handler);

struct WebViewLoader {
    HMODULE module = nullptr;
    CreateEnvPublicFn create_public = nullptr;
    CreateEnvInternalFn create_internal = nullptr;
};

struct WindowState {
    HWND hwnd = nullptr;
    ICoreWebView2Controller* controller = nullptr;
    std::wstring url;
    int min_width = kDefaultMinWidth;
    int min_height = kDefaultMinHeight;
    bool ready = false;
    bool init_failed = false;
    std::string error;
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::wstring read_reg_string(HKEY root, const wchar_t* subkey, const wchar_t* name) {
    DWORD type = 0;
    DWORD bytes = 0;
    if (RegGetValueW(root, subkey, name, RRF_RT_REG_SZ, &type, nullptr, &bytes) != ERROR_SUCCESS || bytes == 0) {
        return {};
    }
    std::wstring buf((bytes / sizeof(wchar_t)) + 1, L'\0');
    DWORD actual = static_cast<DWORD>(buf.size() * sizeof(wchar_t));
    if (RegGetValueW(root, subkey, name, RRF_RT_REG_SZ, &type, buf.data(), &actual) != ERROR_SUCCESS) return {};
    while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
    return buf;
}

std::wstring env_wide(const wchar_t* name) {
    const DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
    if (n == 0) return {};
    std::wstring out(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, out.data(), n);
    out.resize(got);
    return out;
}

std::wstring find_embedded_webview_dll() {
    constexpr const wchar_t* kMachineKey =
        L"SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
    constexpr const wchar_t* kUserKey =
        L"Software\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
#if defined(_M_ARM64)
    constexpr const wchar_t* kArch = L"arm64";
#else
    constexpr const wchar_t* kArch = L"x64";
#endif
    const std::wstring machine_pv = read_reg_string(HKEY_LOCAL_MACHINE, kMachineKey, L"pv");
    if (!machine_pv.empty()) {
        const std::wstring pf86 = env_wide(L"ProgramFiles(x86)");
        if (!pf86.empty()) {
            const std::wstring dll = pf86 + L"\\Microsoft\\EdgeWebView\\Application\\" + machine_pv + L"\\EBWebView\\" +
                                     kArch + L"\\EmbeddedBrowserWebView.dll";
            if (GetFileAttributesW(dll.c_str()) != INVALID_FILE_ATTRIBUTES) return dll;
        }
    }
    const std::wstring user_pv = read_reg_string(HKEY_CURRENT_USER, kUserKey, L"pv");
    if (!user_pv.empty()) {
        const std::wstring local = env_wide(L"LocalAppData");
        if (!local.empty()) {
            const std::wstring dll = local + L"\\Microsoft\\EdgeWebView\\Application\\" + user_pv + L"\\EBWebView\\" +
                                     kArch + L"\\EmbeddedBrowserWebView.dll";
            if (GetFileAttributesW(dll.c_str()) != INVALID_FILE_ATTRIBUTES) return dll;
        }
    }
    return {};
}

bool load_webview2(WebViewLoader& out, std::string& reason) {
    if (HMODULE loader = LoadLibraryW(L"WebView2Loader.dll")) {
        auto fn =
            reinterpret_cast<CreateEnvPublicFn>(GetProcAddress(loader, "CreateCoreWebView2EnvironmentWithOptions"));
        if (fn != nullptr) {
            out.module = loader;
            out.create_public = fn;
            return true;
        }
        FreeLibrary(loader);
    }
    const std::wstring dll = find_embedded_webview_dll();
    if (dll.empty()) {
        reason = "Microsoft Edge WebView2 Runtime not found";
        return false;
    }
    HMODULE mod = LoadLibraryW(dll.c_str());
    if (mod == nullptr) {
        reason = "failed to load EmbeddedBrowserWebView.dll";
        return false;
    }
    auto fn = reinterpret_cast<CreateEnvInternalFn>(GetProcAddress(mod, "CreateWebViewEnvironmentWithOptionsInternal"));
    if (fn == nullptr) {
        FreeLibrary(mod);
        reason = "EmbeddedBrowserWebView.dll missing CreateWebViewEnvironmentWithOptionsInternal";
        return false;
    }
    out.module = mod;
    out.create_internal = fn;
    return true;
}

class CtrlHandler final : public ICoreWebView2CreateCoreWebView2ControllerCompletedHandler {
public:
    explicit CtrlHandler(WindowState* state) : state_(state) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (ppv == nullptr) return E_POINTER;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, kIidCtrlHandler)) {
            *ppv = static_cast<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&refs_)); }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG n = static_cast<ULONG>(InterlockedDecrement(&refs_));
        if (n == 0) delete this;
        return n;
    }

    HRESULT STDMETHODCALLTYPE Invoke(HRESULT result, ICoreWebView2Controller* controller) override {
        if (FAILED(result) || controller == nullptr) {
            state_->init_failed = true;
            state_->error = "WebView2 controller creation failed";
            DestroyWindow(state_->hwnd);
            return S_OK;
        }
        state_->controller = controller;
        controller->AddRef();
        RECT bounds{};
        GetClientRect(state_->hwnd, &bounds);
        controller->put_Bounds(bounds);
        controller->put_IsVisible(TRUE);
        ICoreWebView2* webview = nullptr;
        if (SUCCEEDED(controller->get_CoreWebView2(&webview)) && webview != nullptr) {
            webview->Navigate(state_->url.c_str());
            webview->Release();
        }
        state_->ready = true;
        ShowWindow(state_->hwnd, SW_SHOW);
        UpdateWindow(state_->hwnd);
        return S_OK;
    }

private:
    LONG refs_ = 1;
    WindowState* state_ = nullptr;
};

class EnvHandler final : public ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler {
public:
    explicit EnvHandler(WindowState* state) : state_(state) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (ppv == nullptr) return E_POINTER;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, kIidEnvHandler)) {
            *ppv = static_cast<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&refs_)); }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG n = static_cast<ULONG>(InterlockedDecrement(&refs_));
        if (n == 0) delete this;
        return n;
    }

    HRESULT STDMETHODCALLTYPE Invoke(HRESULT result, ICoreWebView2Environment* env) override {
        if (FAILED(result) || env == nullptr) {
            state_->init_failed = true;
            state_->error = "WebView2 environment creation failed";
            DestroyWindow(state_->hwnd);
            return S_OK;
        }
        auto* ctrl_handler = new CtrlHandler(state_);
        const HRESULT hr = env->CreateCoreWebView2Controller(state_->hwnd, ctrl_handler);
        ctrl_handler->Release();
        if (FAILED(hr)) {
            state_->init_failed = true;
            state_->error = "CreateCoreWebView2Controller failed";
            DestroyWindow(state_->hwnd);
        }
        return S_OK;
    }

private:
    LONG refs_ = 1;
    WindowState* state_ = nullptr;
};

LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    auto* state = reinterpret_cast<WindowState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    if (state != nullptr) {
        if (msg == WM_SIZE && state->controller != nullptr) {
            RECT bounds{};
            GetClientRect(hwnd, &bounds);
            state->controller->put_Bounds(bounds);
            return 0;
        }
        if ((msg == WM_MOVE || msg == WM_MOVING) && state->controller != nullptr) {
            state->controller->NotifyParentWindowPositionChanged();
        } else if (msg == WM_GETMINMAXINFO) {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lparam);
            mmi->ptMinTrackSize.x = state->min_width;
            mmi->ptMinTrackSize.y = state->min_height;
            return 0;
        } else if (msg == WM_DESTROY) {
            if (state->controller != nullptr) {
                state->controller->Close();
                state->controller->Release();
                state->controller = nullptr;
            }
            PostQuitMessage(0);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

std::wstring webview_user_data_dir() {
    const std::wstring local = env_wide(L"LocalAppData");
    return local.empty() ? std::wstring{} : (local + L"\\tona\\webview2");
}

HWND create_host_window(const Spec& s, WindowState& state) {
    constexpr const wchar_t* kClassName = L"TonaAppWebViewWindow";
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof wc;
    wc.lpfnWndProc = window_proc;
    wc.hInstance = inst;
    // 32512 is Win32 IDC_ARROW; MAKEINTRESOURCEW matches LoadCursorW even when UNICODE is not defined.
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.hbrBackground = reinterpret_cast<HBRUSH>(static_cast<INT_PTR>(COLOR_WINDOW + 1));
    wc.lpszClassName = kClassName;
    RegisterClassExW(&wc);
    const std::wstring title = utf8_to_wide(s.title);
    return CreateWindowExW(0, kClassName, title.c_str(), WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, s.width,
                           s.height, nullptr, nullptr, inst, &state);
}

}  // namespace

Result open_native(const Spec& spec, std::string& reason) {
    reason.clear();
    if (!is_allowed_loopback_url(spec.url)) {
        reason = "URL is not an allowed loopback address";
        return Result::Failed;
    }
    if (!can_open_native(current_display_env())) {
        reason = "native window disabled by TONA_APP_NO_WINDOW";
        return Result::Unavailable;
    }
    WebViewLoader loader;
    if (!load_webview2(loader, reason)) return Result::Unavailable;

    const HRESULT com_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const Spec s = clamp_spec(spec);
    WindowState state;
    state.url = utf8_to_wide(s.url);
    state.min_width = s.min_width;
    state.min_height = s.min_height;
    state.hwnd = create_host_window(s, state);
    if (state.hwnd == nullptr) {
        if (SUCCEEDED(com_hr)) CoUninitialize();
        reason = "CreateWindowExW failed";
        return Result::Failed;
    }

    const std::wstring user_data = webview_user_data_dir();
    const PCWSTR data_ptr = user_data.empty() ? nullptr : user_data.c_str();
    auto* env_handler = new EnvHandler(&state);
    // runtime_type 0 = Evergreen WebView2 Runtime in EmbeddedBrowserWebView.dll.
    const HRESULT env_hr = loader.create_public != nullptr
                               ? loader.create_public(nullptr, data_ptr, nullptr, env_handler)
                               : loader.create_internal(true, 0, data_ptr, nullptr, env_handler);
    env_handler->Release();
    if (FAILED(env_hr)) {
        DestroyWindow(state.hwnd);
        if (SUCCEEDED(com_hr)) CoUninitialize();
        reason = "WebView2 environment initialization failed";
        return Result::Unavailable;
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (SUCCEEDED(com_hr)) CoUninitialize();
    if (state.init_failed && !state.ready) {
        reason = state.error;
        return Result::Unavailable;
    }
    return Result::Closed;
}

}  // namespace tona::client::window
