// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows native WebView window: Win32 window hosting the pre-installed Microsoft Edge WebView2 Runtime.
#include <windows.h>

// Keep <windows.h> above COM and Shell headers so clang-format does not reorder them
#include <objbase.h>
#include <shellapi.h>

#include <cwctype>
#include <filesystem>
#include <string>

#include "client/window/window.h"
#include "client/window/window_win_abi.h"
#include "client/window/window_win_tray.h"

namespace tona::client::window {

namespace {

using namespace win_abi;
namespace fs = std::filesystem;

struct WebViewLoader {
    HMODULE module = nullptr;
    CreateEnvInternalFn create_internal = nullptr;
};

struct WindowState {
    HWND hwnd = nullptr;
    ICoreWebView2Controller* controller = nullptr;
    std::wstring url;
    std::string allowed_origin;
    int min_width = kDefaultMinWidth;
    int min_height = kDefaultMinHeight;
    bool ready = false;
    bool init_failed = false;
    std::string error;
    win_tray::TrayIcon tray;
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string wide_to_utf8(LPCWSTR w) {
    if (w == nullptr || w[0] == L'\0') return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n - 1, nullptr, nullptr);
    return s;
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

bool is_valid_version_token(const std::wstring& pv) {
    if (pv.empty() || pv.size() > 64 || pv.find(L"..") != std::wstring::npos) return false;
    for (const wchar_t ch : pv) {
        if ((ch < L'0' || ch > L'9') && ch != L'.') return false;
    }
    return true;
}

std::wstring to_lower_wide(std::wstring s) {
    for (wchar_t& c : s) c = static_cast<wchar_t>(std::towlower(c));
    return s;
}

bool is_under_edge_webview_dir(const fs::path& dll_path, const std::wstring& pf_env) {
    if (pf_env.empty()) return false;
    std::error_code ec;
    const fs::path root = fs::canonical(fs::path(pf_env) / L"Microsoft" / L"EdgeWebView", ec);
    if (ec || root.empty()) return false;
    const fs::path target = fs::canonical(dll_path, ec);
    if (ec || target.empty()) return false;
    const std::wstring root_s = to_lower_wide(root.wstring()) + L"\\";
    const std::wstring target_s = to_lower_wide(target.wstring());
    return target_s.starts_with(root_s);
}

std::wstring find_embedded_webview_dll() {
    constexpr const wchar_t* kMachineKey =
        L"SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
#if defined(_M_ARM64)
    constexpr const wchar_t* kArch = L"arm64";
#else
    constexpr const wchar_t* kArch = L"x64";
#endif
    const std::wstring pv = read_reg_string(HKEY_LOCAL_MACHINE, kMachineKey, L"pv");
    if (!is_valid_version_token(pv)) return {};
    for (const wchar_t* env_name : {L"ProgramFiles(x86)", L"ProgramFiles"}) {
        const std::wstring pf = env_wide(env_name);
        if (pf.empty()) continue;
        const fs::path candidate = fs::path(pf) / L"Microsoft" / L"EdgeWebView" / L"Application" / pv / L"EBWebView" /
                                   kArch / L"EmbeddedBrowserWebView.dll";
        std::error_code ec;
        if (fs::is_regular_file(candidate, ec) && is_under_edge_webview_dir(candidate, pf)) {
            return fs::canonical(candidate, ec).wstring();
        }
    }
    return {};
}

bool load_webview2(WebViewLoader& out, std::string& reason) {
    // Load only the system EdgeWebView runtime DLL from its canonical Program Files path (never bare CWD DLL lookup).
    const std::wstring dll = find_embedded_webview_dll();
    if (dll.empty()) {
        reason = "Microsoft Edge WebView2 Runtime not found";
        return false;
    }
    HMODULE mod = LoadLibraryExW(dll.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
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

class NavStartingHandler final : public ICoreWebView2NavigationStartingEventHandler {
public:
    explicit NavStartingHandler(WindowState* state) : state_(state) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (ppv == nullptr) return E_POINTER;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, kIidNavHandler)) {
            *ppv = static_cast<ICoreWebView2NavigationStartingEventHandler*>(this);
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

    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2* /*sender*/,
                                     ICoreWebView2NavigationStartingEventArgs* args) override {
        if (args == nullptr) return S_OK;
        LPWSTR raw_uri = nullptr;
        if (FAILED(args->get_Uri(&raw_uri)) || raw_uri == nullptr) {
            args->put_Cancel(TRUE);
            return S_OK;
        }
        const std::string utf8_uri = wide_to_utf8(raw_uri);
        const NavAction action = classify_navigation(utf8_uri, state_->allowed_origin);
        if (action != NavAction::Allow) {
            args->put_Cancel(TRUE);
            if (action == NavAction::OpenExternal) {
                ShellExecuteW(nullptr, L"open", raw_uri, nullptr, nullptr, SW_SHOWNORMAL);
            }
        }
        CoTaskMemFree(raw_uri);
        return S_OK;
    }

private:
    LONG refs_ = 1;
    WindowState* state_ = nullptr;
};

class NewWindowHandler final : public ICoreWebView2NewWindowRequestedEventHandler {
public:
    explicit NewWindowHandler(WindowState* state) : state_(state) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (ppv == nullptr) return E_POINTER;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, kIidNewWinHandler)) {
            *ppv = static_cast<ICoreWebView2NewWindowRequestedEventHandler*>(this);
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

    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2* /*sender*/,
                                     ICoreWebView2NewWindowRequestedEventArgs* args) override {
        if (args == nullptr) return S_OK;
        args->put_Handled(TRUE);
        LPWSTR raw_uri = nullptr;
        if (SUCCEEDED(args->get_Uri(&raw_uri)) && raw_uri != nullptr) {
            const std::string utf8_uri = wide_to_utf8(raw_uri);
            if (classify_navigation(utf8_uri, state_->allowed_origin) == NavAction::OpenExternal) {
                ShellExecuteW(nullptr, L"open", raw_uri, nullptr, nullptr, SW_SHOWNORMAL);
            }
            CoTaskMemFree(raw_uri);
        }
        return S_OK;
    }

private:
    LONG refs_ = 1;
    WindowState* state_ = nullptr;
};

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
            ICoreWebView2Settings* settings = nullptr;
            if (SUCCEEDED(webview->get_Settings(&settings)) && settings != nullptr) {
                settings->put_AreDevToolsEnabled(FALSE);
                settings->Release();
            }
            int64_t nav_token = 0;
            auto* nav_handler = new NavStartingHandler(state_);
            webview->add_NavigationStarting(nav_handler, &nav_token);
            nav_handler->Release();

            int64_t win_token = 0;
            auto* win_handler = new NewWindowHandler(state_);
            webview->add_NewWindowRequested(win_handler, &win_token);
            win_handler->Release();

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
        } else if (msg == win_tray::kCallbackMsg) {
            win_tray::handle_message(hwnd, lparam);
            return 0;
        } else if (msg == WM_DESTROY) {
            state->tray.remove();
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
    state.allowed_origin = s.url;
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
    const HRESULT env_hr = loader.create_internal(true, 0, data_ptr, nullptr, env_handler);
    env_handler->Release();
    if (FAILED(env_hr)) {
        DestroyWindow(state.hwnd);
        if (SUCCEEDED(com_hr)) CoUninitialize();
        reason = "WebView2 environment initialization failed";
        return Result::Unavailable;
    }

    state.tray.add(state.hwnd);
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    state.tray.remove();
    if (SUCCEEDED(com_hr)) CoUninitialize();
    if (state.init_failed && !state.ready) {
        reason = state.error;
        return Result::Unavailable;
    }
    return Result::Closed;
}

}  // namespace tona::client::window
