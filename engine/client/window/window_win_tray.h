// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows system tray icon (Shell_NotifyIconW) and context menu for the native `tona app` window.
#pragma once

#ifdef _WIN32

#include <windows.h>

// Keep <windows.h> above <shellapi.h> so clang-format does not reorder them
#include <shellapi.h>

#include <cstddef>

namespace tona::client::window::win_tray {

inline constexpr UINT kCallbackMsg = WM_APP + 1;
inline constexpr UINT kIconId = 1;
inline constexpr UINT kCmdShow = 1001;
inline constexpr UINT kCmdQuit = 1002;

inline void copy_wide_tip(wchar_t* dst, size_t dst_cap, const wchar_t* src) {
    if (dst == nullptr || dst_cap == 0) return;
    size_t i = 0;
    if (src != nullptr) {
        for (; i + 1 < dst_cap && src[i] != L'\0'; ++i) dst[i] = src[i];
    }
    dst[i] = L'\0';
}

inline HICON resolve_tray_icon(HWND hwnd) {
    if (hwnd != nullptr) {
        if (auto* small_icon = reinterpret_cast<HICON>(SendMessageW(hwnd, WM_GETICON, ICON_SMALL, 0))) {
            return small_icon;
        }
        if (auto* class_icon = reinterpret_cast<HICON>(GetClassLongPtrW(hwnd, GCLP_HICONSM))) {
            return class_icon;
        }
    }
    if (HICON exe_icon = LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(1))) return exe_icon;
    // 32512 is Win32 IDI_APPLICATION; MAKEINTRESOURCEW works even when UNICODE is not defined.
    return LoadIconW(nullptr, MAKEINTRESOURCEW(32512));
}

inline void restore_window(HWND hwnd) {
    if (hwnd == nullptr) return;
    ShowWindow(hwnd, IsIconic(hwnd) ? SW_RESTORE : SW_SHOW);
    SetForegroundWindow(hwnd);
}

inline void show_context_menu(HWND hwnd) {
    HMENU menu = CreatePopupMenu();
    if (menu == nullptr) return;
    AppendMenuW(menu, MF_STRING, kCmdShow, L"Show Tona");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, kCmdQuit, L"Quit Tona");
    POINT pt{};
    GetCursorPos(&pt);
    // Win32 requires SetForegroundWindow before TrackPopupMenu so clicking outside dismisses the menu.
    SetForegroundWindow(hwnd);
    const UINT cmd = static_cast<UINT>(
        TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, nullptr));
    DestroyMenu(menu);
    PostMessageW(hwnd, WM_NULL, 0, 0);
    if (cmd == kCmdShow) {
        restore_window(hwnd);
    } else if (cmd == kCmdQuit) {
        PostMessageW(hwnd, WM_CLOSE, 0, 0);
    }
}

inline bool handle_message(HWND hwnd, LPARAM lparam) {
    const UINT evt = LOWORD(static_cast<DWORD>(lparam));
    if (evt == WM_LBUTTONUP || evt == WM_LBUTTONDBLCLK) {
        restore_window(hwnd);
        return true;
    }
    if (evt == WM_RBUTTONUP || evt == WM_CONTEXTMENU) {
        show_context_menu(hwnd);
        return true;
    }
    return false;
}

struct TrayIcon {
    NOTIFYICONDATAW nid{};
    bool added = false;

    TrayIcon() = default;
    TrayIcon(const TrayIcon&) = delete;
    TrayIcon& operator=(const TrayIcon&) = delete;

    void add(HWND hwnd) {
        if (added || hwnd == nullptr) return;
        nid = NOTIFYICONDATAW{};
        nid.cbSize = sizeof(NOTIFYICONDATAW);
        nid.hWnd = hwnd;
        nid.uID = kIconId;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = kCallbackMsg;
        nid.hIcon = resolve_tray_icon(hwnd);
        copy_wide_tip(nid.szTip, sizeof(nid.szTip) / sizeof(nid.szTip[0]), L"Tona");
        added = Shell_NotifyIconW(NIM_ADD, &nid) != FALSE;
    }

    void remove() {
        if (!added) return;
        Shell_NotifyIconW(NIM_DELETE, &nid);
        added = false;
    }

    ~TrayIcon() { remove(); }
};

}  // namespace tona::client::window::win_tray

#endif
