// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/win/owner_only.h"

#ifdef _WIN32
#include <windows.h>
// after windows.h
#include <accctrl.h>
#include <aclapi.h>
#else
#include <sys/stat.h>
#endif

#include <filesystem>
#include <memory>
#include <vector>

namespace tona::install {

std::string owner_only_text() {
#ifdef _WIN32
    return "readable only by your account";
#else
    return "mode 0600";
#endif
}

#ifdef _WIN32

namespace {

std::wstring wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

// The SID of the user of this process, in a buffer that outlives the pointer into it
bool current_user(std::vector<BYTE>& buf) {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    DWORD n = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &n);
    buf.resize(n);
    const bool ok = n > 0 && GetTokenInformation(token, TokenUser, buf.data(), n, &n) != 0;
    CloseHandle(token);
    return ok;
}

}  // namespace

std::string make_owner_only(const std::string& path) {
    std::vector<BYTE> buf;
    if (!current_user(buf)) return path + ": cannot read the user of this process";
    PSID sid = reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid;
    EXPLICIT_ACCESSW access{};
    access.grfAccessPermissions = FILE_ALL_ACCESS;
    access.grfAccessMode = SET_ACCESS;
    access.grfInheritance = NO_INHERITANCE;
    access.Trustee.TrusteeForm = TRUSTEE_IS_SID;
    access.Trustee.TrusteeType = TRUSTEE_IS_USER;
    access.Trustee.ptstrName = reinterpret_cast<LPWSTR>(sid);
    PACL acl = nullptr;
    if (SetEntriesInAclW(1, &access, nullptr, &acl) != ERROR_SUCCESS) return path + ": cannot build the ACL";
    const std::wstring w = wide(path);
    // PROTECTED: the entries of the folder are not inherited; OWNER-less call keeps the owner as it is
    const DWORD rc = SetNamedSecurityInfoW(const_cast<LPWSTR>(w.c_str()), SE_FILE_OBJECT,
                                           DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, nullptr,
                                           nullptr, acl, nullptr);
    LocalFree(acl);
    return rc == ERROR_SUCCESS ? "" : path + ": cannot set the ACL (error " + std::to_string(rc) + ")";
}

bool is_owner_only(const std::string& path) {
    std::vector<BYTE> buf;
    if (!current_user(buf)) return false;
    const std::wstring w = wide(path);
    PACL acl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetNamedSecurityInfoW(w.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &acl, nullptr,
                              &sd) != ERROR_SUCCESS)
        return false;
    bool ok = acl != nullptr && acl->AceCount == 1;
    SECURITY_DESCRIPTOR_CONTROL control = 0;
    DWORD revision = 0;
    if (ok) ok = GetSecurityDescriptorControl(sd, &control, &revision) != 0 && (control & SE_DACL_PROTECTED) != 0;
    if (ok) {
        void* ace = nullptr;
        ok = GetAce(acl, 0, &ace) != 0 && static_cast<ACE_HEADER*>(ace)->AceType == ACCESS_ALLOWED_ACE_TYPE &&
             EqualSid(reinterpret_cast<PSID>(&static_cast<ACCESS_ALLOWED_ACE*>(ace)->SidStart),
                      reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid) != 0;
    }
    LocalFree(sd);
    return ok;
}

#else

std::string make_owner_only(const std::string& path) {
    return ::chmod(path.c_str(), 0600) == 0 ? "" : path + ": cannot set the mode 0600";
}

bool is_owner_only(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600;
}

#endif

}  // namespace tona::install
