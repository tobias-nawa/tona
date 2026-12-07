// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once
// The one way to include the vendored httplib.h. With OpenSSL 4.1 the header's calls to X509_check_host,
// X509_check_ip_asc and ASN1_STRING_length are deprecated (still present; -Werror would stop the build). The warning is
// silenced for this header only, so a deprecated call in our own crypto code still fails the build. Drop this wrapper
// when the vendored httplib no longer uses them (upstream cpp-httplib).
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "third_party/httplib.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
