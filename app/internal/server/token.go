// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import "github.com/tobias-nawa/tona/app/internal/apptoken"

var tokenPattern = apptoken.Pattern

// NewToken returns 256 random bits as hex, the form of the engine key (SECURITY.md).
func NewToken() (string, error) {
	return apptoken.NewToken()
}

// LoadToken reads the app token, creating it (file mode 0600, directory 0700) on first start. renew replaces it,
// which signs every browser out. A file that others can read is refused: the token may have leaked.
func LoadToken(path string, renew bool) (string, error) {
	return apptoken.LoadToken(path, renew)
}
