// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !windows

package extract

import "context"

func decodeOSImage(_ context.Context, _ string, _ []byte) ([]byte, error) {
	return nil, errNativeDecoderUnavailable
}
