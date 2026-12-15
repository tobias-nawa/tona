// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"testing"
)

// The WebUI composer allows maxAttachments images of maxImageBytes each, sent
// as base64 data URLs; the body cap must admit that, or the send fails with 413.
func TestMaxMessageBodyFitsMaxImages(t *testing.T) {
	encoded := int64(base64.StdEncoding.EncodedLen(maxAttachments * maxImageBytes))
	if maxMessageBody < encoded+maxMessageBodyEnvelope {
		t.Fatalf("maxMessageBody %d below %d encoded image bytes plus envelope", maxMessageBody, encoded)
	}
}
