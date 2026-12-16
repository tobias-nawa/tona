// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package sync

import (
	"strings"
	"time"
)

// ParseTS parses an RFC3339Nano timestamp or an HLC string of the form "<RFC3339Nano>-<suffix>".
func ParseTS(raw string) (time.Time, string, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return time.Time{}, "", false
	}
	if t, err := time.Parse(time.RFC3339Nano, s); err == nil {
		return t.UTC(), "", true
	}
	if idx := strings.IndexByte(s, 'Z'); idx > 0 && idx+1 < len(s) && s[idx+1] == '-' {
		if t, err := time.Parse(time.RFC3339Nano, s[:idx+1]); err == nil {
			return t.UTC(), s[idx+2:], true
		}
	}
	return time.Time{}, "", false
}

// MaxClientTSLen caps a client_ts string. A fixed-nano RFC3339 time is 30 bytes; the rest is the HLC suffix.
const MaxClientTSLen = 64

// MaxHLCSuffixLen caps the HLC suffix token of a client_ts.
const MaxHLCSuffixLen = 16

// MaxClockSkew is how far past server time a client_ts may reach before it is clamped to server time.
const MaxClockSkew = 5 * time.Minute

func validHLCSuffix(s string) bool {
	if len(s) == 0 || len(s) > MaxHLCSuffixLen {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'z') && (c < 'A' || c > 'Z') {
			return false
		}
	}
	return true
}

// NormalizeTS validates an optional client timestamp, falling back to now when raw is empty. Raw values longer
// than MaxClientTSLen or with a suffix that is not a short alphanumeric token are rejected. A time more than
// MaxClockSkew ahead of a non-zero now is clamped to now rather than rejected: a phone with a fast clock keeps
// its offline edits, while a far-future stamp can no longer win last-writer-wins for every later edit.
func NormalizeTS(raw string, now time.Time) (string, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return now.UTC().Format(FixedNanoLayout), true
	}
	if len(s) > MaxClientTSLen {
		return "", false
	}
	t, suffix, ok := ParseTS(s)
	if !ok || (suffix != "" && !validHLCSuffix(suffix)) {
		return "", false
	}
	if !now.IsZero() && t.After(now.Add(MaxClockSkew)) {
		t = now
	}
	if suffix != "" {
		return t.UTC().Format(FixedNanoLayout) + "-" + suffix, true
	}
	return t.UTC().Format(FixedNanoLayout), true
}

// CompareTS compares two RFC3339Nano or HLC timestamps chronologically.
// Returns -1 if a < b, 0 if a == b, +1 if a > b. Empty timestamps sort before non-empty ones.
func CompareTS(a, b string) int {
	a, b = strings.TrimSpace(a), strings.TrimSpace(b)
	if a == b {
		return 0
	}
	if a == "" {
		return -1
	}
	if b == "" {
		return 1
	}
	ta, sa, oka := ParseTS(a)
	tb, sb, okb := ParseTS(b)
	if oka && okb {
		if ta.Before(tb) {
			return -1
		}
		if ta.After(tb) {
			return 1
		}
		return strings.Compare(sa, sb)
	}
	return strings.Compare(a, b)
}
