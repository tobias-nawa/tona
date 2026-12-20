// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

//go:build race

package documents

// The race detector makes every step 5 to 10 times slower (Go docs, "Data Race Detector", Runtime Overhead), so time
// bounds in tests scale by this factor.
const raceSlowdown = 10
