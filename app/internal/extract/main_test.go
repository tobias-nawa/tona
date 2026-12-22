// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"os"
	"testing"
)

// The converter tests use fake scripts and fixtures outside the system paths the confinement allows;
// confine_linux_test.go turns the confinement back on for the tests that check it.
func TestMain(m *testing.M) {
	confineConverters = false
	os.Exit(m.Run())
}
