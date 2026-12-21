// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"fmt"
	"io"
	"os"

	"github.com/tobias-nawa/tona/app/internal/server"
)

func showURL(o options) error { return writeURL(os.Stdout, o) }

// writeURL prints the sign-in link. The note on the reusable token is on stdout and only with --verbose: on stderr it
// showed up in every captured log of a script that only wanted the link.
func writeURL(out io.Writer, o options) error {
	plan, err := resolveNetPlan(o, detectLANIPs, os.Hostname)
	if err != nil {
		return err
	}
	token, err := server.LoadToken(o.tokenFile, o.newToken)
	if err != nil {
		return err
	}
	link := signInURL(plan.baseURL, token)
	fmt.Fprintln(out, link)
	if o.qr {
		if block := renderQR(link); block != "" {
			fmt.Fprint(out, block)
		}
	}
	if o.verbose {
		fmt.Fprintln(out, "Note: this link holds the reusable master access token (rotate with `tona app --new-token`). For single-use device pairing, open Settings -> Devices.")
	}
	return nil
}
