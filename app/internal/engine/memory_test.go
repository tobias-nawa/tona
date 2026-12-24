// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestMemoryErrorReadsTheReasonFromBothShapes(t *testing.T) {
	for _, body := range []string{
		`{"reason":"secret","message":"m"}`,
		`{"error":{"reason":"secret","message":"m"}}`,
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusUnprocessableEntity)
			_, _ = w.Write([]byte(body))
		}))
		c, err := New(srv.URL, "")
		if err != nil {
			t.Fatal(err)
		}
		err = c.MemoryAdd(context.Background(), "k", "rule", "x")
		srv.Close()
		var me *MemoryError
		if !errors.As(err, &me) || me.Status != 422 || me.Reason != "secret" || me.Message != "m" {
			t.Fatalf("body %s: err=%v", body, err)
		}
	}
}

func TestMemoryCallsAcceptAnyTwoHundredStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer key1" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()
	c, err := New(srv.URL, "key1")
	if err != nil {
		t.Fatal(err)
	}
	if err := c.MemoryDelete(context.Background(), "k", "e"); err != nil {
		t.Fatalf("204 with the key must pass: %v", err)
	}
}
