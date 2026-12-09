// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"database/sql"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	_ "modernc.org/sqlite"
)

func parseEncryptedFrames(t *testing.T, raw []byte) ([]byte, [][]byte) {
	t.Helper()
	if len(raw) < HeaderSize {
		t.Fatalf("encrypted stream too short: %d", len(raw))
	}
	hdr := append([]byte(nil), raw[:HeaderSize]...)
	pos := HeaderSize
	var frames [][]byte
	for pos < len(raw) {
		if pos+frameHeaderSize > len(raw) {
			t.Fatalf("truncated frame header at %d", pos)
		}
		frameLen := int(binary.BigEndian.Uint32(raw[pos : pos+4]))
		end := pos + frameHeaderSize + frameLen
		if end > len(raw) {
			t.Fatalf("truncated frame body at %d", pos)
		}
		frames = append(frames, append([]byte(nil), raw[pos:end]...))
		pos = end
	}
	return hdr, frames
}

func TestStreamAEADRoundTripEdges(t *testing.T) {
	const pass = "edge-stream-pass"
	for _, tc := range []struct {
		name string
		data []byte
	}{
		{"empty", []byte{}},
		{"exact_one_chunk", bytes.Repeat([]byte("A"), 64)},
		{"exact_two_chunks", bytes.Repeat([]byte("B"), 128)},
		{"three_chunks_partial", bytes.Repeat([]byte("C"), 160)},
	} {
		var enc bytes.Buffer
		if _, err := encryptStreamChunked(bytes.NewReader(tc.data), &enc, pass, 64); err != nil {
			t.Fatalf("%s encrypt: %v", tc.name, err)
		}
		var dec bytes.Buffer
		if err := decryptStream(bytes.NewReader(enc.Bytes()), &dec, pass); err != nil {
			t.Fatalf("%s decrypt: %v", tc.name, err)
		}
		if !bytes.Equal(dec.Bytes(), tc.data) {
			t.Fatalf("%s round-trip mismatch: got %d bytes, want %d", tc.name, dec.Len(), len(tc.data))
		}
	}
}

func TestStreamAEADChunkTamperReorderAndTruncation(t *testing.T) {
	const pass = "stream-tamper-pass"
	plain := bytes.Repeat([]byte("0123456789abcdef"), 10) // 160 bytes -> 3 frames (64, 64, 32)
	var enc bytes.Buffer
	if _, err := encryptStreamChunked(bytes.NewReader(plain), &enc, pass, 64); err != nil {
		t.Fatalf("encrypt: %v", err)
	}
	raw := enc.Bytes()
	hdr, frames := parseEncryptedFrames(t, raw)
	if len(frames) != 3 {
		t.Fatalf("frame count = %d; want 3", len(frames))
	}

	cases := []struct {
		name    string
		mutated []byte
		wantErr error
	}{
		{
			name:    "chunk_reorder",
			mutated: concatBytes(hdr, frames[1], frames[0], frames[2]),
			wantErr: ErrBadPassphrase,
		},
		{
			name:    "missing_final_chunk",
			mutated: concatBytes(hdr, frames[0], frames[1]),
			wantErr: ErrCorruptArchive,
		},
		{
			name:    "mid_frame_truncation",
			mutated: raw[:len(raw)-5],
			wantErr: ErrCorruptArchive,
		},
		{
			name:    "trailing_garbage",
			mutated: concatBytes(raw, []byte{0x42}),
			wantErr: ErrCorruptArchive,
		},
		{
			name:    "tampered_flags",
			mutated: flipByte(raw, HeaderSize+4, 0x01),
			wantErr: ErrBadPassphrase,
		},
		{
			name:    "corrupt_tag_middle_chunk",
			mutated: flipByte(raw, HeaderSize+len(frames[0])+len(frames[1])-1, 0xff),
			wantErr: ErrBadPassphrase,
		},
	}
	for _, tc := range cases {
		var out bytes.Buffer
		err := decryptStream(bytes.NewReader(tc.mutated), &out, pass)
		if !errors.Is(err, tc.wantErr) {
			t.Errorf("%s: err = %v; want %v", tc.name, err, tc.wantErr)
		}
	}
}

func concatBytes(parts ...[]byte) []byte {
	var out []byte
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

func flipByte(src []byte, idx int, mask byte) []byte {
	cp := append([]byte(nil), src...)
	cp[idx] ^= mask
	return cp
}

func TestOversizedEncryptedArchiveRejected(t *testing.T) {
	dir := t.TempDir()
	bigPath := filepath.Join(dir, "huge.tona-backup")
	f, err := os.Create(bigPath)
	if err != nil {
		t.Fatalf("create sparse file: %v", err)
	}
	var hdr [HeaderSize]byte
	copy(hdr[0:8], EnvelopeMagic)
	hdr[8] = EnvelopeVersion
	if _, err := f.Write(hdr[:]); err != nil {
		_ = f.Close()
		t.Fatalf("write header: %v", err)
	}
	if err := f.Truncate(MaxEncryptedBytes + 1); err != nil {
		_ = f.Close()
		t.Fatalf("truncate sparse file: %v", err)
	}
	_ = f.Close()

	if _, err := Verify(bigPath, "any-passphrase"); !errors.Is(err, ErrZipBomb) {
		t.Fatalf("oversized encrypted archive err = %v; want ErrZipBomb", err)
	}
}

func TestVerifyRejectsSQLiteSidecarsAndPassphrase(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "sample.db")
	db, err := sql.Open("sqlite", buildSQLiteDSN(dbPath))
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	if _, err := db.Exec(`CREATE TABLE t(id INTEGER PRIMARY KEY); INSERT INTO t VALUES (1);`); err != nil {
		_ = db.Close()
		t.Fatalf("init sqlite: %v", err)
	}
	_ = db.Close()
	dbBytes, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatalf("read db: %v", err)
	}

	// Confirm read-only integrity check succeeds without creating sidecar files.
	if err := CheckSQLiteIntegrity(dbPath); err != nil {
		t.Fatalf("CheckSQLiteIntegrity(read-only): %v", err)
	}
	for _, side := range []string{dbPath + "-wal", dbPath + "-shm", dbPath + "-journal"} {
		if _, err := os.Stat(side); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("CheckSQLiteIntegrity created sidecar %s", side)
		}
	}

	for _, forbidden := range []string{
		"todos.db-wal",
		"todos.db-shm",
		"todos.db-journal",
		"documents/.tona/documents.db-WAL",
		PassphraseFilename,
		"nested/" + PassphraseFilename,
		"devices.db",
		"nested/devices.db",
		"devices.db-pre-migrate",
	} {
		zp := filepath.Join(dir, "bad-"+strings.ReplaceAll(forbidden, "/", "_")+".zip")
		writeCustomZip(t, zp, map[string][]byte{
			"todos.db": dbBytes,
			forbidden:  []byte("forbidden"),
		}, true)
		if _, err := Verify(zp, ""); !errors.Is(err, ErrCorruptArchive) {
			t.Errorf("forbidden entry %q: err = %v; want ErrCorruptArchive", forbidden, err)
		}
	}
}

func TestVerifyRejectsCaseCollidingManifestEntries(t *testing.T) {
	dir := t.TempDir()
	for _, pair := range [][2]string{
		{"documents.db", "DOCUMENTS.DB"},
		{"notes/Plan.md", "notes/plan.md"},
	} {
		zp := filepath.Join(dir, "clash-"+strings.ReplaceAll(pair[0], "/", "_")+".zip")
		writeCustomZip(t, zp, map[string][]byte{
			pair[0]: []byte("first"),
			pair[1]: []byte("second"),
		}, true)
		_, err := Verify(zp, "")
		if !errors.Is(err, ErrCorruptArchive) || !strings.Contains(err.Error(), "case-colliding") {
			t.Errorf("case collision %v: err = %v; want ErrCorruptArchive(case-colliding)", pair, err)
		}
	}
}

func TestCreateExcludesDevicesDB(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "a.md"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "devices.db"), []byte("secret-device-hashes"), 0o600); err != nil {
		t.Fatal(err)
	}
	outPath := filepath.Join(parent, "out.zip")
	res, err := Create(CreateOptions{DataDir: dataDir, OutPath: outPath})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if res.FileCount != 1 {
		t.Fatalf("FileCount = %d, want 1 (devices.db must be excluded)", res.FileCount)
	}
	if _, err := Verify(outPath, ""); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}
