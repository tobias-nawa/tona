// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
)

// IsEncryptedBytes reports whether a byte prefix begins with the encrypted backup envelope magic.
func IsEncryptedBytes(head []byte) bool {
	return len(head) >= len(EnvelopeMagic) && bytes.Equal(head[:len(EnvelopeMagic)], []byte(EnvelopeMagic))
}

// IsEncryptedFile reports whether the file at path starts with the TONABKP1 envelope header.
func IsEncryptedFile(path string) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	var head [len(EnvelopeMagic)]byte
	n, err := io.ReadFull(f, head[:])
	if err != nil && !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrUnexpectedEOF) {
		return false, err
	}
	return IsEncryptedBytes(head[:n]), nil
}

// EncryptEnvelope wraps a plaintext zip archive in a TONABKP1 AES-256-GCM envelope.
// The full 37-byte header (magic, version, salt, nonce) is bound as GCM additional authenticated data.
func EncryptEnvelope(plainZip []byte, passphrase string) ([]byte, error) {
	if passphrase == "" {
		return nil, ErrPassphraseRequired
	}
	header := make([]byte, HeaderSize)
	copy(header[0:8], EnvelopeMagic)
	header[8] = EnvelopeVersion
	salt := header[9 : 9+SaltSize]
	nonce := header[9+SaltSize : HeaderSize]
	if _, err := io.ReadFull(rand.Reader, salt); err != nil {
		return nil, fmt.Errorf("generate salt: %w", err)
	}
	if _, err := io.ReadFull(rand.Reader, nonce); err != nil {
		return nil, fmt.Errorf("generate nonce: %w", err)
	}
	key, err := pbkdf2.Key(sha256.New, passphrase, salt, PBKDF2Iterations, KeySize)
	if err != nil {
		return nil, fmt.Errorf("derive backup key: %w", err)
	}
	defer zeroBytes(key)
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, fmt.Errorf("init cipher: %w", err)
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, fmt.Errorf("init gcm: %w", err)
	}
	out := make([]byte, HeaderSize, HeaderSize+len(plainZip)+gcm.Overhead())
	copy(out, header)
	return gcm.Seal(out, nonce, plainZip, header), nil
}

// DecryptEnvelope authenticates and decrypts a TONABKP1 AES-256-GCM envelope back to zip bytes.
func DecryptEnvelope(raw []byte, passphrase string) ([]byte, error) {
	if len(raw) < HeaderSize+16 || !IsEncryptedBytes(raw) {
		return nil, ErrCorruptArchive
	}
	if raw[8] != EnvelopeVersion {
		return nil, fmt.Errorf("%w: unsupported envelope version %d", ErrCorruptArchive, raw[8])
	}
	if passphrase == "" {
		return nil, ErrPassphraseRequired
	}
	header := raw[:HeaderSize]
	salt := raw[9 : 9+SaltSize]
	nonce := raw[9+SaltSize : HeaderSize]
	ciphertext := raw[HeaderSize:]
	key, err := pbkdf2.Key(sha256.New, passphrase, salt, PBKDF2Iterations, KeySize)
	if err != nil {
		return nil, fmt.Errorf("derive backup key: %w", err)
	}
	defer zeroBytes(key)
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, fmt.Errorf("init cipher: %w", err)
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, fmt.Errorf("init gcm: %w", err)
	}
	plain, err := gcm.Open(nil, nonce, ciphertext, header)
	if err != nil {
		return nil, ErrBadPassphrase
	}
	return plain, nil
}

func encryptZipFile(srcZipPath, dstPath, passphrase string) (int64, error) {
	plain, err := os.ReadFile(srcZipPath)
	if err != nil {
		return 0, fmt.Errorf("read staged zip: %w", err)
	}
	enc, err := EncryptEnvelope(plain, passphrase)
	if err != nil {
		return 0, err
	}
	if err := atomicWriteBytes(dstPath, enc, 0o600); err != nil {
		return 0, err
	}
	return int64(len(enc)), nil
}

func decryptFileToZip(srcPath, dstZipPath, passphrase string) error {
	raw, err := os.ReadFile(srcPath)
	if err != nil {
		return fmt.Errorf("read encrypted backup: %w", err)
	}
	plain, err := DecryptEnvelope(raw, passphrase)
	if err != nil {
		return err
	}
	return atomicWriteBytes(dstZipPath, plain, 0o600)
}

func zeroBytes(b []byte) {
	for i := range b {
		b[i] = 0
	}
}
