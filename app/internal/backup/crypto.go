// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bufio"
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
)

const (
	// frameHeaderSize is uint32 ciphertext length (4) + flags byte (1).
	frameHeaderSize = 5
	frameFlagMore   = byte(0x00)
	frameFlagFinal  = byte(0x01)
	// chunkAADSize is header (37) + uint64 chunk index (8) + flags (1) = 46 bytes.
	chunkAADSize = HeaderSize + 8 + 1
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

// EncryptEnvelope wraps plaintext zip bytes in a chunked TONABKP1 AES-256-GCM envelope.
func EncryptEnvelope(plainZip []byte, passphrase string) ([]byte, error) {
	var out bytes.Buffer
	if _, err := encryptStreamChunked(bytes.NewReader(plainZip), &out, passphrase, StreamChunkSize); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

// DecryptEnvelope authenticates and decrypts a chunked TONABKP1 AES-256-GCM envelope back to zip bytes.
func DecryptEnvelope(raw []byte, passphrase string) ([]byte, error) {
	if int64(len(raw)) > MaxEncryptedBytes {
		return nil, fmt.Errorf("%w: encrypted backup exceeds maximum size", ErrZipBomb)
	}
	var out bytes.Buffer
	if err := decryptStream(bytes.NewReader(raw), &out, passphrase); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

func newChunkGCM(passphrase string, salt []byte) (cipher.AEAD, error) {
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
	return gcm, nil
}

func deriveChunkNonce(dst, baseNonce []byte, chunkIdx uint64) {
	copy(dst, baseNonce)
	var idx [8]byte
	binary.BigEndian.PutUint64(idx[:], chunkIdx)
	// XOR big-endian chunk index into the trailing 8 bytes of the 96-bit base nonce so every chunk has a unique nonce.
	for i := 0; i < 8; i++ {
		dst[4+i] ^= idx[i]
	}
}

func buildChunkAAD(dst, header []byte, chunkIdx uint64, flags byte) {
	copy(dst[:HeaderSize], header)
	binary.BigEndian.PutUint64(dst[HeaderSize:HeaderSize+8], chunkIdx)
	dst[HeaderSize+8] = flags
}

func encryptStreamChunked(r io.Reader, w io.Writer, passphrase string, chunkSize int) (int64, error) {
	if passphrase == "" {
		return 0, ErrPassphraseRequired
	}
	if chunkSize <= 0 || chunkSize > StreamChunkSize {
		chunkSize = StreamChunkSize
	}
	header, baseNonce, gcm, err := initEncryptHeader(passphrase)
	if err != nil {
		return 0, err
	}
	bw := bufio.NewWriterSize(w, 64<<10)
	if _, err := bw.Write(header[:]); err != nil {
		return 0, fmt.Errorf("write encrypted header: %w", err)
	}
	written, err := writeEncryptedChunks(r, bw, gcm, header[:], baseNonce, chunkSize)
	if err != nil {
		return 0, err
	}
	if err := bw.Flush(); err != nil {
		return 0, fmt.Errorf("flush encrypted archive: %w", err)
	}
	return int64(HeaderSize) + written, nil
}

func initEncryptHeader(passphrase string) ([HeaderSize]byte, []byte, cipher.AEAD, error) {
	var header [HeaderSize]byte
	copy(header[0:8], EnvelopeMagic)
	header[8] = EnvelopeVersion
	salt := header[9 : 9+SaltSize]
	baseNonce := header[9+SaltSize : HeaderSize]
	if _, err := io.ReadFull(rand.Reader, salt); err != nil {
		return header, nil, nil, fmt.Errorf("generate salt: %w", err)
	}
	if _, err := io.ReadFull(rand.Reader, baseNonce); err != nil {
		return header, nil, nil, fmt.Errorf("generate nonce: %w", err)
	}
	gcm, err := newChunkGCM(passphrase, salt)
	if err != nil {
		return header, nil, nil, err
	}
	return header, baseNonce, gcm, nil
}

func writeEncryptedChunks(r io.Reader, w io.Writer, gcm cipher.AEAD, header, baseNonce []byte, chunkSize int) (int64, error) {
	// Read chunkSize+1 bytes so a 1-byte lookahead cleanly identifies the final chunk without an extra empty frame.
	buf := make([]byte, chunkSize+1)
	ctBuf := make([]byte, 0, chunkSize+gcm.Overhead())
	var frameHdr [frameHeaderSize]byte
	var nonce [NonceSize]byte
	var aad [chunkAADSize]byte

	n, readErr := readChunk(r, buf)
	if readErr != nil {
		return 0, readErr
	}
	var chunkIdx uint64
	var totalWritten int64
	for {
		isFinal := n <= chunkSize
		plainLen := n
		flags := frameFlagFinal
		if !isFinal {
			plainLen = chunkSize
			flags = frameFlagMore
		}
		deriveChunkNonce(nonce[:], baseNonce, chunkIdx)
		buildChunkAAD(aad[:], header, chunkIdx, flags)
		ct := gcm.Seal(ctBuf[:0], nonce[:], buf[:plainLen], aad[:])
		binary.BigEndian.PutUint32(frameHdr[0:4], uint32(len(ct)))
		frameHdr[4] = flags
		if _, err := w.Write(frameHdr[:]); err != nil {
			return 0, fmt.Errorf("write encrypted frame header: %w", err)
		}
		if _, err := w.Write(ct); err != nil {
			return 0, fmt.Errorf("write encrypted frame body: %w", err)
		}
		totalWritten += int64(frameHeaderSize + len(ct))
		if isFinal {
			return totalWritten, nil
		}
		buf[0] = buf[chunkSize]
		more, err := readChunk(r, buf[1:])
		if err != nil {
			return 0, err
		}
		n = 1 + more
		chunkIdx++
	}
}

func readChunk(r io.Reader, buf []byte) (int, error) {
	n, err := io.ReadFull(r, buf)
	if err != nil && !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrUnexpectedEOF) {
		return 0, fmt.Errorf("read backup plaintext: %w", err)
	}
	return n, nil
}

func decryptStream(r io.Reader, w io.Writer, passphrase string) error {
	br := bufio.NewReaderSize(r, 64<<10)
	var header [HeaderSize]byte
	if _, err := io.ReadFull(br, header[:]); err != nil {
		return ErrCorruptArchive
	}
	if !IsEncryptedBytes(header[:]) {
		return ErrCorruptArchive
	}
	if header[8] != EnvelopeVersion {
		return fmt.Errorf("%w: unsupported envelope version %d", ErrCorruptArchive, header[8])
	}
	if passphrase == "" {
		return ErrPassphraseRequired
	}
	gcm, err := newChunkGCM(passphrase, header[9:9+SaltSize])
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(w, 64<<10)
	if err := readEncryptedChunks(br, bw, gcm, header[:], header[9+SaltSize:HeaderSize]); err != nil {
		return err
	}
	return bw.Flush()
}

func readEncryptedChunks(r io.Reader, w io.Writer, gcm cipher.AEAD, header, baseNonce []byte) error {
	overhead := gcm.Overhead()
	maxFrame := uint32(StreamChunkSize + overhead)
	ctBuf := make([]byte, 0, maxFrame)
	ptBuf := make([]byte, 0, StreamChunkSize)
	var frameHdr [frameHeaderSize]byte
	var nonce [NonceSize]byte
	var aad [chunkAADSize]byte
	var chunkIdx uint64
	var totalPlain int64

	for {
		if _, err := io.ReadFull(r, frameHdr[:]); err != nil {
			return ErrCorruptArchive
		}
		frameLen := binary.BigEndian.Uint32(frameHdr[0:4])
		flags := frameHdr[4]
		if frameLen < uint32(overhead) || frameLen > maxFrame || (flags != frameFlagMore && flags != frameFlagFinal) {
			return ErrCorruptArchive
		}
		ct := ctBuf[:frameLen]
		if _, err := io.ReadFull(r, ct); err != nil {
			return ErrCorruptArchive
		}
		deriveChunkNonce(nonce[:], baseNonce, chunkIdx)
		buildChunkAAD(aad[:], header, chunkIdx, flags)
		plain, err := gcm.Open(ptBuf[:0], nonce[:], ct, aad[:])
		if err != nil {
			return ErrBadPassphrase
		}
		totalPlain += int64(len(plain))
		if totalPlain > MaxUncompressedBytes {
			return ErrZipBomb
		}
		if len(plain) > 0 {
			if _, err := w.Write(plain); err != nil {
				return fmt.Errorf("write decrypted archive: %w", err)
			}
		}
		if flags == frameFlagFinal {
			return ensureStreamEOF(r)
		}
		chunkIdx++
	}
}

func ensureStreamEOF(r io.Reader) error {
	var extra [1]byte
	n, err := r.Read(extra[:])
	if n > 0 || (err != nil && !errors.Is(err, io.EOF)) {
		return ErrCorruptArchive
	}
	return nil
}

type chunkedEncryptWriter struct {
	bw           *bufio.Writer
	gcm          cipher.AEAD
	header       [HeaderSize]byte
	baseNonce    []byte
	chunkSize    int
	buf          []byte
	ctBuf        []byte
	chunkIdx     uint64
	totalPlain   int64
	totalWritten int64
	closed       bool
}

func newChunkedEncryptWriter(w io.Writer, passphrase string, chunkSize int) (*chunkedEncryptWriter, error) {
	if passphrase == "" {
		return nil, ErrPassphraseRequired
	}
	if chunkSize <= 0 || chunkSize > StreamChunkSize {
		chunkSize = StreamChunkSize
	}
	header, baseNonce, gcm, err := initEncryptHeader(passphrase)
	if err != nil {
		return nil, err
	}
	bw := bufio.NewWriterSize(w, 64<<10)
	if _, err := bw.Write(header[:]); err != nil {
		return nil, fmt.Errorf("write encrypted header: %w", err)
	}
	return &chunkedEncryptWriter{
		bw:           bw,
		gcm:          gcm,
		header:       header,
		baseNonce:    baseNonce,
		chunkSize:    chunkSize,
		buf:          make([]byte, 0, chunkSize+1),
		ctBuf:        make([]byte, 0, chunkSize+gcm.Overhead()),
		totalWritten: int64(HeaderSize),
	}, nil
}

func (ew *chunkedEncryptWriter) Write(p []byte) (int, error) {
	if ew.closed {
		return 0, errors.New("write to closed encrypted backup writer")
	}
	if ew.totalPlain+int64(len(p)) > MaxUncompressedBytes {
		return 0, fmt.Errorf("%w: encrypted archive would exceed %d bytes", ErrBackupTooLarge, MaxUncompressedBytes)
	}
	written := 0
	for len(p) > 0 {
		space := ew.chunkSize + 1 - len(ew.buf)
		take := min(space, len(p))
		ew.buf = append(ew.buf, p[:take]...)
		p = p[take:]
		written += take
		ew.totalPlain += int64(take)
		if len(ew.buf) > ew.chunkSize {
			if err := ew.flushChunk(ew.chunkSize, frameFlagMore); err != nil {
				return written, err
			}
			rem := copy(ew.buf, ew.buf[ew.chunkSize:])
			ew.buf = ew.buf[:rem]
		}
	}
	return written, nil
}

func (ew *chunkedEncryptWriter) flushChunk(plainLen int, flags byte) error {
	var frameHdr [frameHeaderSize]byte
	var nonce [NonceSize]byte
	var aad [chunkAADSize]byte
	deriveChunkNonce(nonce[:], ew.baseNonce, ew.chunkIdx)
	buildChunkAAD(aad[:], ew.header[:], ew.chunkIdx, flags)
	ct := ew.gcm.Seal(ew.ctBuf[:0], nonce[:], ew.buf[:plainLen], aad[:])
	binary.BigEndian.PutUint32(frameHdr[0:4], uint32(len(ct)))
	frameHdr[4] = flags
	if _, err := ew.bw.Write(frameHdr[:]); err != nil {
		return fmt.Errorf("write encrypted frame header: %w", err)
	}
	if _, err := ew.bw.Write(ct); err != nil {
		return fmt.Errorf("write encrypted frame body: %w", err)
	}
	ew.totalWritten += int64(frameHeaderSize + len(ct))
	ew.chunkIdx++
	return nil
}

func (ew *chunkedEncryptWriter) Close() error {
	if ew.closed {
		return nil
	}
	ew.closed = true
	if err := ew.flushChunk(len(ew.buf), frameFlagFinal); err != nil {
		return err
	}
	ew.buf = ew.buf[:0]
	if err := ew.bw.Flush(); err != nil {
		return fmt.Errorf("flush encrypted archive: %w", err)
	}
	return nil
}

func decryptFileToZip(srcPath, dstZipPath, passphrase string) error {
	info, err := os.Stat(srcPath)
	if err != nil {
		return fmt.Errorf("stat encrypted backup: %w", err)
	}
	if info.Size() > MaxEncryptedBytes {
		return fmt.Errorf("%w: encrypted backup exceeds maximum size", ErrZipBomb)
	}
	src, err := os.Open(srcPath)
	if err != nil {
		return fmt.Errorf("open encrypted backup: %w", err)
	}
	defer src.Close()
	_, err = streamToAtomicFile(dstZipPath, func(w io.Writer) (int64, error) {
		return 0, decryptStream(src, w, passphrase)
	})
	return err
}

func streamToAtomicFile(dstPath string, writeFn func(io.Writer) (int64, error)) (int64, error) {
	dir := filepath.Dir(dstPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return 0, err
	}
	tmp, err := os.CreateTemp(dir, ".tona-stream-*")
	if err != nil {
		return 0, err
	}
	tmpPath := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpPath)
		}
	}()
	if runtime.GOOS != "windows" {
		_ = tmp.Chmod(0o600)
	}
	n, writeErr := writeFn(tmp)
	var syncErr error
	if writeErr == nil {
		syncErr = tmp.Sync()
	}
	closeErr := tmp.Close()
	if writeErr != nil {
		return 0, writeErr
	}
	if syncErr != nil {
		return 0, syncErr
	}
	if closeErr != nil {
		return 0, closeErr
	}
	if err := os.Rename(tmpPath, dstPath); err != nil {
		return 0, err
	}
	ok = true
	return n, nil
}

func zeroBytes(b []byte) {
	for i := range b {
		b[i] = 0
	}
}
