// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/pkg/sftp"
	"golang.org/x/crypto/ssh"
)

func openOSFile(p string) (io.ReadCloser, error) { return os.Open(p) }

type testSFTPServer struct {
	host        string
	port        int
	fingerprint string
	rootDir     string
	listener    net.Listener
}

func startTestSFTPServer(t *testing.T, user, password string, authorizedPub ssh.PublicKey) *testSFTPServer {
	t.Helper()
	_, hostPriv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("gen host key: %v", err)
	}
	hostSigner, err := ssh.NewSignerFromKey(hostPriv)
	if err != nil {
		t.Fatalf("host signer: %v", err)
	}
	cfg := &ssh.ServerConfig{
		PasswordCallback: func(c ssh.ConnMetadata, pass []byte) (*ssh.Permissions, error) {
			if c.User() == user && password != "" && string(pass) == password {
				return &ssh.Permissions{}, nil
			}
			return nil, errors.New("bad password")
		},
		PublicKeyCallback: func(c ssh.ConnMetadata, pub ssh.PublicKey) (*ssh.Permissions, error) {
			if c.User() == user && authorizedPub != nil && bytes.Equal(pub.Marshal(), authorizedPub.Marshal()) {
				return &ssh.Permissions{}, nil
			}
			return nil, errors.New("bad public key")
		},
	}
	cfg.AddHostKey(hostSigner)

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen sftp: %v", err)
	}
	rootDir := t.TempDir()
	host, portStr, _ := net.SplitHostPort(ln.Addr().String())
	port, _ := strconv.Atoi(portStr)
	ts := &testSFTPServer{
		host:        host,
		port:        port,
		fingerprint: ssh.FingerprintSHA256(hostSigner.PublicKey()),
		rootDir:     rootDir,
		listener:    ln,
	}
	go ts.acceptLoop(cfg)
	t.Cleanup(func() { _ = ln.Close() })
	return ts
}

func (s *testSFTPServer) acceptLoop(cfg *ssh.ServerConfig) {
	for {
		conn, err := s.listener.Accept()
		if err != nil {
			return
		}
		go s.handleConn(conn, cfg)
	}
}

func (s *testSFTPServer) handleConn(conn net.Conn, cfg *ssh.ServerConfig) {
	defer conn.Close()
	_, chans, reqs, err := ssh.NewServerConn(conn, cfg)
	if err != nil {
		return
	}
	go ssh.DiscardRequests(reqs)
	for ch := range chans {
		if ch.ChannelType() != "session" {
			_ = ch.Reject(ssh.UnknownChannelType, "unsupported")
			continue
		}
		channel, requests, err := ch.Accept()
		if err != nil {
			continue
		}
		go s.serveSFTPSession(channel, requests)
	}
}

func (s *testSFTPServer) serveSFTPSession(channel ssh.Channel, requests <-chan *ssh.Request) {
	defer channel.Close()
	for req := range requests {
		ok := req.Type == "subsystem" && len(req.Payload) >= 4 && string(req.Payload[4:]) == "sftp"
		_ = req.Reply(ok, nil)
		if ok {
			srv, err := sftp.NewServer(channel, sftp.WithServerWorkingDirectory(s.rootDir))
			if err != nil {
				return
			}
			_ = srv.Serve()
			return
		}
	}
}

func generateTestEd25519Key(t *testing.T, passphrase string) (string, ssh.PublicKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("gen client key: %v", err)
	}
	var block *pem.Block
	if passphrase != "" {
		block, err = ssh.MarshalPrivateKeyWithPassphrase(priv, "", []byte(passphrase))
	} else {
		block, err = ssh.MarshalPrivateKey(priv, "")
	}
	if err != nil {
		t.Fatalf("marshal private key: %v", err)
	}
	sshPub, err := ssh.NewPublicKey(pub)
	if err != nil {
		t.Fatalf("new ssh pub: %v", err)
	}
	return string(pem.EncodeToMemory(block)), sshPub
}

func TestSFTPHostKeyPinningAndPasswordAuth(t *testing.T) {
	ctx := context.Background()
	srv := startTestSFTPServer(t, "tonauser", "sftp-pass-123", nil)

	fp, keyType, err := ProbeSFTPHostKey(ctx, srv.host, srv.port)
	if err != nil || fp != srv.fingerprint || keyType != "ssh-ed25519" {
		t.Fatalf("probe = (%q, %q, %v); want (%q, ssh-ed25519, nil)", fp, keyType, err, srv.fingerprint)
	}

	unpinned, _ := NewSFTPTarget(SFTPConfig{
		Host: srv.host, Port: srv.port, Username: "tonauser", AuthMode: SFTPAuthPassword,
	}, RemoteSecrets{SFTPPassword: "sftp-pass-123"})
	if err := unpinned.Test(ctx); !errors.Is(err, ErrHostKeyUnknown) {
		t.Fatalf("unpinned Test err = %v; want ErrHostKeyUnknown", err)
	}

	mitm, _ := NewSFTPTarget(SFTPConfig{
		Host: srv.host, Port: srv.port, Username: "tonauser", AuthMode: SFTPAuthPassword,
		HostKeyFingerprint: "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
	}, RemoteSecrets{SFTPPassword: "sftp-pass-123"})
	if err := mitm.Test(ctx); !errors.Is(err, ErrHostKeyMismatch) {
		t.Fatalf("mismatched host key Test err = %v; want ErrHostKeyMismatch", err)
	}

	pwTarget, err := NewSFTPTarget(SFTPConfig{
		Host: srv.host, Port: srv.port, Username: "tonauser",
		AuthMode: SFTPAuthPassword, HostKeyFingerprint: fp,
	}, RemoteSecrets{SFTPPassword: "sftp-pass-123"})
	if err != nil || pwTarget.Test(ctx) != nil {
		t.Fatalf("password SFTP target failed: err=%v", err)
	}
	badPw, _ := NewSFTPTarget(SFTPConfig{
		Host: srv.host, Port: srv.port, Username: "tonauser",
		AuthMode: SFTPAuthPassword, HostKeyFingerprint: fp,
	}, RemoteSecrets{SFTPPassword: "wrong-password"})
	if err := badPw.Test(ctx); !errors.Is(err, ErrRemoteAuth) {
		t.Fatalf("wrong SFTP password err = %v; want ErrRemoteAuth", err)
	}
}

func TestSFTPEncryptedKeyRoundTrip(t *testing.T) {
	ctx := context.Background()
	privPEM, pubKey := generateTestEd25519Key(t, "ssh-key-pass")
	srv := startTestSFTPServer(t, "tonauser", "", pubKey)
	// Relative to the server's working directory: an SFTP path is POSIX, and a Windows drive path ("C:/...") is not
	// absolute to it, so the server would join it to its working directory again.
	remoteDir := "backups/tona"

	keyTarget, err := NewSFTPTarget(SFTPConfig{
		Host: srv.host, Port: srv.port, Username: "tonauser",
		RemotePath: remoteDir, AuthMode: SFTPAuthKey, HostKeyFingerprint: srv.fingerprint,
	}, RemoteSecrets{SFTPPrivateKey: privPEM, SFTPKeyPassphrase: "ssh-key-pass"})
	if err != nil || keyTarget.Test(ctx) != nil {
		t.Fatalf("SFTP key Test failed: %v", err)
	}
	if err := keyTarget.Upload(ctx, "tona-backup-2026-12-10-020000.zip", strings.NewReader("PK\x03\x04"), 4); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("unencrypted zip err = %v; want ErrRemoteEncryptionRequired", err)
	}
	if _, err := keyTarget.Download(ctx, "../escape.tona-backup", io.Discard, 1024); !errors.Is(err, ErrInvalidRemoteFilename) {
		t.Fatalf("traversal download err = %v; want ErrInvalidRemoteFilename", err)
	}

	dataDir := seedWorkspace(t)
	bkpPass := "sftp-archive-pass"
	created, err := Create(CreateOptions{DataDir: dataDir, OutPath: t.TempDir(), Passphrase: bkpPass, AppVersion: "1.0.0"})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	encBytes, err := os.ReadFile(created.Path)
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 3; i++ {
		name := fmt.Sprintf("tona-backup-2026-12-0%d-020000.tona-backup", i)
		if err := keyTarget.Upload(ctx, name, bytes.NewReader(encBytes), int64(len(encBytes))); err != nil {
			t.Fatalf("SFTP Upload #%d: %v", i, err)
		}
	}
	removed, err := PruneRemote(ctx, keyTarget, 2)
	if err != nil || removed != 1 {
		t.Fatalf("PruneRemote = (%d, %v); want (1, nil)", removed, err)
	}
	list, err := keyTarget.List(ctx)
	if err != nil || len(list) != 2 {
		t.Fatalf("SFTP List = %+v, err=%v; want 2", list, err)
	}
	verifyAndRestoreRemote(t, keyTarget, list[0].Filename, bkpPass)
}
