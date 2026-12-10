// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/xml"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"time"
)

const (
	sigV4Algorithm = "AWS4-HMAC-SHA256"
	sigV4Service   = "s3"
	sigV4Request   = "aws4_request"
	emptySHA256Hex = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)

// signS3Request applies AWS Signature Version 4 (AWS4-HMAC-SHA256) headers to req.
func signS3Request(req *http.Request, accessKey, secretKey, region, payloadSHA256 string, now time.Time) {
	if payloadSHA256 == "" {
		payloadSHA256 = emptySHA256Hex
	}
	if region == "" {
		region = DefaultS3Region
	}
	ts := now.UTC()
	amzDate := ts.Format("20060102T150405Z")
	dateStamp := ts.Format("20060102")

	host := req.Host
	if host == "" {
		host = req.URL.Host
		req.Host = host
	}
	req.Header.Set("X-Amz-Date", amzDate)
	req.Header.Set("X-Amz-Content-Sha256", payloadSHA256)

	canonHeaders, signedHeaders := canonicalS3Headers(req, host)
	canonReq := strings.Join([]string{
		req.Method,
		canonicalS3URI(req.URL.Path),
		canonicalS3Query(req.URL.Query()),
		canonHeaders,
		signedHeaders,
		payloadSHA256,
	}, "\n")

	scope := fmt.Sprintf("%s/%s/%s/%s", dateStamp, region, sigV4Service, sigV4Request)
	reqHash := sha256Hex([]byte(canonReq))
	stringToSign := strings.Join([]string{
		sigV4Algorithm,
		amzDate,
		scope,
		reqHash,
	}, "\n")

	sigKey := deriveSigV4Key(secretKey, dateStamp, region, sigV4Service)
	signature := hex.EncodeToString(hmacSHA256(sigKey, []byte(stringToSign)))
	auth := fmt.Sprintf("%s Credential=%s/%s, SignedHeaders=%s, Signature=%s",
		sigV4Algorithm, accessKey, scope, signedHeaders, signature)
	req.Header.Set("Authorization", auth)
}

func canonicalS3URI(p string) string {
	if p == "" {
		return "/"
	}
	segs := strings.Split(p, "/")
	for i, seg := range segs {
		segs[i] = awsURIEncode(seg)
	}
	out := strings.Join(segs, "/")
	if !strings.HasPrefix(out, "/") {
		out = "/" + out
	}
	return out
}

func canonicalS3Query(q url.Values) string {
	if len(q) == 0 {
		return ""
	}
	type pair struct{ k, v string }
	var pairs []pair
	for k, vals := range q {
		ek := awsURIEncode(k)
		if len(vals) == 0 {
			pairs = append(pairs, pair{ek, ""})
			continue
		}
		for _, v := range vals {
			pairs = append(pairs, pair{ek, awsURIEncode(v)})
		}
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].k != pairs[j].k {
			return pairs[i].k < pairs[j].k
		}
		return pairs[i].v < pairs[j].v
	})
	var b strings.Builder
	for i, p := range pairs {
		if i > 0 {
			b.WriteByte('&')
		}
		b.WriteString(p.k)
		b.WriteByte('=')
		b.WriteString(p.v)
	}
	return b.String()
}

func canonicalS3Headers(req *http.Request, host string) (string, string) {
	headers := map[string][]string{
		"host": {strings.TrimSpace(host)},
	}
	for k, vals := range req.Header {
		lk := strings.ToLower(k)
		if lk == "authorization" || lk == "user-agent" || lk == "accept-encoding" {
			continue
		}
		if lk == "host" || lk == "content-type" || lk == "content-md5" || strings.HasPrefix(lk, "x-amz-") {
			cleaned := make([]string, 0, len(vals))
			for _, v := range vals {
				cleaned = append(cleaned, collapseHeaderSpaces(v))
			}
			headers[lk] = cleaned
		}
	}
	keys := make([]string, 0, len(headers))
	for k := range headers {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var canon strings.Builder
	for _, k := range keys {
		canon.WriteString(k)
		canon.WriteByte(':')
		canon.WriteString(strings.Join(headers[k], ","))
		canon.WriteByte('\n')
	}
	return canon.String(), strings.Join(keys, ";")
}

func collapseHeaderSpaces(v string) string {
	return strings.Join(strings.Fields(strings.TrimSpace(v)), " ")
}

func awsURIEncode(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
			c == '-' || c == '_' || c == '.' || c == '~' {
			b.WriteByte(c)
		} else {
			fmt.Fprintf(&b, "%%%02X", c)
		}
	}
	return b.String()
}

func deriveSigV4Key(secretKey, dateStamp, region, service string) []byte {
	kDate := hmacSHA256([]byte("AWS4"+secretKey), []byte(dateStamp))
	kRegion := hmacSHA256(kDate, []byte(region))
	kService := hmacSHA256(kRegion, []byte(service))
	return hmacSHA256(kService, []byte(sigV4Request))
}

func hmacSHA256(key, data []byte) []byte {
	mac := hmac.New(sha256.New, key)
	_, _ = mac.Write(data)
	return mac.Sum(nil)
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func mapS3Status(code int, op string) error {
	return mapS3StatusBody(code, op, nil)
}

func mapS3StatusBody(code int, op string, body []byte) error {
	if code >= 200 && code < 300 {
		return nil
	}
	s3Code := parseS3ErrorCode(body)
	if code == http.StatusUnauthorized || code == http.StatusForbidden {
		return fmt.Errorf("%w (S3 %s returned HTTP %d)", ErrRemoteAuth, op, code)
	}
	if code == http.StatusNotFound {
		return fmt.Errorf("%w (S3 %s returned HTTP 404)", ErrRemoteNotFound, op)
	}
	if s3Code != "" {
		return fmt.Errorf("S3 %s failed with HTTP %d (%s)", op, code, s3Code)
	}
	return fmt.Errorf("S3 %s failed with HTTP %d", op, code)
}

func parseS3ErrorCode(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	var errXML struct {
		Code    string `xml:"Code"`
		Message string `xml:"Message"`
	}
	if err := xml.Unmarshal(body, &errXML); err != nil {
		return ""
	}
	if errXML.Code != "" && errXML.Message != "" {
		return errXML.Code + ": " + errXML.Message
	}
	return errXML.Code
}

func prepareHashedPayload(r io.Reader, declaredSize int64) (io.Reader, int64, string, func(), error) {
	noop := func() {}
	if rs, ok := r.(io.ReadSeeker); ok {
		pos, err := rs.Seek(0, io.SeekCurrent)
		if err == nil {
			h := sha256.New()
			n, copyErr := io.Copy(h, rs)
			if copyErr != nil {
				return nil, 0, "", noop, fmt.Errorf("hash upload payload: %w", copyErr)
			}
			if _, seekErr := rs.Seek(pos, io.SeekStart); seekErr != nil {
				return nil, 0, "", noop, fmt.Errorf("rewind upload payload: %w", seekErr)
			}
			return rs, n, hex.EncodeToString(h.Sum(nil)), noop, nil
		}
	}
	if declaredSize >= 0 && declaredSize <= 8<<20 {
		data, err := io.ReadAll(io.LimitReader(r, (8<<20)+1))
		if err != nil {
			return nil, 0, "", noop, fmt.Errorf("read upload payload: %w", err)
		}
		return bytes.NewReader(data), int64(len(data)), sha256Hex(data), noop, nil
	}
	return spoolHashedTemp(r)
}

func spoolHashedTemp(r io.Reader) (io.Reader, int64, string, func(), error) {
	tmpDir, err := makePrivateTempDir("", "tona-s3-spool-*")
	if err != nil {
		return nil, 0, "", func() {}, err
	}
	cleanup := func() { _ = os.RemoveAll(tmpDir) }
	f, err := os.OpenFile(tmpDir+"/payload", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o600)
	if err != nil {
		cleanup()
		return nil, 0, "", func() {}, err
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), r)
	if err != nil {
		_ = f.Close()
		cleanup()
		return nil, 0, "", func() {}, err
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		_ = f.Close()
		cleanup()
		return nil, 0, "", func() {}, err
	}
	return f, n, hex.EncodeToString(h.Sum(nil)), func() { _ = f.Close(); cleanup() }, nil
}
