// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"encoding/xml"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	defaultS3MultipartThreshold int64 = 50 << 20
	defaultS3MultipartPartSize  int64 = 8 << 20
	maxS3ListPages                    = 100
	maxS3XMLBytes               int64 = 16 << 20
)

// S3Target implements RemoteTarget against any S3-compatible service using pure Go stdlib AWS SigV4.
type S3Target struct {
	endpoint           *url.URL
	bucket             string
	region             string
	prefix             string
	accessKey          string
	secretKey          string
	pathStyle          bool
	client             *http.Client
	now                func() time.Time
	multipartThreshold int64
	multipartPartSize  int64
}

// ValidateS3Config checks non-secret S3 configuration fields.
func ValidateS3Config(cfg S3Config) error {
	if _, err := ValidateRemoteURL(cfg.Endpoint, cfg.AllowInsecureHTTP); err != nil {
		return err
	}
	bucket := strings.TrimSpace(cfg.Bucket)
	if bucket == "" || strings.ContainsAny(bucket, "/\\ \t\r\n") {
		return fmt.Errorf("%w: S3 bucket name is required and cannot contain slashes or spaces", ErrInvalidConfig)
	}
	if _, err := NormalizeRemotePrefix(cfg.Prefix); err != nil {
		return err
	}
	if strings.TrimSpace(cfg.AccessKey) == "" {
		return fmt.Errorf("%w: S3 access key is required", ErrInvalidConfig)
	}
	return nil
}

// NewS3Target validates cfg and constructs an S3Target ready for remote backup operations.
func NewS3Target(cfg S3Config, secretKey string) (*S3Target, error) {
	if err := ValidateS3Config(cfg); err != nil {
		return nil, err
	}
	if strings.TrimSpace(secretKey) == "" {
		return nil, fmt.Errorf("%w: S3 secret key is required", ErrInvalidConfig)
	}
	u, err := ValidateRemoteURL(cfg.Endpoint, cfg.AllowInsecureHTTP)
	if err != nil {
		return nil, err
	}
	prefix, err := NormalizeRemotePrefix(cfg.Prefix)
	if err != nil {
		return nil, err
	}
	region := strings.TrimSpace(cfg.Region)
	if region == "" {
		region = DefaultS3Region
	}
	return &S3Target{
		endpoint:           u,
		bucket:             strings.TrimSpace(cfg.Bucket),
		region:             region,
		prefix:             prefix,
		accessKey:          strings.TrimSpace(cfg.AccessKey),
		secretKey:          secretKey,
		pathStyle:          shouldUseS3PathStyle(u, cfg.PathStyle),
		client:             NewRemoteHTTPClient(0),
		now:                time.Now,
		multipartThreshold: defaultS3MultipartThreshold,
		multipartPartSize:  defaultS3MultipartPartSize,
	}, nil
}

func shouldUseS3PathStyle(u *url.URL, explicit bool) bool {
	if explicit {
		return true
	}
	host := strings.ToLower(u.Hostname())
	if host == "localhost" || strings.HasSuffix(host, ".localhost") || net.ParseIP(host) != nil {
		return true
	}
	return !strings.HasSuffix(host, ".amazonaws.com")
}

func (t *S3Target) objectKey(filename string) string {
	if t.prefix == "" {
		return filename
	}
	return t.prefix + "/" + filename
}

func (t *S3Target) buildURL(key string, query url.Values) string {
	u := *t.endpoint
	basePath := strings.TrimRight(u.Path, "/")
	if t.pathStyle {
		u.Path = basePath + "/" + t.bucket
		if key != "" {
			u.Path += "/" + strings.TrimLeft(key, "/")
		}
	} else {
		u.Host = t.bucket + "." + u.Host
		if key != "" {
			u.Path = basePath + "/" + strings.TrimLeft(key, "/")
		} else if basePath == "" {
			u.Path = "/"
		}
	}
	if len(query) > 0 {
		u.RawQuery = query.Encode()
	} else {
		u.RawQuery = ""
	}
	return u.String()
}

type s3Req struct {
	method      string
	rawURL      string
	body        io.Reader
	contentLen  int64
	payloadHash string
	contentType string
}

func (t *S3Target) doSigned(ctx context.Context, p s3Req) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, p.method, p.rawURL, p.body)
	if err != nil {
		return nil, err
	}
	if p.contentLen >= 0 {
		req.ContentLength = p.contentLen
	}
	if p.contentType != "" {
		req.Header.Set("Content-Type", p.contentType)
	}
	signS3Request(req, t.accessKey, t.secretKey, t.region, p.payloadHash, t.now())
	return t.client.Do(req)
}

// Test verifies connectivity, credentials, and bucket existence via HeadBucket.
func (t *S3Target) Test(ctx context.Context) error {
	resp, err := t.doSigned(ctx, s3Req{method: http.MethodHead, rawURL: t.buildURL("", nil), payloadHash: emptySHA256Hex})
	if err != nil {
		return fmt.Errorf("connect to S3 endpoint: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	return mapS3Status(resp.StatusCode, "HeadBucket")
}

// Upload writes an encrypted .tona-backup archive using PutObject or S3 Multipart Upload (> 50 MiB).
func (t *S3Target) Upload(ctx context.Context, filename string, r io.Reader, size int64) error {
	if err := ValidateEncryptedRemoteFilename(filename); err != nil {
		return err
	}
	checked, err := verifyEncryptedStream(r)
	if err != nil {
		return err
	}
	key := t.objectKey(filename)
	if size < 0 || size > t.multipartThreshold {
		return t.uploadMultipart(ctx, key, checked)
	}
	return t.putSingleObject(ctx, key, checked, size)
}

func (t *S3Target) putSingleObject(ctx context.Context, key string, r io.Reader, size int64) error {
	body, actualSize, hashHex, cleanup, err := prepareHashedPayload(r, size)
	if err != nil {
		return err
	}
	defer cleanup()
	resp, err := t.doSigned(ctx, s3Req{
		method:      http.MethodPut,
		rawURL:      t.buildURL(key, nil),
		body:        body,
		contentLen:  actualSize,
		payloadHash: hashHex,
		contentType: "application/octet-stream",
	})
	if err != nil {
		return fmt.Errorf("S3 PutObject: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	return mapS3Status(resp.StatusCode, "PutObject")
}

type s3InitMultipartResult struct {
	UploadID string `xml:"UploadId"`
}

type s3CompleteMultipart struct {
	XMLName xml.Name         `xml:"http://s3.amazonaws.com/doc/2006-03-01/ CompleteMultipartUpload"`
	Parts   []s3UploadedPart `xml:"Part"`
}

type s3UploadedPart struct {
	PartNumber int    `xml:"PartNumber"`
	ETag       string `xml:"ETag"`
}

type s3CompleteMultipartResult struct {
	XMLName  xml.Name `xml:"CompleteMultipartUploadResult"`
	Location string   `xml:"Location"`
	Key      string   `xml:"Key"`
	ETag     string   `xml:"ETag"`
}

func (t *S3Target) uploadMultipart(ctx context.Context, key string, r io.Reader) error {
	uploadID, err := t.initMultipart(ctx, key)
	if err != nil {
		return err
	}
	parts, err := t.uploadAllParts(ctx, key, uploadID, r)
	if err != nil {
		t.abortMultipart(ctx, key, uploadID)
		return err
	}
	if err := t.completeMultipart(ctx, key, uploadID, parts); err != nil {
		t.abortMultipart(ctx, key, uploadID)
		return err
	}
	return nil
}

func (t *S3Target) initMultipart(ctx context.Context, key string) (string, error) {
	q := url.Values{"uploads": {""}}
	resp, err := t.doSigned(ctx, s3Req{
		method:      http.MethodPost,
		rawURL:      t.buildURL(key, q),
		payloadHash: emptySHA256Hex,
		contentType: "application/octet-stream",
	})
	if err != nil {
		return "", fmt.Errorf("S3 CreateMultipartUpload: %w", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err := mapS3Status(resp.StatusCode, "CreateMultipartUpload"); err != nil {
		return "", err
	}
	var out s3InitMultipartResult
	if err := xml.Unmarshal(body, &out); err != nil || out.UploadID == "" {
		return "", fmt.Errorf("S3 CreateMultipartUpload: invalid response")
	}
	return out.UploadID, nil
}

func (t *S3Target) uploadAllParts(ctx context.Context, key, uploadID string, r io.Reader) ([]s3UploadedPart, error) {
	partSize := t.multipartPartSize
	if partSize <= 0 {
		partSize = defaultS3MultipartPartSize
	}
	buf := make([]byte, partSize)
	var parts []s3UploadedPart
	for partNum := 1; ; partNum++ {
		n, readErr := io.ReadFull(r, buf)
		if n > 0 {
			etag, err := t.uploadPart(ctx, key, uploadID, partNum, buf[:n])
			if err != nil {
				return nil, err
			}
			parts = append(parts, s3UploadedPart{PartNumber: partNum, ETag: etag})
		}
		if readErr == io.EOF || readErr == io.ErrUnexpectedEOF {
			break
		}
		if readErr != nil {
			return nil, fmt.Errorf("read backup part %d: %w", partNum, readErr)
		}
	}
	if len(parts) == 0 {
		return nil, fmt.Errorf("%w: empty backup payload", ErrCorruptArchive)
	}
	return parts, nil
}

func (t *S3Target) uploadPart(ctx context.Context, key, uploadID string, partNum int, data []byte) (string, error) {
	q := url.Values{
		"partNumber": {fmt.Sprintf("%d", partNum)},
		"uploadId":   {uploadID},
	}
	resp, err := t.doSigned(ctx, s3Req{
		method:      http.MethodPut,
		rawURL:      t.buildURL(key, q),
		body:        bytes.NewReader(data),
		contentLen:  int64(len(data)),
		payloadHash: sha256Hex(data),
		contentType: "application/octet-stream",
	})
	if err != nil {
		return "", fmt.Errorf("S3 UploadPart %d: %w", partNum, err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if err := mapS3Status(resp.StatusCode, "UploadPart"); err != nil {
		return "", err
	}
	etag := strings.Trim(strings.TrimSpace(resp.Header.Get("ETag")), "\"")
	if etag == "" {
		return "", fmt.Errorf("S3 UploadPart %d: missing ETag", partNum)
	}
	return etag, nil
}

func (t *S3Target) completeMultipart(ctx context.Context, key, uploadID string, parts []s3UploadedPart) error {
	payload, err := xml.Marshal(s3CompleteMultipart{Parts: parts})
	if err != nil {
		return err
	}
	q := url.Values{"uploadId": {uploadID}}
	resp, err := t.doSigned(ctx, s3Req{
		method:      http.MethodPost,
		rawURL:      t.buildURL(key, q),
		body:        bytes.NewReader(payload),
		contentLen:  int64(len(payload)),
		payloadHash: sha256Hex(payload),
		contentType: "application/xml",
	})
	if err != nil {
		return fmt.Errorf("S3 CompleteMultipartUpload: %w", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if err != nil {
		return fmt.Errorf("S3 CompleteMultipartUpload: read response: %w", err)
	}
	if err := mapS3StatusBody(resp.StatusCode, "CompleteMultipartUpload", body); err != nil {
		return err
	}
	return validateCompleteMultipartBody(body)
}

func validateCompleteMultipartBody(body []byte) error {
	trimmed := bytes.TrimSpace(body)
	if code := parseS3ErrorCode(trimmed); code != "" {
		return fmt.Errorf("S3 CompleteMultipartUpload: %s", code)
	}
	var res s3CompleteMultipartResult
	if err := xml.Unmarshal(trimmed, &res); err != nil {
		return fmt.Errorf("S3 CompleteMultipartUpload: unexpected response body: %w", err)
	}
	if strings.TrimSpace(res.ETag) == "" && strings.TrimSpace(res.Location) == "" && strings.TrimSpace(res.Key) == "" {
		return fmt.Errorf("S3 CompleteMultipartUpload: unexpected response body")
	}
	return nil
}

func (t *S3Target) abortMultipart(ctx context.Context, key, uploadID string) {
	abortCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), remoteAbortTimeout)
	defer cancel()
	q := url.Values{"uploadId": {uploadID}}
	resp, err := t.doSigned(abortCtx, s3Req{method: http.MethodDelete, rawURL: t.buildURL(key, q), payloadHash: emptySHA256Hex})
	if err == nil && resp != nil {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1024))
		_ = resp.Body.Close()
	}
}

type s3ListResult struct {
	IsTruncated           bool       `xml:"IsTruncated"`
	NextContinuationToken string     `xml:"NextContinuationToken"`
	Contents              []s3Object `xml:"Contents"`
}

type s3Object struct {
	Key          string `xml:"Key"`
	LastModified string `xml:"LastModified"`
	Size         int64  `xml:"Size"`
}

// List returns all Tona backup archives stored under the configured bucket/prefix, newest-first.
func (t *S3Target) List(ctx context.Context) ([]ArchiveInfo, error) {
	prefix := ""
	if t.prefix != "" {
		prefix = t.prefix + "/"
	}
	var out []ArchiveInfo
	token := ""
	for page := 0; page < maxS3ListPages; page++ {
		res, err := t.listPage(ctx, prefix, token)
		if err != nil {
			return nil, err
		}
		for _, obj := range res.Contents {
			name := strings.TrimPrefix(obj.Key, prefix)
			if strings.Contains(name, "/") || !ArchiveNamePattern.MatchString(name) {
				continue
			}
			out = append(out, ArchiveInfo{
				Filename:   name,
				Size:       obj.Size,
				ModifiedAt: normalizeS3Time(obj.LastModified),
				Encrypted:  strings.HasSuffix(name, ".tona-backup"),
			})
		}
		if !res.IsTruncated || res.NextContinuationToken == "" {
			break
		}
		token = res.NextContinuationToken
	}
	sortArchivesNewestFirst(out)
	return out, nil
}

func (t *S3Target) listPage(ctx context.Context, prefix, token string) (*s3ListResult, error) {
	q := url.Values{"list-type": {"2"}}
	if prefix != "" {
		q.Set("prefix", prefix)
	}
	if token != "" {
		q.Set("continuation-token", token)
	}
	resp, err := t.doSigned(ctx, s3Req{method: http.MethodGet, rawURL: t.buildURL("", q), payloadHash: emptySHA256Hex})
	if err != nil {
		return nil, fmt.Errorf("S3 ListObjectsV2: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxS3XMLBytes))
	if err != nil {
		return nil, fmt.Errorf("read S3 listing: %w", err)
	}
	if err := mapS3Status(resp.StatusCode, "ListObjectsV2"); err != nil {
		return nil, err
	}
	var res s3ListResult
	if err := xml.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("parse S3 listing XML: %w", err)
	}
	return &res, nil
}

func normalizeS3Time(raw string) string {
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if ts, err := time.Parse(layout, strings.TrimSpace(raw)); err == nil {
			return ts.UTC().Format(time.RFC3339)
		}
	}
	return strings.TrimSpace(raw)
}

// Download streams filename from S3 into w, enforcing maxBytes to block oversized responses.
func (t *S3Target) Download(ctx context.Context, filename string, w io.Writer, maxBytes int64) (int64, error) {
	if err := ValidateRemoteFilename(filename); err != nil {
		return 0, err
	}
	resp, err := t.doSigned(ctx, s3Req{method: http.MethodGet, rawURL: t.buildURL(t.objectKey(filename), nil), payloadHash: emptySHA256Hex})
	if err != nil {
		return 0, fmt.Errorf("S3 GetObject: %w", err)
	}
	defer resp.Body.Close()
	if err := mapS3Status(resp.StatusCode, "GetObject"); err != nil {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return 0, err
	}
	if maxBytes > 0 && resp.ContentLength > maxBytes {
		return 0, fmt.Errorf("%w: remote backup exceeds maximum size", ErrZipBomb)
	}
	return copyBounded(w, resp.Body, maxBytes)
}

// Delete removes filename from S3 after validating it against ArchiveNamePattern.
func (t *S3Target) Delete(ctx context.Context, filename string) error {
	if err := ValidateRemoteFilename(filename); err != nil {
		return err
	}
	resp, err := t.doSigned(ctx, s3Req{method: http.MethodDelete, rawURL: t.buildURL(t.objectKey(filename), nil), payloadHash: emptySHA256Hex})
	if err != nil {
		return fmt.Errorf("S3 DeleteObject: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode == http.StatusNotFound {
		return nil
	}
	return mapS3Status(resp.StatusCode, "DeleteObject")
}
