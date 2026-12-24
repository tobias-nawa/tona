// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package extract provides pure-Go, zero-dependency document, structured data, image, and media helpers
// hardened against ZIP bombs, XML entity expansion, and oversized image headers.
package extract

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// MaxInputBytes caps any input accepted for extraction (matches Sources/Documents 50 MiB limit).
const MaxInputBytes = 50 << 20

// Sentinel errors returned for clear user-facing diagnostics.
var (
	ErrPasswordProtected = errors.New("password-protected file")
	ErrZipBomb           = errors.New("archive exceeds safe decompression limits")
	ErrUnsupported       = errors.New("unsupported file format")
	ErrTooLarge          = errors.New("file is too large")
)

// ArchiveNotice explains why uploaded archives are kept read-only without extraction.
const ArchiveNotice = "Cannot open archives directly; stored in your library. Add a short description or tags so you can find it later."

// Category groups file extensions into universal ingestion families.
type Category string

const (
	CategoryUnknown    Category = ""
	CategoryOffice     Category = "office"
	CategoryStructured Category = "structured"
	CategoryImage      Category = "image"
	CategoryAudio      Category = "audio"
	CategoryPDF        Category = "pdf"
	CategoryArchive    Category = "archive"
)

// Page holds extracted text or an OCR-ready image for one logical page, slide, or chapter.
type Page struct {
	N           int
	Text        string
	NeedsOCR    bool
	ImageMime   string
	ImageBase64 string
	OCRContext  string
}

// StructuredMeta carries deterministic fields extracted from structured formats such as XRechnung/UBL XML or EML.
type StructuredMeta struct {
	DocType    string
	Title      string
	Sender     string
	InvoiceID  string
	DocDate    string
	DueDate    string
	Amount     string
	Currency   string
	Tags       []string
	Structured map[string]any
}

// Result is the normalized output of Extract.
type Result struct {
	Category Category
	Mime     string
	Pages    []Page
	Meta     *StructuredMeta
	Warnings []string
}

// SheetData holds one extracted spreadsheet table (e.g., from .ods).
type SheetData struct {
	Name string
	Rows [][]string
}

// Markdown renders all extracted text pages into one clean Markdown string for Sources and search indexing.
// Output is capped at maxExtractedText so multi-page results cannot expand unboundedly in memory.
func (r *Result) Markdown() string {
	if r == nil || len(r.Pages) == 0 {
		return ""
	}
	var sb strings.Builder
	multi := len(r.Pages) > 1
	for _, p := range r.Pages {
		if sb.Len() >= maxExtractedText {
			break
		}
		txt := strings.TrimSpace(p.Text)
		if txt == "" {
			continue
		}
		if multi {
			writeCappedUTF8(&sb, []byte(fmt.Sprintf("## Page %d\n\n", p.N)), maxExtractedText)
			writeCappedUTF8(&sb, []byte(txt), maxExtractedText)
			writeCappedUTF8(&sb, []byte("\n\n"), maxExtractedText)
		} else {
			writeCappedUTF8(&sb, []byte(txt), maxExtractedText)
			writeCappedUTF8(&sb, []byte("\n"), maxExtractedText)
		}
	}
	return strings.TrimSpace(sb.String())
}

// CategoryOf classifies filename by extension.
func CategoryOf(filename string) Category {
	ext := strings.ToLower(filepath.Ext(strings.TrimSpace(filename)))
	if cat, ok := extCategories[ext]; ok {
		return cat
	}
	return CategoryUnknown
}

// CategoryOfBytes classifies filename by extension, falling back to text sniffing for unknown extensions.
func CategoryOfBytes(filename string, data []byte) Category {
	if cat := CategoryOf(filename); cat != CategoryUnknown {
		return cat
	}
	if LooksLikeText(data) {
		return CategoryStructured
	}
	return CategoryUnknown
}

// IsArchive reports whether filename has a compressed archive extension that must not be extracted.
func IsArchive(filename string) bool { return CategoryOf(filename) == CategoryArchive }

// IsAudio reports whether filename has a supported audio extension.
func IsAudio(filename string) bool { return CategoryOf(filename) == CategoryAudio }

// IsImage reports whether filename has a supported image extension (including SVG and convertible formats).
func IsImage(filename string) bool { return CategoryOf(filename) == CategoryImage }

// IsOCRImage reports whether filename requires vision OCR (excludes direct-text SVG).
func IsOCRImage(filename string) bool {
	ext := strings.ToLower(filepath.Ext(strings.TrimSpace(filename)))
	return CategoryOf(filename) == CategoryImage && ext != ".svg"
}

// IsTabular reports whether filename is a tabular spreadsheet (.csv, .tsv, .xlsx, .xlsm, .ods).
func IsTabular(filename string) bool {
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(filename))) {
	case ".csv", ".tsv", ".xlsx", ".xlsm", ".ods":
		return true
	}
	return false
}

// MimeOf returns a standard MIME type for filename.
func MimeOf(filename string) string {
	ext := strings.ToLower(filepath.Ext(strings.TrimSpace(filename)))
	if m, ok := extMimes[ext]; ok {
		return m
	}
	return "application/octet-stream"
}

// Extract parses Office, E-Book, Email, Structured Data/Code/XML/HTML, and Image/SVG files into normalized pages.
// PDF and Audio files return ErrUnsupported here because they are handled by dedicated parsers/transcribers.
func Extract(ctx context.Context, filename string, data []byte) (*Result, error) {
	if len(data) == 0 {
		return nil, errors.New("file is empty")
	}
	if len(data) > MaxInputBytes {
		return nil, ErrTooLarge
	}
	ext := strings.ToLower(filepath.Ext(strings.TrimSpace(filename)))
	cat := CategoryOfBytes(filename, data)
	switch cat {
	case CategoryOffice:
		return extractOffice(ctx, ext, data)
	case CategoryStructured:
		return extractStructured(ctx, ext, filename, data)
	case CategoryImage:
		return extractImage(ctx, ext, filename, data)
	case CategoryArchive:
		return extractArchive(ext, filename, data), nil
	default:
		return nil, fmt.Errorf("%w: %q", ErrUnsupported, ext)
	}
}

// extractArchive records safe read-only metadata for an archive without opening or decompressing it.
func extractArchive(ext, filename string, data []byte) *Result {
	base := filepath.Base(strings.TrimSpace(filename))
	title := strings.TrimSuffix(base, filepath.Ext(base))
	if strings.HasSuffix(strings.ToLower(title), ".tar") {
		title = strings.TrimSuffix(title, filepath.Ext(title))
	}
	return &Result{
		Category: CategoryArchive,
		Mime:     MimeOf(filename),
		Pages:    []Page{{N: 1, Text: ArchiveNotice}},
		Meta: &StructuredMeta{
			DocType: "Other",
			Title:   title,
			Tags:    []string{"archive"},
			Structured: map[string]any{
				"format":     "archive",
				"extension":  ext,
				"size_bytes": len(data),
				"read_only":  true,
			},
		},
		Warnings: []string{ArchiveNotice},
	}
}

func extractOffice(ctx context.Context, ext string, data []byte) (*Result, error) {
	switch ext {
	case ".docx":
		return extractDOCX(data)
	case ".pptx":
		return extractPPTX(data)
	case ".odt":
		return extractODT(data)
	case ".ods":
		return extractODSResult(data)
	case ".odp":
		return extractODP(data)
	case ".rtf":
		return extractRTF(data)
	case ".epub":
		return extractEPUB(ctx, data)
	case ".eml":
		return extractEML(data)
	default:
		return nil, fmt.Errorf("%w: %q", ErrUnsupported, ext)
	}
}

func extractImage(ctx context.Context, ext, filename string, data []byte) (*Result, error) {
	mime := MimeOf(filename)
	switch ext {
	case ".svg":
		return extractSVG(data)
	case ".png", ".jpg", ".jpeg", ".webp":
		return &Result{
			Category: CategoryImage,
			Mime:     mime,
			Pages: []Page{{
				N:           1,
				NeedsOCR:    true,
				ImageMime:   mime,
				ImageBase64: base64.StdEncoding.EncodeToString(data),
			}},
		}, nil
	case ".gif":
		return extractGIF(data)
	case ".bmp":
		return extractBMP(data)
	case ".tif", ".tiff":
		return extractTIFF(ctx, data)
	case ".heic", ".heif", ".avif":
		return extractConvertibleImage(ctx, ext, data)
	default:
		return nil, fmt.Errorf("%w: %q", ErrUnsupported, ext)
	}
}

var extCategories = map[string]Category{
	".pdf": CategoryPDF,
	// Category 1: Office, E-Books, Email
	".docx": CategoryOffice, ".pptx": CategoryOffice,
	".odt": CategoryOffice, ".ods": CategoryOffice, ".odp": CategoryOffice,
	".rtf": CategoryOffice, ".epub": CategoryOffice, ".eml": CategoryOffice,
	// Category 2: Structured Text, Data, Configs, E-Invoices, Code
	".txt": CategoryStructured, ".md": CategoryStructured, ".markdown": CategoryStructured,
	".csv": CategoryStructured, ".tsv": CategoryStructured,
	".json": CategoryStructured, ".jsonl": CategoryStructured,
	".yaml": CategoryStructured, ".yml": CategoryStructured,
	".toml": CategoryStructured, ".ini": CategoryStructured, ".conf": CategoryStructured,
	".html": CategoryStructured, ".htm": CategoryStructured,
	".xml": CategoryStructured, ".ics": CategoryStructured, ".vcf": CategoryStructured,
	".log": CategoryStructured, ".sql": CategoryStructured, ".py": CategoryStructured,
	".go": CategoryStructured, ".ts": CategoryStructured, ".tsx": CategoryStructured,
	".js": CategoryStructured, ".jsx": CategoryStructured, ".rs": CategoryStructured,
	".c": CategoryStructured, ".cpp": CategoryStructured, ".cc": CategoryStructured,
	".h": CategoryStructured, ".hpp": CategoryStructured, ".sh": CategoryStructured,
	".java": CategoryStructured, ".cs": CategoryStructured, ".css": CategoryStructured,
	// Category 3: Images & Scans
	".png": CategoryImage, ".jpg": CategoryImage, ".jpeg": CategoryImage, ".webp": CategoryImage,
	".gif": CategoryImage, ".bmp": CategoryImage, ".tif": CategoryImage, ".tiff": CategoryImage,
	".svg": CategoryImage, ".heic": CategoryImage, ".heif": CategoryImage, ".avif": CategoryImage,
	// Category 4: Audio
	".wav": CategoryAudio, ".mp3": CategoryAudio, ".m4a": CategoryAudio,
	".flac": CategoryAudio, ".ogg": CategoryAudio, ".oga": CategoryAudio,
	".opus": CategoryAudio, ".webm": CategoryAudio, ".aac": CategoryAudio, ".aiff": CategoryAudio,
	".aif": CategoryAudio, ".caf": CategoryAudio,
	// Category 5: Read-only Archives (stored without extraction)
	".zip": CategoryArchive, ".tar": CategoryArchive, ".tgz": CategoryArchive,
	".gz": CategoryArchive, ".bz2": CategoryArchive, ".xz": CategoryArchive,
	".7z": CategoryArchive, ".rar": CategoryArchive,
}

var extMimes = map[string]string{
	".pdf":      "application/pdf",
	".docx":     "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
	".pptx":     "application/vnd.openxmlformats-officedocument.presentationml.presentation",
	".xlsx":     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
	".xlsm":     "application/vnd.ms-excel.sheet.macroenabled.12",
	".odt":      "application/vnd.oasis.opendocument.text",
	".ods":      "application/vnd.oasis.opendocument.spreadsheet",
	".odp":      "application/vnd.oasis.opendocument.presentation",
	".rtf":      "application/rtf",
	".epub":     "application/epub+zip",
	".eml":      "message/rfc822",
	".txt":      "text/plain",
	".md":       "text/markdown",
	".markdown": "text/markdown",
	".csv":      "text/csv",
	".tsv":      "text/tab-separated-values",
	".json":     "application/json",
	".jsonl":    "application/x-ndjson",
	".yaml":     "text/yaml",
	".yml":      "text/yaml",
	".toml":     "text/plain",
	".ini":      "text/plain",
	".conf":     "text/plain",
	".html":     "text/html",
	".htm":      "text/html",
	".xml":      "application/xml",
	".ics":      "text/calendar",
	".vcf":      "text/vcard",
	".log":      "text/plain",
	".sql":      "text/plain",
	".py":       "text/x-python",
	".go":       "text/x-go",
	".ts":       "text/typescript",
	".tsx":      "text/typescript",
	".js":       "text/javascript",
	".jsx":      "text/javascript",
	".rs":       "text/plain",
	".c":        "text/x-c",
	".cpp":      "text/x-c++",
	".cc":       "text/x-c++",
	".h":        "text/x-c",
	".hpp":      "text/x-c++",
	".sh":       "text/x-shellscript",
	".java":     "text/x-java",
	".cs":       "text/plain",
	".css":      "text/css",
	".png":      "image/png",
	".jpg":      "image/jpeg",
	".jpeg":     "image/jpeg",
	".webp":     "image/webp",
	".gif":      "image/gif",
	".bmp":      "image/bmp",
	".tif":      "image/tiff",
	".tiff":     "image/tiff",
	".svg":      "image/svg+xml",
	".heic":     "image/heic",
	".heif":     "image/heif",
	".avif":     "image/avif",
	".wav":      "audio/wav",
	".mp3":      "audio/mpeg",
	".m4a":      "audio/mp4",
	".aac":      "audio/aac",
	".aiff":     "audio/aiff",
	".aif":      "audio/aiff",
	".caf":      "audio/x-caf",
	".flac":     "audio/flac",
	".ogg":      "audio/ogg",
	".oga":      "audio/ogg",
	".opus":     "audio/ogg",
	".webm":     "audio/webm",
	".zip":      "application/zip",
	".tar":      "application/x-tar",
	".tgz":      "application/gzip",
	".gz":       "application/gzip",
	".bz2":      "application/x-bzip2",
	".xz":       "application/x-xz",
	".7z":       "application/x-7z-compressed",
	".rar":      "application/vnd.rar",
}
