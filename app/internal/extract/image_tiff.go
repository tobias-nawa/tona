// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
)

const (
	maxTIFFPages         = 64
	maxTIFFTotalPixels   = 64_000_000
	maxTIFFOutputBytes   = 16 << 20
	maxTIFFIFDEntries    = 256
	maxTIFFBitsPerSample = 8
	maxTIFFColorMap      = 768
	maxTIFFStrips        = 65536
	tiffCompNone         = 1
	tiffCompPack         = 32773
	tiffPhotoMinW        = 0
	tiffPhotoMinB        = 1
	tiffPhotoRGB         = 2
	tiffPhotoPal         = 3
	maxTIFFStripSz       = 64 << 20
	// Strips of a valid file never overlap, so one page reads at most the whole file once.
	// Pages may share strips; allow two file lengths across all pages.
	maxTIFFInputPasses = 2
)

type tiffTagEntry struct {
	tag, typ uint16
	cnt      uint32
	valOff   int
}

type tiffIFD struct {
	width, height int
	bps           []uint32
	compression   uint32
	photometric   uint32
	stripOffsets  []uint32
	stripCounts   []uint32
	rowsPerStrip  int
	spp           int
	colorMap      []uint32
}

type tiffExtractState struct {
	pages         []Page
	warnings      []string
	totalPixels   int64
	totalPNGBytes int
	stripInput    int64
}

func extractTIFF(ctx context.Context, data []byte) (*Result, error) {
	bo, firstIFD, err := parseTIFFHeader(data)
	if err != nil {
		return nil, err
	}
	var st tiffExtractState
	seen := map[uint32]bool{}
	off := firstIFD
	for off != 0 && len(st.pages) < maxTIFFPages {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if seen[off] {
			break
		}
		seen[off] = true
		ifd, nextOff, err := readTIFFIFD(ctx, data, bo, off)
		if err != nil {
			if len(st.pages) > 0 && ctx.Err() == nil {
				break
			}
			return nil, err
		}
		stop, err := st.addPage(ctx, data, ifd)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		off = nextOff
	}
	if len(st.pages) == 0 {
		return nil, errors.New("tiff contains no readable pages")
	}
	return &Result{
		Category: CategoryImage,
		Mime:     MimeOf(".tiff"),
		Pages:    st.pages,
		Warnings: st.warnings,
	}, nil
}

func (st *tiffExtractState) addPage(ctx context.Context, data []byte, ifd tiffIFD) (bool, error) {
	pageNum := len(st.pages) + 1
	if err := checkImageBounds(ifd.width, ifd.height); err != nil {
		return false, fmt.Errorf("tiff page %d: %w", pageNum, err)
	}
	pagePixels := int64(ifd.width) * int64(ifd.height)
	if st.totalPixels+pagePixels > maxTIFFTotalPixels {
		st.warnings = append(st.warnings, fmt.Sprintf("stopped at page %d: cumulative TIFF pixels exceed limit %d", len(st.pages), maxTIFFTotalPixels))
		return true, nil
	}
	if err := st.chargeStripInput(data, ifd); err != nil {
		return false, fmt.Errorf("tiff page %d: %w", pageNum, err)
	}
	img, err := decodeTIFFPage(ctx, data, ifd)
	if err != nil {
		return false, fmt.Errorf("tiff page %d: %w", pageNum, err)
	}
	pngBytes, err := encodeImagePNG(img)
	if err != nil {
		return false, err
	}
	if st.totalPNGBytes+len(pngBytes) > maxTIFFOutputBytes {
		if len(st.pages) == 0 {
			return false, fmt.Errorf("tiff page 1 encoded PNG exceeds %d byte limit", maxTIFFOutputBytes)
		}
		st.warnings = append(st.warnings, fmt.Sprintf("stopped at page %d: cumulative TIFF PNG output exceeds %d bytes", len(st.pages), maxTIFFOutputBytes))
		return true, nil
	}
	st.totalPixels += pagePixels
	st.totalPNGBytes += len(pngBytes)
	st.pages = append(st.pages, Page{
		N:           pageNum,
		NeedsOCR:    true,
		ImageMime:   "image/png",
		ImageBase64: base64.StdEncoding.EncodeToString(pngBytes),
	})
	return false, nil
}

// chargeStripInput bounds the strip bytes a page may read before decoding starts. Bounds
// checks alone allow every strip to point at the same block, which multiplies the work of
// PackBits no-op bytes (0x80) by the strip count without producing output.
func (st *tiffExtractState) chargeStripInput(data []byte, ifd tiffIFD) error {
	var page int64
	for _, c := range ifd.stripCounts {
		page += int64(c)
	}
	if page > int64(len(data)) {
		return errors.New("TIFF strips read more bytes than the file holds")
	}
	st.stripInput += page
	if st.stripInput > maxTIFFInputPasses*int64(len(data)) {
		return errors.New("TIFF pages reread the same strip data too often")
	}
	return nil
}

func parseTIFFHeader(data []byte) (binary.ByteOrder, uint32, error) {
	if len(data) < 8 {
		return nil, 0, errors.New("not a valid TIFF file")
	}
	var bo binary.ByteOrder
	switch string(data[:2]) {
	case "II":
		bo = binary.LittleEndian
	case "MM":
		bo = binary.BigEndian
	default:
		return nil, 0, errors.New("not a valid TIFF byte order")
	}
	if bo.Uint16(data[2:4]) != 42 {
		return nil, 0, errors.New("unsupported TIFF magic (BigTIFF is not supported)")
	}
	return bo, bo.Uint32(data[4:8]), nil
}

func readTIFFIFD(ctx context.Context, data []byte, bo binary.ByteOrder, off uint32) (tiffIFD, uint32, error) {
	off64 := int64(off)
	if off64+2 > int64(len(data)) {
		return tiffIFD{}, 0, errors.New("TIFF IFD offset out of bounds")
	}
	count := int(bo.Uint16(data[off : off+2]))
	if count > maxTIFFIFDEntries {
		return tiffIFD{}, 0, fmt.Errorf("TIFF IFD has too many entries (%d > %d)", count, maxTIFFIFDEntries)
	}
	end := off64 + 2 + int64(count)*12 + 4
	if end > int64(len(data)) {
		return tiffIFD{}, 0, errors.New("TIFF IFD truncated")
	}
	ifd := tiffIFD{compression: tiffCompNone, spp: 1, photometric: tiffPhotoMinB}
	seen := make(map[uint16]bool, 10)
	for i := 0; i < count; i++ {
		if err := ctx.Err(); err != nil {
			return tiffIFD{}, 0, err
		}
		eOff := int(off64) + 2 + i*12
		entry := tiffTagEntry{
			tag:    bo.Uint16(data[eOff : eOff+2]),
			typ:    bo.Uint16(data[eOff+2 : eOff+4]),
			cnt:    bo.Uint32(data[eOff+4 : eOff+8]),
			valOff: eOff + 8,
		}
		maxCnt := tiffTagMaxCount(entry.tag)
		if maxCnt == 0 || seen[entry.tag] {
			continue
		}
		seen[entry.tag] = true
		vals, err := readTIFFValues(ctx, data, bo, entry, maxCnt)
		if err != nil {
			return tiffIFD{}, 0, err
		}
		applyTIFFTag(&ifd, entry.tag, vals)
	}
	if ifd.rowsPerStrip <= 0 {
		ifd.rowsPerStrip = ifd.height
	}
	if len(ifd.bps) == 0 {
		ifd.bps = []uint32{1}
	}
	nextOff := bo.Uint32(data[end-4 : end])
	return ifd, nextOff, nil
}

func tiffTagMaxCount(tag uint16) uint32 {
	switch tag {
	case 256, 257, 259, 262, 277, 278:
		return 1
	case 258:
		return maxTIFFBitsPerSample
	case 273, 279:
		return maxTIFFStrips
	case 320:
		return maxTIFFColorMap
	default:
		return 0
	}
}

func applyTIFFTag(ifd *tiffIFD, tag uint16, vals []uint32) {
	if len(vals) == 0 {
		return
	}
	switch tag {
	case 256:
		ifd.width = int(vals[0])
	case 257:
		ifd.height = int(vals[0])
	case 258:
		ifd.bps = vals
	case 259:
		ifd.compression = vals[0]
	case 262:
		ifd.photometric = vals[0]
	case 273:
		ifd.stripOffsets = vals
	case 277:
		ifd.spp = int(vals[0])
	case 278:
		ifd.rowsPerStrip = int(vals[0])
	case 279:
		ifd.stripCounts = vals
	case 320:
		ifd.colorMap = vals
	}
}

func readTIFFValues(ctx context.Context, data []byte, bo binary.ByteOrder, e tiffTagEntry, maxCnt uint32) ([]uint32, error) {
	if e.cnt == 0 || e.cnt > maxCnt {
		return nil, nil
	}
	elemSize := tiffTypeSize(e.typ)
	if elemSize == 0 {
		return nil, nil
	}
	total := int64(e.cnt) * int64(elemSize)
	start := int64(e.valOff)
	if total > 4 {
		start = int64(bo.Uint32(data[e.valOff : e.valOff+4]))
	}
	if start < 0 || start+total > int64(len(data)) {
		return nil, nil
	}
	out := make([]uint32, e.cnt)
	for i := 0; i < int(e.cnt); i++ {
		if i&4095 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		p := int(start) + i*elemSize
		switch e.typ {
		case 1:
			out[i] = uint32(data[p])
		case 3:
			out[i] = uint32(bo.Uint16(data[p : p+2]))
		case 4:
			out[i] = bo.Uint32(data[p : p+4])
		}
	}
	return out, nil
}

func tiffTypeSize(typ uint16) int {
	switch typ {
	case 1:
		return 1
	case 3:
		return 2
	case 4:
		return 4
	default:
		return 0
	}
}

func decodeTIFFPage(ctx context.Context, data []byte, ifd tiffIFD) (image.Image, error) {
	if err := checkImageBounds(ifd.width, ifd.height); err != nil {
		return nil, err
	}
	if ifd.compression != tiffCompNone && ifd.compression != tiffCompPack {
		return nil, fmt.Errorf("unsupported TIFF compression %d (supported: uncompressed, PackBits)", ifd.compression)
	}
	if len(ifd.stripOffsets) == 0 || len(ifd.stripOffsets) != len(ifd.stripCounts) {
		return nil, errors.New("TIFF strip table is missing or mismatched")
	}
	raw, err := readTIFFStrips(ctx, data, ifd)
	if err != nil {
		return nil, err
	}
	return rasterizeTIFF(raw, ifd)
}

func readTIFFStrips(ctx context.Context, data []byte, ifd tiffIFD) ([]byte, error) {
	want := tiffRasterBytes(ifd)
	var raw []byte
	for i := range ifd.stripOffsets {
		if len(raw) >= want {
			break
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		off := int(ifd.stripOffsets[i])
		cnt := int(ifd.stripCounts[i])
		if off < 0 || cnt < 0 || off+cnt > len(data) {
			return nil, errors.New("TIFF strip out of bounds")
		}
		var err error
		raw, err = appendTIFFStrip(raw, data[off:off+cnt], ifd.compression, want)
		if err != nil {
			return nil, err
		}
	}
	return raw, nil
}

func appendTIFFStrip(raw, chunk []byte, compression uint32, want int) ([]byte, error) {
	if compression == tiffCompPack {
		dec, err := decodePackBits(chunk, want-len(raw), maxTIFFStripSz-len(raw))
		if err != nil {
			return nil, err
		}
		return append(raw, dec...), nil
	}
	if len(raw)+len(chunk) > maxTIFFStripSz {
		return nil, errors.New("TIFF decompressed image exceeds safe limit")
	}
	return append(raw, chunk...), nil
}

// tiffRasterBytes returns height*ceil(width*spp*bps/8), the decoded bytes a page needs,
// saturated at maxTIFFStripSz so hostile sample counts cannot overflow.
func tiffRasterBytes(ifd tiffIFD) int {
	const limit = uint64(maxTIFFStripSz)
	bits := uint64(ifd.width)
	for _, f := range []uint64{uint64(max(ifd.spp, 1)), uint64(max(ifd.bps[0], 1))} {
		if bits > limit*8/f {
			return maxTIFFStripSz
		}
		bits *= f
	}
	row := (bits + 7) / 8
	if row > limit/uint64(ifd.height) {
		return maxTIFFStripSz
	}
	return int(row * uint64(ifd.height))
}

// decodePackBits stops once want bytes are decoded and fails beyond limit bytes.
func decodePackBits(src []byte, want, limit int) ([]byte, error) {
	var out []byte
	i := 0
	for i < len(src) && len(out) < want {
		n := int(int8(src[i]))
		i++
		if n >= 0 {
			lit := n + 1
			if i+lit > len(src) {
				return nil, errors.New("truncated PackBits literal run")
			}
			if len(out)+lit > limit {
				return nil, errors.New("PackBits output exceeds safe limit")
			}
			out = append(out, src[i:i+lit]...)
			i += lit
		} else if n != -128 {
			rep := 1 - n
			if i >= len(src) {
				return nil, errors.New("truncated PackBits repeat run")
			}
			if len(out)+rep > limit {
				return nil, errors.New("PackBits output exceeds safe limit")
			}
			b := src[i]
			i++
			for k := 0; k < rep; k++ {
				out = append(out, b)
			}
		}
	}
	return out, nil
}
