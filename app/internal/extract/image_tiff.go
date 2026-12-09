// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
)

const (
	maxTIFFPages       = 64
	maxTIFFTotalPixels = 64_000_000
	maxTIFFOutputBytes = 16 << 20
	tiffCompNone       = 1
	tiffCompPack       = 32773
	tiffPhotoMinW      = 0
	tiffPhotoMinB      = 1
	tiffPhotoRGB       = 2
	tiffPhotoPal       = 3
	maxTIFFStripSz     = 64 << 20
)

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
}

func extractTIFF(data []byte) (*Result, error) {
	bo, firstIFD, err := parseTIFFHeader(data)
	if err != nil {
		return nil, err
	}
	var st tiffExtractState
	seen := map[uint32]bool{}
	off := firstIFD
	for off != 0 && len(st.pages) < maxTIFFPages {
		if seen[off] {
			break
		}
		seen[off] = true
		ifd, nextOff, err := readTIFFIFD(data, bo, off)
		if err != nil {
			if len(st.pages) > 0 {
				break
			}
			return nil, err
		}
		stop, err := st.addPage(data, ifd)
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

func (st *tiffExtractState) addPage(data []byte, ifd tiffIFD) (bool, error) {
	pageNum := len(st.pages) + 1
	if err := checkImageBounds(ifd.width, ifd.height); err != nil {
		return false, fmt.Errorf("tiff page %d: %w", pageNum, err)
	}
	pagePixels := int64(ifd.width) * int64(ifd.height)
	if st.totalPixels+pagePixels > maxTIFFTotalPixels {
		st.warnings = append(st.warnings, fmt.Sprintf("stopped at page %d: cumulative TIFF pixels exceed limit %d", len(st.pages), maxTIFFTotalPixels))
		return true, nil
	}
	img, err := decodeTIFFPage(data, ifd)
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

func readTIFFIFD(data []byte, bo binary.ByteOrder, off uint32) (tiffIFD, uint32, error) {
	if int(off)+2 > len(data) {
		return tiffIFD{}, 0, errors.New("TIFF IFD offset out of bounds")
	}
	count := int(bo.Uint16(data[off : off+2]))
	end := int(off) + 2 + count*12 + 4
	if end > len(data) {
		return tiffIFD{}, 0, errors.New("TIFF IFD truncated")
	}
	ifd := tiffIFD{compression: tiffCompNone, spp: 1, photometric: tiffPhotoMinB}
	for i := 0; i < count; i++ {
		eOff := int(off) + 2 + i*12
		tag := bo.Uint16(data[eOff : eOff+2])
		typ := bo.Uint16(data[eOff+2 : eOff+4])
		cnt := bo.Uint32(data[eOff+4 : eOff+8])
		vals := readTIFFValues(data, bo, typ, cnt, eOff+8)
		applyTIFFTag(&ifd, tag, vals)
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

func readTIFFValues(data []byte, bo binary.ByteOrder, typ uint16, cnt uint32, valOff int) []uint32 {
	if cnt == 0 || cnt > 65536 {
		return nil
	}
	elemSize := tiffTypeSize(typ)
	if elemSize == 0 {
		return nil
	}
	total := int(cnt) * elemSize
	start := valOff
	if total > 4 {
		start = int(bo.Uint32(data[valOff : valOff+4]))
	}
	if start < 0 || start+total > len(data) {
		return nil
	}
	out := make([]uint32, cnt)
	for i := 0; i < int(cnt); i++ {
		p := start + i*elemSize
		switch typ {
		case 1:
			out[i] = uint32(data[p])
		case 3:
			out[i] = uint32(bo.Uint16(data[p : p+2]))
		case 4:
			out[i] = bo.Uint32(data[p : p+4])
		}
	}
	return out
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

func decodeTIFFPage(data []byte, ifd tiffIFD) (image.Image, error) {
	if err := checkImageBounds(ifd.width, ifd.height); err != nil {
		return nil, err
	}
	if ifd.compression != tiffCompNone && ifd.compression != tiffCompPack {
		return nil, fmt.Errorf("unsupported TIFF compression %d (supported: uncompressed, PackBits)", ifd.compression)
	}
	if len(ifd.stripOffsets) == 0 || len(ifd.stripOffsets) != len(ifd.stripCounts) {
		return nil, errors.New("TIFF strip table is missing or mismatched")
	}
	raw, err := readTIFFStrips(data, ifd)
	if err != nil {
		return nil, err
	}
	return rasterizeTIFF(raw, ifd)
}

func readTIFFStrips(data []byte, ifd tiffIFD) ([]byte, error) {
	var raw []byte
	for i := range ifd.stripOffsets {
		off := int(ifd.stripOffsets[i])
		cnt := int(ifd.stripCounts[i])
		if off < 0 || cnt < 0 || off+cnt > len(data) {
			return nil, errors.New("TIFF strip out of bounds")
		}
		chunk := data[off : off+cnt]
		if ifd.compression == tiffCompPack {
			dec, err := decodePackBits(chunk, maxTIFFStripSz-len(raw))
			if err != nil {
				return nil, err
			}
			raw = append(raw, dec...)
		} else {
			if len(raw)+len(chunk) > maxTIFFStripSz {
				return nil, errors.New("TIFF decompressed image exceeds safe limit")
			}
			raw = append(raw, chunk...)
		}
	}
	return raw, nil
}

func decodePackBits(src []byte, limit int) ([]byte, error) {
	var out []byte
	i := 0
	for i < len(src) {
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

func rasterizeTIFF(raw []byte, ifd tiffIFD) (image.Image, error) {
	bps := ifd.bps[0]
	switch {
	case ifd.photometric == tiffPhotoRGB && bps == 8 && (ifd.spp == 3 || ifd.spp == 4):
		return rasterizeTIFFRGB(raw, ifd)
	case (ifd.photometric == tiffPhotoMinW || ifd.photometric == tiffPhotoMinB) && bps == 8:
		return rasterizeTIFFGray8(raw, ifd)
	case (ifd.photometric == tiffPhotoMinW || ifd.photometric == tiffPhotoMinB) && bps == 1:
		return rasterizeTIFFBilevel(raw, ifd)
	case ifd.photometric == tiffPhotoPal && bps == 8:
		return rasterizeTIFFPalette(raw, ifd)
	default:
		return nil, fmt.Errorf("unsupported TIFF pixel format (photo=%d bps=%d spp=%d)", ifd.photometric, bps, ifd.spp)
	}
}

func rasterizeTIFFRGB(raw []byte, ifd tiffIFD) (image.Image, error) {
	stride := ifd.width * ifd.spp
	if stride*ifd.height > len(raw) {
		return nil, errors.New("TIFF RGB pixel data truncated")
	}
	img := image.NewRGBA(image.Rect(0, 0, ifd.width, ifd.height))
	for y := 0; y < ifd.height; y++ {
		base := y * stride
		for x := 0; x < ifd.width; x++ {
			p := base + x*ifd.spp
			a := uint8(255)
			if ifd.spp == 4 {
				a = raw[p+3]
			}
			img.SetRGBA(x, y, color.RGBA{R: raw[p], G: raw[p+1], B: raw[p+2], A: a})
		}
	}
	return img, nil
}

func rasterizeTIFFGray8(raw []byte, ifd tiffIFD) (image.Image, error) {
	n := ifd.width * ifd.height
	if n > len(raw) {
		return nil, errors.New("TIFF grayscale pixel data truncated")
	}
	img := image.NewGray(image.Rect(0, 0, ifd.width, ifd.height))
	if ifd.photometric == tiffPhotoMinW {
		for i := 0; i < n; i++ {
			img.Pix[i] = 255 - raw[i]
		}
	} else {
		copy(img.Pix, raw[:n])
	}
	return img, nil
}

func rasterizeTIFFBilevel(raw []byte, ifd tiffIFD) (image.Image, error) {
	stride := (ifd.width + 7) / 8
	if stride*ifd.height > len(raw) {
		return nil, errors.New("TIFF bilevel pixel data truncated")
	}
	img := image.NewGray(image.Rect(0, 0, ifd.width, ifd.height))
	whiteIsZero := ifd.photometric == tiffPhotoMinW
	for y := 0; y < ifd.height; y++ {
		for x := 0; x < ifd.width; x++ {
			bit := (raw[y*stride+x/8] >> uint(7-(x%8))) & 1
			v := uint8(0)
			if (whiteIsZero && bit == 0) || (!whiteIsZero && bit == 1) {
				v = 255
			}
			img.SetGray(x, y, color.Gray{Y: v})
		}
	}
	return img, nil
}

func rasterizeTIFFPalette(raw []byte, ifd tiffIFD) (image.Image, error) {
	if ifd.width*ifd.height > len(raw) || len(ifd.colorMap) < 768 {
		return nil, errors.New("TIFF palette data truncated")
	}
	img := image.NewRGBA(image.Rect(0, 0, ifd.width, ifd.height))
	for y := 0; y < ifd.height; y++ {
		for x := 0; x < ifd.width; x++ {
			idx := int(raw[y*ifd.width+x])
			r := uint8(ifd.colorMap[idx] >> 8)
			g := uint8(ifd.colorMap[256+idx] >> 8)
			b := uint8(ifd.colorMap[512+idx] >> 8)
			img.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
		}
	}
	return img, nil
}
