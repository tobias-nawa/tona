// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
)

type bmpHeader struct {
	dataOffset  uint32
	width       int
	height      int
	topDown     bool
	bpp         uint16
	compression uint32
	colorsUsed  uint32
	paletteOff  int
}

func extractBMP(data []byte) (*Result, error) {
	img, err := decodeBMP(data)
	if err != nil {
		return nil, err
	}
	pngBytes, err := encodeImagePNG(img)
	if err != nil {
		return nil, err
	}
	return singlePNGOCRResult(pngBytes, ""), nil
}

func decodeBMP(data []byte) (image.Image, error) {
	h, err := parseBMPHeader(data)
	if err != nil {
		return nil, err
	}
	switch h.bpp {
	case 8:
		return decodeBMP8(data, h)
	case 24:
		return decodeBMP24(data, h)
	case 32:
		return decodeBMP32(data, h)
	default:
		return nil, fmt.Errorf("unsupported bmp bit depth %d (supported: 8, 24, 32)", h.bpp)
	}
}

func parseBMPHeader(data []byte) (bmpHeader, error) {
	if len(data) < 54 || data[0] != 'B' || data[1] != 'M' {
		return bmpHeader{}, errors.New("not a valid BMP file")
	}
	dibSize := binary.LittleEndian.Uint32(data[14:18])
	paletteOff := uint64(14) + uint64(dibSize)
	if dibSize < 40 || paletteOff > uint64(len(data)) {
		return bmpHeader{}, errors.New("unsupported BMP DIB header")
	}
	w := int(int32(binary.LittleEndian.Uint32(data[18:22])))
	rawH := int(int32(binary.LittleEndian.Uint32(data[22:26])))
	topDown := rawH < 0
	h := rawH
	if h < 0 {
		h = -h
	}
	if err := checkImageBounds(w, h); err != nil {
		return bmpHeader{}, err
	}
	bpp := binary.LittleEndian.Uint16(data[28:30])
	comp := binary.LittleEndian.Uint32(data[30:34])
	if comp != 0 && !(comp == 3 && bpp == 32) {
		return bmpHeader{}, fmt.Errorf("unsupported BMP compression %d", comp)
	}
	off := binary.LittleEndian.Uint32(data[10:14])
	if uint64(off) >= uint64(len(data)) {
		return bmpHeader{}, errors.New("BMP pixel offset out of bounds")
	}
	return bmpHeader{
		dataOffset:  off,
		width:       w,
		height:      h,
		topDown:     topDown,
		bpp:         bpp,
		compression: comp,
		colorsUsed:  binary.LittleEndian.Uint32(data[46:50]),
		paletteOff:  int(paletteOff),
	}, nil
}

func decodeBMP8(data []byte, h bmpHeader) (image.Image, error) {
	numColors := int(h.colorsUsed)
	if numColors == 0 || numColors > 256 {
		numColors = 256
	}
	if h.paletteOff+numColors*4 > len(data) {
		return nil, errors.New("BMP palette truncated")
	}
	pal := make([]color.RGBA, numColors)
	for i := 0; i < numColors; i++ {
		p := h.paletteOff + i*4
		pal[i] = color.RGBA{R: data[p+2], G: data[p+1], B: data[p], A: 255}
	}
	stride := (h.width + 3) &^ 3
	if int64(h.dataOffset)+int64(stride)*int64(h.height) > int64(len(data)) {
		return nil, errors.New("BMP pixel data truncated")
	}
	img := image.NewRGBA(image.Rect(0, 0, h.width, h.height))
	for row := 0; row < h.height; row++ {
		dy := bmpDstY(row, h)
		base := int(h.dataOffset) + row*stride
		for x := 0; x < h.width; x++ {
			idx := int(data[base+x])
			if idx < len(pal) {
				img.SetRGBA(x, dy, pal[idx])
			}
		}
	}
	return img, nil
}

func decodeBMP24(data []byte, h bmpHeader) (image.Image, error) {
	stride := (h.width*3 + 3) &^ 3
	if int64(h.dataOffset)+int64(stride)*int64(h.height) > int64(len(data)) {
		return nil, errors.New("BMP pixel data truncated")
	}
	img := image.NewRGBA(image.Rect(0, 0, h.width, h.height))
	for row := 0; row < h.height; row++ {
		dy := bmpDstY(row, h)
		base := int(h.dataOffset) + row*stride
		for x := 0; x < h.width; x++ {
			p := base + x*3
			di := img.PixOffset(x, dy)
			img.Pix[di+0] = data[p+2]
			img.Pix[di+1] = data[p+1]
			img.Pix[di+2] = data[p+0]
			img.Pix[di+3] = 255
		}
	}
	return img, nil
}

func decodeBMP32(data []byte, h bmpHeader) (image.Image, error) {
	stride := h.width * 4
	if int64(h.dataOffset)+int64(stride)*int64(h.height) > int64(len(data)) {
		return nil, errors.New("BMP pixel data truncated")
	}
	img := image.NewRGBA(image.Rect(0, 0, h.width, h.height))
	hasAlpha := false
	for row := 0; row < h.height; row++ {
		base := int(h.dataOffset) + row*stride
		for x := 0; x < h.width; x++ {
			if data[base+x*4+3] != 0 {
				hasAlpha = true
				break
			}
		}
		if hasAlpha {
			break
		}
	}
	for row := 0; row < h.height; row++ {
		dy := bmpDstY(row, h)
		base := int(h.dataOffset) + row*stride
		for x := 0; x < h.width; x++ {
			p := base + x*4
			a := data[p+3]
			if !hasAlpha {
				a = 255
			}
			di := img.PixOffset(x, dy)
			img.Pix[di+0] = data[p+2]
			img.Pix[di+1] = data[p+1]
			img.Pix[di+2] = data[p+0]
			img.Pix[di+3] = a
		}
	}
	return img, nil
}

func bmpDstY(row int, h bmpHeader) int {
	if h.topDown {
		return row
	}
	return h.height - 1 - row
}
