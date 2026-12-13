// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"errors"
	"fmt"
	"image"
	"image/color"
)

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
