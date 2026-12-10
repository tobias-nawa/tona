// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"fmt"

	"github.com/gen2brain/gav1d/avif"
)

// decodeNativeAVIF decodes an AVIF image in-process in pure Go and returns a validated PNG.
// Bounds are checked from container metadata before allocating pixel buffers.
func decodeNativeAVIF(data []byte) ([]byte, error) {
	if cfg, err := avif.DecodeConfig(bytes.NewReader(data)); err == nil {
		if err := checkImageBounds(cfg.Width, cfg.Height); err != nil {
			return nil, err
		}
	}
	img, err := avif.Decode(bytes.NewReader(data), avif.Options{
		AutoRotate:     true,
		FrameSizeLimit: maxImagePixels,
	})
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	if err := checkImageBounds(b.Dx(), b.Dy()); err != nil {
		return nil, err
	}
	pngBytes, err := encodeImagePNG(img)
	if err != nil {
		return nil, err
	}
	if len(pngBytes) > maxConvertedPNGBytes {
		return nil, fmt.Errorf("converted .avif PNG exceeds %d MiB limit", maxConvertedPNGBytes>>20)
	}
	return pngBytes, nil
}
