// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package extract

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"runtime"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	coinitMultithreaded            uintptr = 0x0 // COINIT_MULTITHREADED (objbase.h)
	clsctxInprocServer             uintptr = 0x1 // CLSCTX_INPROC_SERVER (wtypesbase.h)
	wicDecodeMetadataCacheOnDemand uintptr = 0x0 // WICDecodeMetadataCacheOnDemand (wincodec.h)
)

// comGUID matches Windows GUID (16 bytes, little-endian Data1/Data2/Data3).
type comGUID struct {
	Data1 uint32
	Data2 uint16
	Data3 uint16
	Data4 [8]byte
}

// WIC GUIDs from Windows SDK wincodec.h.
var (
	// CLSID_WICImagingFactory {CACAF262-9370-4615-A13B-9F5539DA4C0A}
	clsidWICImagingFactory = comGUID{
		0xcacaf262, 0x9370, 0x4615,
		[8]byte{0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a},
	}
	// IID_IWICImagingFactory {EC5EC8A9-C395-4314-9C77-54D7A935FF70}
	iidWICImagingFactory = comGUID{
		0xec5ec8a9, 0xc395, 0x4314,
		[8]byte{0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70},
	}
	// GUID_WICPixelFormat32bppRGBA {F5C7AD2D-6A8D-43DD-A7A8-A29935261AE9} (straight alpha, matches image.NRGBA)
	guidWICPixelFormat32bppRGBA = comGUID{
		0xf5c7ad2d, 0x6a8d, 0x43dd,
		[8]byte{0xa7, 0xa8, 0xa2, 0x99, 0x35, 0x26, 0x1a, 0xe9},
	}

	ole32DLL                = windows.NewLazySystemDLL("ole32.dll")
	procCoInitializeEx      = ole32DLL.NewProc("CoInitializeEx")
	procCoUninitialize      = ole32DLL.NewProc("CoUninitialize")
	procCoCreateInstance    = ole32DLL.NewProc("CoCreateInstance")
	windowscodecsDLL        = windows.NewLazySystemDLL("windowscodecs.dll")
	procWICConvertBitmapSrc = windowscodecsDLL.NewProc("WICConvertBitmapSource")
)

// COM interface vtables matching Windows SDK wincodec.h and objidlbase.h method order.

type wicFactoryVtbl struct {
	QueryInterface            uintptr
	AddRef                    uintptr
	Release                   uintptr
	CreateDecoderFromFilename uintptr
	CreateDecoderFromStream   uintptr
	CreateDecoderFromHandle   uintptr
	CreateComponentInfo       uintptr
	CreateDecoder             uintptr
	CreateEncoder             uintptr
	CreatePalette             uintptr
	CreateFormatConverter     uintptr
	CreateBitmapScaler        uintptr
	CreateBitmapClipper       uintptr
	CreateBitmapFlipRotator   uintptr
	CreateStream              uintptr
}

type wicFactory struct{ vtbl *wicFactoryVtbl }

type wicStreamVtbl struct {
	QueryInterface              uintptr
	AddRef                      uintptr
	Release                     uintptr
	Read                        uintptr
	Write                       uintptr
	Seek                        uintptr
	SetSize                     uintptr
	CopyTo                      uintptr
	Commit                      uintptr
	Revert                      uintptr
	LockRegion                  uintptr
	UnlockRegion                uintptr
	Stat                        uintptr
	Clone                       uintptr
	InitializeFromIStream       uintptr
	InitializeFromFilename      uintptr
	InitializeFromMemory        uintptr
	InitializeFromIStreamRegion uintptr
}

type wicStream struct{ vtbl *wicStreamVtbl }

type wicDecoderVtbl struct {
	QueryInterface         uintptr
	AddRef                 uintptr
	Release                uintptr
	QueryCapability        uintptr
	Initialize             uintptr
	GetContainerFormat     uintptr
	GetDecoderInfo         uintptr
	CopyPalette            uintptr
	GetMetadataQueryReader uintptr
	GetPreview             uintptr
	GetColorContexts       uintptr
	GetThumbnail           uintptr
	GetFrameCount          uintptr
	GetFrame               uintptr
}

type wicDecoder struct{ vtbl *wicDecoderVtbl }

type wicBitmapSourceVtbl struct {
	QueryInterface uintptr
	AddRef         uintptr
	Release        uintptr
	GetSize        uintptr
	GetPixelFormat uintptr
	GetResolution  uintptr
	CopyPalette    uintptr
	CopyPixels     uintptr
}

// wicBitmapSource covers both IWICBitmapSource and IWICBitmapFrameDecode (which inherits it directly).
type wicBitmapSource struct{ vtbl *wicBitmapSourceVtbl }

func (f *wicFactory) release() {
	if f != nil {
		_, _, _ = syscall.SyscallN(f.vtbl.Release, uintptr(unsafe.Pointer(f)))
	}
}

func (s *wicStream) release() {
	if s != nil {
		_, _, _ = syscall.SyscallN(s.vtbl.Release, uintptr(unsafe.Pointer(s)))
	}
}

func (d *wicDecoder) release() {
	if d != nil {
		_, _, _ = syscall.SyscallN(d.vtbl.Release, uintptr(unsafe.Pointer(d)))
	}
}

func (b *wicBitmapSource) release() {
	if b != nil {
		_, _, _ = syscall.SyscallN(b.vtbl.Release, uintptr(unsafe.Pointer(b)))
	}
}

// decodeOSImage decodes HEIC/HEIF/AVIF images in-process via Windows Imaging Component (WIC)
// without CGO or any external binary.
func decodeOSImage(ctx context.Context, ext string, data []byte) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) == 0 {
		return nil, errors.New("image is empty")
	}
	if len(data) > MaxInputBytes || uint64(len(data)) > math.MaxUint32 {
		return nil, ErrTooLarge
	}
	if err := checkWICProcs(); err != nil {
		return nil, errNativeDecoderUnavailable
	}
	img, err := decodeWICNRGBA(data)
	if err != nil {
		return nil, err
	}
	pngBytes, err := encodeImagePNG(img)
	if err != nil {
		return nil, err
	}
	if len(pngBytes) > maxConvertedPNGBytes {
		return nil, fmt.Errorf("converted %s PNG exceeds %d MiB limit", ext, maxConvertedPNGBytes>>20)
	}
	return pngBytes, nil
}

func checkWICProcs() error {
	for _, p := range []*windows.LazyProc{
		procCoInitializeEx,
		procCoUninitialize,
		procCoCreateInstance,
		procWICConvertBitmapSrc,
	} {
		if err := p.Find(); err != nil {
			return err
		}
	}
	return nil
}

func decodeWICNRGBA(data []byte) (*image.NRGBA, error) {
	// Lock this goroutine to one OS thread for the full COM lifetime (CoInitializeEx .. CoUninitialize).
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	r1, _, _ := procCoInitializeEx.Call(0, coinitMultithreaded)
	ok, needUninit := wicShouldUninitCOM(uint32(r1))
	if !ok {
		return nil, wicCheckHR("CoInitializeEx", uint32(r1))
	}
	if needUninit {
		defer procCoUninitialize.Call()
	}

	// Keep data alive until after stream/decoder/frame are released (LIFO defer order).
	defer runtime.KeepAlive(data)

	factory, err := wicCreateFactory()
	if err != nil {
		return nil, err
	}
	defer factory.release()

	frame, cleanupFrame, err := wicOpenFirstFrame(factory, data)
	if err != nil {
		return nil, err
	}
	defer cleanupFrame()

	return wicCopyFrameNRGBA(frame)
}

func wicCreateFactory() (*wicFactory, error) {
	var factory *wicFactory
	r1, _, _ := procCoCreateInstance.Call(
		uintptr(unsafe.Pointer(&clsidWICImagingFactory)),
		0,
		clsctxInprocServer,
		uintptr(unsafe.Pointer(&iidWICImagingFactory)),
		uintptr(unsafe.Pointer(&factory)),
	)
	if err := wicCheckHR("CoCreateInstance(WICImagingFactory)", uint32(r1)); err != nil {
		return nil, err
	}
	if factory == nil {
		return nil, errors.New("WICImagingFactory returned nil")
	}
	return factory, nil
}

func wicOpenFirstFrame(factory *wicFactory, data []byte) (*wicBitmapSource, func(), error) {
	var stream *wicStream
	r1, _, _ := syscall.SyscallN(
		factory.vtbl.CreateStream,
		uintptr(unsafe.Pointer(factory)),
		uintptr(unsafe.Pointer(&stream)),
	)
	if err := wicCheckHR("WIC.CreateStream", uint32(r1)); err != nil {
		return nil, nil, err
	}
	if stream == nil {
		return nil, nil, errors.New("WIC.CreateStream returned nil")
	}
	r1, _, _ = syscall.SyscallN(
		stream.vtbl.InitializeFromMemory,
		uintptr(unsafe.Pointer(stream)),
		uintptr(unsafe.Pointer(&data[0])),
		uintptr(uint32(len(data))),
	)
	if err := wicCheckHR("WIC.InitializeFromMemory", uint32(r1)); err != nil {
		stream.release()
		return nil, nil, err
	}

	var decoder *wicDecoder
	r1, _, _ = syscall.SyscallN(
		factory.vtbl.CreateDecoderFromStream,
		uintptr(unsafe.Pointer(factory)),
		uintptr(unsafe.Pointer(stream)),
		0,
		wicDecodeMetadataCacheOnDemand,
		uintptr(unsafe.Pointer(&decoder)),
	)
	if err := wicCheckHR("WIC.CreateDecoderFromStream", uint32(r1)); err != nil {
		stream.release()
		return nil, nil, err
	}
	if decoder == nil {
		stream.release()
		return nil, nil, errors.New("WIC.CreateDecoderFromStream returned nil")
	}

	var frame *wicBitmapSource
	r1, _, _ = syscall.SyscallN(
		decoder.vtbl.GetFrame,
		uintptr(unsafe.Pointer(decoder)),
		0,
		uintptr(unsafe.Pointer(&frame)),
	)
	if err := wicCheckHR("WIC.GetFrame(0)", uint32(r1)); err != nil {
		decoder.release()
		stream.release()
		return nil, nil, err
	}
	if frame == nil {
		decoder.release()
		stream.release()
		return nil, nil, errors.New("WIC.GetFrame(0) returned nil")
	}

	cleanup := func() {
		frame.release()
		decoder.release()
		stream.release()
	}
	return frame, cleanup, nil
}

func wicCopyFrameNRGBA(frame *wicBitmapSource) (*image.NRGBA, error) {
	var rawW, rawH uint32
	r1, _, _ := syscall.SyscallN(
		frame.vtbl.GetSize,
		uintptr(unsafe.Pointer(frame)),
		uintptr(unsafe.Pointer(&rawW)),
		uintptr(unsafe.Pointer(&rawH)),
	)
	if err := wicCheckHR("WIC.GetSize", uint32(r1)); err != nil {
		return nil, err
	}
	w, h, stride, bufSize, err := wicPixelBufferSize(rawW, rawH)
	if err != nil {
		return nil, err
	}

	var rgbaSrc *wicBitmapSource
	r1, _, _ = procWICConvertBitmapSrc.Call(
		uintptr(unsafe.Pointer(&guidWICPixelFormat32bppRGBA)),
		uintptr(unsafe.Pointer(frame)),
		uintptr(unsafe.Pointer(&rgbaSrc)),
	)
	if err := wicCheckHR("WICConvertBitmapSource(32bppRGBA)", uint32(r1)); err != nil {
		return nil, err
	}
	if rgbaSrc == nil {
		return nil, errors.New("WICConvertBitmapSource returned nil")
	}
	defer rgbaSrc.release()

	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	r1, _, _ = syscall.SyscallN(
		rgbaSrc.vtbl.CopyPixels,
		uintptr(unsafe.Pointer(rgbaSrc)),
		0, // NULL rect = full frame
		uintptr(uint32(stride)),
		uintptr(uint32(bufSize)),
		uintptr(unsafe.Pointer(&img.Pix[0])),
	)
	if err := wicCheckHR("WIC.CopyPixels", uint32(r1)); err != nil {
		return nil, err
	}
	return img, nil
}
