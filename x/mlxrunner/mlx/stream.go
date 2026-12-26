package mlx

// #include "generated.h"
// #include <stdint.h>
// #include <pthread.h>
// static uint64_t zerollama_tid(void) {
// #if defined(__APPLE__)
//   uint64_t tid = 0;
//   pthread_threadid_np(NULL, &tid);
//   return tid;
// #else
//   return (uint64_t)pthread_self();
// #endif
// }
import "C"

import (
	"log/slog"
	"sync"
)

type Device struct {
	ctx C.mlx_device
}

func (d Device) LogValue() slog.Value {
	str := mlxCheck(C.mlx_string_new())
	defer freeString(str)
	mlxCheck(C.mlx_device_tostring(&str, d.ctx))
	return slog.StringValue(C.GoString(mlxCheck(C.mlx_string_data(str))))
}

var (
	defaultDevice    Device
	defaultDeviceSet bool
	// threadStreams holds one MLX stream per OS thread. A stream created on
	// one thread is not visible on another; caching a single process-wide
	// stream makes the next goroutine's eval fail with "no Stream in current
	// thread".
	threadStreams sync.Map
)

func resetDefaultStreamCache() {
	defaultDeviceSet = false
	threadStreams = sync.Map{}
}

func DefaultDevice() Device {
	if !defaultDeviceSet {
		d := mlxCheck(C.mlx_device_new())
		mlxCheck(C.mlx_get_default_device(&d))
		defaultDevice = Device{d}
		defaultDeviceSet = true
	}

	return defaultDevice
}

// GPUIsAvailable returns true if a GPU device is available.
func GPUIsAvailable() bool {
	dev := mlxCheck(C.mlx_device_new_type(C.MLX_GPU, 0))
	defer freeDevice(dev)
	var avail C.bool
	mlxCheck(C.mlx_device_is_available(&avail, dev))
	return bool(avail)
}

// SetDefaultDeviceGPU sets the default MLX device to GPU.
func SetDefaultDeviceGPU() {
	dev := mlxCheck(C.mlx_device_new_type(C.MLX_GPU, 0))
	mlxCheck(C.mlx_set_default_device(dev))
	freeDevice(dev)
	resetDefaultStreamCache()
}

type Stream struct {
	ctx C.mlx_stream
}

func (s Stream) LogValue() slog.Value {
	str := mlxCheck(C.mlx_string_new())
	defer freeString(str)
	mlxCheck(C.mlx_stream_tostring(&str, s.ctx))
	return slog.StringValue(C.GoString(mlxCheck(C.mlx_string_data(str))))
}

func DefaultStream() Stream {
	tid := uintptr(C.zerollama_tid())
	if v, ok := threadStreams.Load(tid); ok {
		return v.(Stream)
	}
	s := mlxCheck(C.mlx_stream_new())
	mlxCheck(C.mlx_get_default_stream(&s, DefaultDevice().ctx))
	stream := Stream{s}
	if prev, loaded := threadStreams.LoadOrStore(tid, stream); loaded {
		freeStream(s)
		return prev.(Stream)
	}
	return stream
}
