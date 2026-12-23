package opencl

import (
	"testing"
	"time"
)

func TestMarkerEvent(t *testing.T) {
	info, _ := Info()
	if len(info.Platforms) < 1 || len(info.Platforms[0].Devices) < 1 {
		t.Skipf("No OpenCL Devices")
	}
	runner, err := info.Platforms[0].Devices[0].InitRunner()
	if err != nil {
		t.Fatal("InitRunner err:", err)
	}
	defer runner.Free()

	// long enough to see the event pending
	code := `__kernel void work(__global uint* out)
		 {
			 uint x = get_global_id(0);
			 for (uint i = 0; i < 2000000; i++) x = x * 1664525u + 1013904223u;
			 out[get_global_id(0)] = x;
		 }`
	if err := runner.CompileKernels([]string{code}, []string{"work"}, ""); err != nil {
		t.Fatal("CompileKernels err:", err)
	}
	const count = 256
	buf, err := runner.CreateEmptyBuffer(READ_WRITE, count*4)
	if err != nil {
		t.Fatal("CreateEmptyBuffer err:", err)
	}
	if err := runner.RunKernel("work", 1, nil, []uint64{count}, nil, []KernelParam{BufferParam(buf)}, false); err != nil {
		t.Fatal("RunKernel err:", err)
	}
	event, err := runner.EnqueueMarker()
	if err != nil {
		t.Fatal("EnqueueMarker err:", err)
	}
	defer event.Release()

	pending := 0
	for start := time.Now(); ; time.Sleep(100 * time.Microsecond) {
		done, err := event.Done()
		if err != nil {
			t.Fatal("Done err:", err)
		}
		if done {
			break
		}
		pending++
		if time.Since(start) > 30*time.Second {
			t.Fatal("the event is never done")
		}
	}
	if pending == 0 {
		t.Error("the event was done at once, the kernel should still run")
	}

	// everything before the marker is done, so the result is there
	x := uint32(7)
	for i := 0; i < 2000000; i++ {
		x = x*1664525 + 1013904223
	}
	result := make([]uint32, count)
	if err := ReadBuffer(runner, 0, buf, result); err != nil {
		t.Fatal("ReadBuffer err:", err)
	}
	if result[7] != x {
		t.Errorf("got %d, want %d", result[7], x)
	}
	t.Logf("pending for %d polls", pending)
}
