package opencl

import "testing"

func TestKernelWorkGroupSize(t *testing.T) {
	info, _ := Info()
	if len(info.Platforms) < 1 || len(info.Platforms[0].Devices) < 1 {
		t.Skipf("No OpenCL Devices")
	}
	device := info.Platforms[0].Devices[0]
	runner, err := device.InitRunner()
	if err != nil {
		t.Fatal("InitRunner err:", err)
	}
	defer runner.Free()

	// some devices can not run large work groups with a barrier
	code := `__kernel void work(__global uint* out)
		 {
			 __local uint sum;
			 if (get_local_id(0) == 0) sum = 5;
			 barrier(CLK_LOCAL_MEM_FENCE);
			 out[get_global_id(0)] = sum + get_global_id(0);
		 }`
	if err := runner.CompileKernels([]string{code}, []string{"work"}, ""); err != nil {
		t.Fatal("CompileKernels err:", err)
	}
	size, err := runner.KernelWorkGroupSize("work")
	if err != nil {
		t.Fatal("KernelWorkGroupSize err:", err)
	}
	t.Logf("%s: kernel %d, device %d", device.Name, size, device.Max_work_group_size)
	if size < 1 || size > uint64(device.Max_work_group_size) {
		t.Fatalf("got %d, the device maximum is %d", size, device.Max_work_group_size)
	}

	// the kernel must run with this size
	buf, err := runner.CreateEmptyBuffer(READ_WRITE, int(size*2*4))
	if err != nil {
		t.Fatal("CreateEmptyBuffer err:", err)
	}
	if err := runner.RunKernel("work", 1, nil, []uint64{size * 2}, []uint64{size}, []KernelParam{BufferParam(buf)}, false); err != nil {
		t.Fatal("RunKernel err:", err)
	}
	result := make([]uint32, size*2)
	if err := ReadBuffer(runner, 0, buf, result); err != nil {
		t.Fatal("ReadBuffer err:", err)
	}
	for i, x := range result {
		if x != uint32(i)+5 {
			t.Fatalf("result %d is %d", i, x)
		}
	}

	if _, err := runner.KernelWorkGroupSize("missing"); err == nil {
		t.Error("no error for an unknown kernel")
	}
}
