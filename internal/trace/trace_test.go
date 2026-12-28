package trace

import "testing"

func TestStringTableInterning(t *testing.T) {
	st := NewStringTable()
	if st.Get(0) != "" || st.Intern("") != 0 || st.InternBytes(nil) != 0 {
		t.Fatalf("empty string must map to ID 0")
	}
	id1 := st.Intern("aten::linear")
	id2 := st.InternBytes([]byte("aten::linear"))
	if id1 != id2 || id1 == 0 {
		t.Fatalf("expected identical non-zero IDs, got %d and %d", id1, id2)
	}
	if st.Get(id1) != "aten::linear" {
		t.Fatalf("unexpected Get: %q", st.Get(id1))
	}
	if st.Len() != 2 {
		t.Fatalf("expected Len=2, got %d", st.Len())
	}
}

func TestClassifyEvent(t *testing.T) {
	cases := []struct {
		ph     Phase
		cat    string
		name   string
		kind   EventKind
		kclass KernelClass
		isSync bool
	}{
		{PhaseComplete, "cpu_op", "aten::mm", KindCPUOp, ClassNone, false},
		{PhaseComplete, "python_function", "model.py(12): forward", KindPythonFunc, ClassNone, false},
		{PhaseComplete, "user_annotation", "ProfilerStep#1", KindUserAnnotation, ClassNone, false},
		{PhaseComplete, "cuda_runtime", "cudaLaunchKernel", KindCUDARuntime, ClassNone, false},
		{PhaseComplete, "cuda_runtime", "cudaStreamSynchronize", KindCUDARuntime, ClassNone, true},
		{PhaseComplete, "cuda_runtime", "cudaDeviceSynchronize", KindCUDARuntime, ClassNone, true},
		{PhaseComplete, "cuda_runtime", "cudaMemcpy", KindCUDARuntime, ClassNone, true},
		{PhaseComplete, "cuda_runtime", "cudaMemcpyAsync", KindCUDARuntime, ClassNone, false},
		{PhaseComplete, "kernel", "ampere_fp16_s16816gemm_fp16", KindKernel, ClassCompute, false},
		{PhaseComplete, "kernel", "ncclDevKernel_AllReduce_Sum_f16", KindKernel, ClassComm, false},
		{PhaseComplete, "kernel", "rcclKernel_AllGather", KindKernel, ClassComm, false},
		{PhaseComplete, "gpu_memcpy", "Memcpy DtoH (Device -> Pinned)", KindGPUMemcpy, ClassMemcpy, false},
		{PhaseComplete, "gpu_memset", "Memset (Device)", KindGPUMemset, ClassMemset, false},
		{PhaseInstant, "cpu_instant_event", "[memory]", KindMemory, ClassNone, false},
		{PhaseMetadata, "", "process_name", KindMetadata, ClassNone, false},
	}

	for _, tc := range cases {
		kind, kclass, isSync := ClassifyEvent(tc.ph, tc.cat, tc.name)
		if kind != tc.kind || kclass != tc.kclass || isSync != tc.isSync {
			t.Errorf("ClassifyEvent(%v, %q, %q) = (%v, %v, %v), want (%v, %v, %v)",
				tc.ph, tc.cat, tc.name, kind, kclass, isSync, tc.kind, tc.kclass, tc.isSync)
		}
	}
}
