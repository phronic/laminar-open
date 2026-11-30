# SPDX-License-Identifier: Apache-2.0
# Laminar: Native C++20/HIP build (zero Python runtime dependency!)

CXX      := g++
HIPCC    := /opt/rocm/bin/hipcc
OBJCOPY  := objcopy
BUNDLER  := /opt/rocm/llvm/bin/clang-offload-bundler
ARCH     ?= gfx942

BUILD    := build
KDIR     := $(BUILD)/kernels
OBJ      := $(BUILD)/obj

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter -pthread -MMD -MP \
            -Iinclude -I/opt/rocm/include -I/usr/include/libpng16 -I/usr/include/x86_64-linux-gnu \
            -D__HIP_PLATFORM_AMD__=1
HIPFLAGS := -O3 -shared -fPIC -std=c++17 --offload-arch=$(ARCH) -munsafe-fp-atomics \
            -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -fno-gpu-rdc
HIPOBJFLAGS := -O3 -std=c++17 --offload-arch=$(ARCH) -Iinclude -I/opt/rocm/include \
               -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -fPIC

LDFLAGS  := -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
            -lamdhip64 -lrocblas -lhipblaslt -lhsa-runtime64 -ldl -pthread \
            -lpng16 -ljpeg -lz -lavformat -lavcodec -lavutil -lswresample -lswscale

# Model-agnostic Laminar engine core (scheduler, KV/HiCache, sampler, tokenizer, parsers, media, HTTP/SSE, generic GPU runtime)
CORE_CPP_SRCS := \
    src/core/json.cpp \
    src/core/kv_cache.cpp \
    src/core/sampler.cpp \
    src/core/scheduler.cpp \
    src/tokenizer/bpe_tokenizer.cpp \
    src/parsers/parsers.cpp \
    src/media/media.cpp \
    src/runtime/safetensors.cpp \
    src/runtime/lam_cache.cpp \
    src/runtime/gpu_runtime.cpp \
    src/models/model_package.cpp \
    src/server/http_server.cpp

CORE_HIP_SRCS := \
    src/runtime/gpu_ops.hip

# Model packages (add new model architectures under src/models/<arch>/ and kernels/<arch>/)
MIMO_V2_CPP_SRCS := \
    src/models/mimo_v2/mimo_runtime.cpp \
    src/models/mimo_v2/multimodal_gpu.cpp \
    src/models/mimo_v2/mimo_model.cpp

MIMO_V2_HIP_SRCS := \
    src/models/mimo_v2/mimo_gpu_ops.hip

CPP_SRCS := $(CORE_CPP_SRCS) $(MIMO_V2_CPP_SRCS)
HIP_SRCS := $(CORE_HIP_SRCS) $(MIMO_V2_HIP_SRCS)

CPP_OBJS := $(patsubst src/%.cpp,$(OBJ)/%.o,$(CPP_SRCS))
HIP_OBJS := $(patsubst src/%.hip,$(OBJ)/%.o,$(HIP_SRCS))
DEPS     := $(CPP_OBJS:.o=.d) $(OBJ)/main.d $(OBJ)/tests/test_laminar.d

RUNTIME_KERNEL_NAMES := xgmi
MIMO_V2_KERNEL_NAMES := moear_qkv verify_attn xgpu_o dense_mlp persistent draft_mlp draft_head tp4_moe ep4_moe aql_switch prefill_ar rope_kv
KERNEL_NAMES := $(RUNTIME_KERNEL_NAMES) $(MIMO_V2_KERNEL_NAMES)
KERNEL_SOS   := $(patsubst %,$(KDIR)/liblaminar_%.so,$(KERNEL_NAMES))
KERNEL_ELFS  := $(patsubst %,$(KDIR)/laminar_%.elf,$(filter-out prefill_ar rope_kv,$(KERNEL_NAMES)))
.PHONY: all kernels test clean

all: kernels $(BUILD)/laminar

kernels: $(KERNEL_SOS) $(KERNEL_ELFS)

$(BUILD)/laminar: $(CPP_OBJS) $(HIP_OBJS) $(OBJ)/main.o | $(BUILD)
	$(HIPCC) --offload-arch=$(ARCH) -std=c++20 $^ -o $@ $(LDFLAGS)

$(BUILD)/laminar_tests: $(CPP_OBJS) $(HIP_OBJS) $(OBJ)/tests/test_laminar.o | $(BUILD)
	$(HIPCC) --offload-arch=$(ARCH) -std=c++20 $^ -o $@ $(LDFLAGS)

test: $(BUILD)/laminar_tests
	./$(BUILD)/laminar_tests

$(OBJ)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/runtime/gpu_ops.o: src/runtime/gpu_ops.hip include/laminar/runtime/gpu_ops.hpp
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPOBJFLAGS) -c $< -o $@

$(OBJ)/models/mimo_v2/mimo_gpu_ops.o: src/models/mimo_v2/mimo_gpu_ops.hip include/laminar/models/mimo_v2/mimo_gpu_ops.hpp
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPOBJFLAGS) -c $< -o $@
# Kernel shared libraries (built in parallel with `make -j12`)
$(KDIR)/liblaminar_moear_qkv.so: kernels/mimo/mimo_moear_qkv.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_verify_attn.so: kernels/mimo/mimo_verify_attn.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -mllvm -enable-post-misched=0 -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_xgpu_o.so: kernels/mimo/mimo_xgpu_o.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_dense_mlp.so: kernels/mimo/mimo_dense_mlp.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_persistent.so: kernels/mimo/mimo_persistent_layer.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_draft_mlp.so: kernels/mimo/mimo_draft_mlp_fp8.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_draft_head.so: kernels/mimo/mimo_draft_head.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_tp4_moe.so: kernels/mimo/mimo_mxfp4_moe.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_ep4_moe.so: kernels/mimo/mimo_mxfp4_moe.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -DFURNACE_MIMO_MOE_I=2048 -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_xgmi.so: kernels/runtime/ep4_xgmi_xcc.hip kernels/runtime/hw_profiler.hpp | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/runtime $< -o $@

$(KDIR)/liblaminar_aql_switch.so: kernels/mimo/aql_full_mimo_4gpu.hip kernels/runtime/hw_profiler.hpp | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/runtime -Ikernels/mimo $< -o $@ -lhsa-runtime64

$(KDIR)/liblaminar_prefill_ar.so: kernels/mimo/mimo_prefill_ar.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

$(KDIR)/liblaminar_rope_kv.so: kernels/mimo/mimo_rope_kv.hip kernels/mimo/megakernel_model_spec.cuh | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/mimo $< -o $@

# HSACO ELF extraction (for HSA/AQL kernel descriptor loading)
$(KDIR)/laminar_%.elf: $(KDIR)/liblaminar_%.so
	$(OBJCOPY) --dump-section=.hip_fatbin=$@.fb $<
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--$(ARCH) --input=$@.fb --output=$@ --unbundle
	rm -f $@.fb

$(BUILD) $(KDIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

-include $(DEPS)
