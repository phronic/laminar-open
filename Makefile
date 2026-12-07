# SPDX-License-Identifier: Apache-2.0
# Laminar: Native C++20/HIP build (zero Python runtime dependency!)
#
# Architecture:
#   - `build/liblaminar_core.so`  : Model-agnostic engine core (scheduler, KV/HiCache, sampler,
#                                   tokenizer, parsers, media, HTTP/SSE, generic GPU runtime, ModelRegistry)
#   - `build/laminar`             : Thin CLI binary linked ONLY against `liblaminar_core.so` (0 model deps!)
#   - `build/models/liblaminar_model_<arch>.so` : Standalone dynamic model package plugins loaded via ABI v1
#   - `build/kernels/`            : Shared runtime kernels + per-model kernel subdirs (`kernels/<arch>/`)
#
# Build targets:
#   make                  -> core + all discovered model packages under src/models/*/package.mk
#   make core             -> core library + laminar binary + shared runtime kernels ONLY (no models!)
#   make models           -> all model package plugins & their kernels
#   make model-mimo_v2    -> build only the standalone mimo_v2 package plugin + kernels
#   make test             -> run core + model package C++20/GPU test suite

CXX      := g++
HIPCC    := /opt/rocm/bin/hipcc
OBJCOPY  := objcopy
BUNDLER  := /opt/rocm/llvm/bin/clang-offload-bundler
ARCH     ?= gfx942

BUILD    := build
KDIR     := $(BUILD)/kernels
MDIR     := $(BUILD)/models
OBJ      := $(BUILD)/obj

# Auto-detect XGrammar C++ headers & shared runtime (zero Python runtime dependency!)
XGRAMMAR_DIR ?= $(firstword $(wildcard /root/furnace-test/.venv/lib/python*/site-packages/xgrammar /opt/venv/lib/python*/site-packages/xgrammar))
TVM_FFI_DIR  ?= $(firstword $(wildcard /root/furnace-test/.venv/lib/python*/site-packages/tvm_ffi/lib /opt/venv/lib/python*/site-packages/tvm_ffi/lib))
ifneq ($(strip $(wildcard $(XGRAMMAR_DIR)/include/xgrammar/xgrammar.h)),)
  XG_CXXFLAGS := -DLAMINAR_USE_XGRAMMAR=1 -I$(XGRAMMAR_DIR)/include
  XG_LDFLAGS  := $(XGRAMMAR_DIR)/libxgrammar_bindings.so -L$(TVM_FFI_DIR) -Wl,--no-as-needed -ltvm_ffi -Wl,--as-needed \
                 -Wl,-rpath,$(XGRAMMAR_DIR) -Wl,-rpath,$(TVM_FFI_DIR)
else
  XG_CXXFLAGS :=
  XG_LDFLAGS  :=
endif

CXXFLAGS := -std=c++20 -O3 -fPIC -Wall -Wextra -Wno-unused-parameter -pthread -MMD -MP \
            -Iinclude -I/opt/rocm/include -I/usr/include/libpng16 -I/usr/include/x86_64-linux-gnu \
            -D__HIP_PLATFORM_AMD__=1 $(XG_CXXFLAGS)
HIPFLAGS := -O3 -shared -fPIC -std=c++17 --offload-arch=$(ARCH) -munsafe-fp-atomics \
            -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -fno-gpu-rdc
HIPOBJFLAGS := -O3 -std=c++17 --offload-arch=$(ARCH) -Iinclude -I/opt/rocm/include \
               -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -fPIC

LDFLAGS  := -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
            -lamdhip64 -lrocblas -lhipblaslt -lhsa-runtime64 -ldl -pthread \
            -lpng16 -ljpeg -lz -lavformat -lavcodec -lavutil -lswresample -lswscale -licuuc $(XG_LDFLAGS)
# ---------------------------------------------------------------------------
# 1. Model-Agnostic Engine Core (ZERO compile or link dependencies on any model!)
# ---------------------------------------------------------------------------
CORE_CPP_SRCS := \
    src/core/json.cpp \
    src/core/grammar.cpp \
    src/core/host_memory.cpp \
    src/core/kv_cache.cpp \
    src/core/sampler.cpp \
    src/core/scheduler.cpp \
    src/core/scheduler_metrics.cpp \
    src/tokenizer/bpe_tokenizer.cpp \
    src/parsers/parsers.cpp \
    src/media/media.cpp \
    src/runtime/safetensors.cpp \
    src/runtime/hf_hub.cpp \
    src/runtime/lam_cache.cpp \
    src/runtime/hsa_sdma.cpp \
    src/runtime/gpu_runtime.cpp \
    src/models/model_package.cpp \
    src/server/http_server.cpp \
    src/server/dp_proxy.cpp
CORE_HIP_SRCS := \
    src/runtime/gpu_ops.hip

CORE_CPP_OBJS := $(patsubst src/%.cpp,$(OBJ)/%.o,$(CORE_CPP_SRCS))
CORE_HIP_OBJS := $(patsubst src/%.hip,$(OBJ)/%.o,$(CORE_HIP_SRCS))
CORE_LIB      := $(BUILD)/liblaminar_core.so

RUNTIME_KERNEL_SOS  := $(KDIR)/liblaminar_xgmi.so $(KDIR)/liblaminar_xgmi_tp8.so
RUNTIME_KERNEL_ELFS := $(KDIR)/laminar_xgmi.elf $(KDIR)/laminar_xgmi_tp8.elf

# ---------------------------------------------------------------------------
# 2. Auto-discovered Standalone Model Packages (`src/models/<arch>/package.mk`)
# ---------------------------------------------------------------------------
MODEL_PLUGINS        :=
MODEL_KERNEL_TARGETS :=
MODEL_DEPS           :=

include $(sort $(wildcard src/models/*/package.mk))

DEPS := $(CORE_CPP_OBJS:.o=.d) $(MODEL_DEPS) $(OBJ)/main.d $(OBJ)/tests/test_laminar.d

.PHONY: all core models kernels test clean

all: core models

core: $(RUNTIME_KERNEL_SOS) $(RUNTIME_KERNEL_ELFS) $(CORE_LIB) $(BUILD)/laminar

models: $(MODEL_PLUGINS) $(MODEL_KERNEL_TARGETS)

kernels: $(RUNTIME_KERNEL_SOS) $(RUNTIME_KERNEL_ELFS) $(MODEL_KERNEL_TARGETS)

# Core shared library (exports ModelPackage contract + scheduler + KV + HTTP + GPU runtime)
$(CORE_LIB): $(CORE_CPP_OBJS) $(CORE_HIP_OBJS) | $(BUILD)
	$(HIPCC) --offload-arch=$(ARCH) -std=c++20 -shared -fPIC $^ -o $@ $(LDFLAGS)

# Main CLI binary: linked STRICTLY against liblaminar_core.so (loads model plugins dynamically!)
$(BUILD)/laminar: $(OBJ)/main.o $(CORE_LIB) | $(BUILD)
	$(CXX) -std=c++20 $(OBJ)/main.o -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -llaminar_core $(LDFLAGS) -o $@
# Full test suite (tests core + dynamically loaded plugins + package unit contracts)
$(BUILD)/laminar_tests: $(OBJ)/tests/test_laminar.o $(CORE_LIB) $(MODEL_PLUGINS) | $(BUILD)
	$(CXX) -std=c++20 $(OBJ)/tests/test_laminar.o \
	    -L$(BUILD) -L$(MDIR) -Wl,-rpath,'$$ORIGIN:$$ORIGIN/models' \
	    -llaminar_core $(patsubst $(MDIR)/lib%.so,-l%,$(filter %.so,$(MODEL_PLUGINS))) $(LDFLAGS) -o $@

test: all $(BUILD)/laminar_tests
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

# Shared model-agnostic runtime kernels
$(KDIR)/liblaminar_xgmi.so: kernels/runtime/ep4_xgmi_xcc.hip kernels/runtime/hw_profiler.hpp | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -Ikernels/runtime $< -o $@

$(KDIR)/liblaminar_xgmi_tp8.so: kernels/runtime/ep4_xgmi_xcc.hip kernels/runtime/hw_profiler.hpp | $(KDIR)
	$(HIPCC) $(HIPFLAGS) -DEP_SIZE=8 -Ikernels/runtime $< -o $@

$(KDIR)/laminar_%.elf: $(KDIR)/liblaminar_%.so
	$(OBJCOPY) --dump-section=.hip_fatbin=$@.fb $<
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--$(ARCH) --input=$@.fb --output=$@ --unbundle
	rm -f $@.fb

$(BUILD) $(KDIR) $(MDIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

-include $(DEPS)
