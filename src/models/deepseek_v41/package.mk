# SPDX-License-Identifier: Apache-2.0
# Standalone DeepSeek-V4.1-Flash-1017 Model Package build fragment (included by top-level Makefile).
#
# Builds:
#   - $(MDIR)/liblaminar_model_deepseek_v41.so      (standalone dynamic plugin implementing ModelPackage ABI v1)
#   - $(MDIR)/deepseek_v41.manifest.json            (lazy architecture manifest)
#   - $(KDIR)/deepseek_v41/libdsv41_*.so/.elf       (7 Furnace CDNA3/gfx942 HIP megakernel libraries + AQL switch)

DSV41_DIR      := src/models/deepseek_v41
DSV41_KSRC     := $(DSV41_DIR)/kernels
DSV41_KOUT     := $(KDIR)/deepseek_v41

DSV41_CPP_SRCS := \
    $(DSV41_DIR)/dsv41_frontend.cpp \
    $(DSV41_DIR)/dsv41_runtime.cpp \
    $(DSV41_DIR)/dsv41_vision_gpu.cpp \
    $(DSV41_DIR)/dsv41_kv_transfer.cpp \
    $(DSV41_DIR)/dsv41_model_load.cpp \
    $(DSV41_DIR)/dsv41_aql_builder.cpp \
    $(DSV41_DIR)/dsv41_prefill.cpp \
    $(DSV41_DIR)/dsv41_decode.cpp
DSV41_HIP_SRCS := \
    $(DSV41_DIR)/dsv41_gpu_ops.hip

DSV41_CPP_OBJS := $(patsubst src/%.cpp,$(OBJ)/%.o,$(DSV41_CPP_SRCS))
DSV41_HIP_OBJS := $(patsubst src/%.hip,$(OBJ)/%.o,$(DSV41_HIP_SRCS))
DSV41_PLUGIN   := $(MDIR)/liblaminar_model_deepseek_v41.so
DSV41_MANIFEST := $(MDIR)/deepseek_v41.manifest.json

DSV41_HIPFLAGS := -O3 -shared -fPIC -std=c++17 --offload-arch=$(ARCH) \
                  -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -fno-gpu-rdc

DSV41_ATTN_KERNELS := aux_fused compress_index markov_draft sparse_attn tv_w8a16
DSV41_MOE_KERNELS  := fp8_block32 mxfp4_moe
DSV41_TP8_KERNELS  := aux_fused markov_draft tv_w8a16 fp8_block32 sparse_attn mxfp4_moe
DSV41_AQL_ELFS     := aux_fused compress_index fp8_block32 mxfp4_moe sparse_attn tv_w8a16 markov_draft aql_switch
DSV41_AQL_TP8_ELFS := aux_fused fp8_block32 mxfp4_moe sparse_attn tv_w8a16 markov_draft

DSV41_KERNEL_SOS := \
    $(patsubst %,$(DSV41_KOUT)/libdsv41_%.so,$(DSV41_ATTN_KERNELS) $(DSV41_MOE_KERNELS)) \
    $(patsubst %,$(DSV41_KOUT)/libdsv41_%_tp8.so,$(DSV41_TP8_KERNELS)) \
    $(DSV41_KOUT)/libdsv41_aql_switch.so
DSV41_KERNEL_ELFS := \
    $(patsubst %,$(DSV41_KOUT)/dsv41_%.elf,$(DSV41_AQL_ELFS)) \
    $(patsubst %,$(DSV41_KOUT)/dsv41_%_tp8.elf,$(DSV41_AQL_TP8_ELFS))
DSV41_HDR_DEPS := \
    $(DSV41_KSRC)/attention/megakernel_model_spec.cuh \
    $(DSV41_KSRC)/attention/megakernel_model_spec_tp4.cuh \
    $(DSV41_KSRC)/attention/megakernel_model_spec_tp8.cuh \
    $(DSV41_KSRC)/attention/megakernel_tile_tp.cuh \
    $(DSV41_KSRC)/attention/megakernel_tile_guard.cuh

MODEL_PLUGINS        += $(DSV41_PLUGIN) $(DSV41_MANIFEST)
MODEL_KERNEL_TARGETS += $(DSV41_KERNEL_SOS) $(DSV41_KERNEL_ELFS)
MODEL_DEPS           += $(DSV41_CPP_OBJS:.o=.d)

.PHONY: model-deepseek_v41 model-deepseek_v41-kernels
model-deepseek_v41-kernels: $(DSV41_KERNEL_SOS) $(DSV41_KERNEL_ELFS)
model-deepseek_v41: $(DSV41_PLUGIN) $(DSV41_MANIFEST) $(DSV41_KERNEL_SOS) $(DSV41_KERNEL_ELFS)
$(DSV41_KOUT):
	mkdir -p $@

$(OBJ)/models/deepseek_v41/dsv41_gpu_ops.o: $(DSV41_DIR)/dsv41_gpu_ops.hip include/laminar/models/deepseek_v41/dsv41_gpu_ops.hpp
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPOBJFLAGS) -c $< -o $@

$(DSV41_PLUGIN): $(DSV41_CPP_OBJS) $(DSV41_HIP_OBJS) $(CORE_LIB) | $(MDIR)
	$(HIPCC) --offload-arch=$(ARCH) -std=c++20 -shared -fPIC $(DSV41_CPP_OBJS) $(DSV41_HIP_OBJS) \
	    -L$(BUILD) -Wl,-rpath,'$$ORIGIN/..' -llaminar_core $(LDFLAGS) -o $@

$(DSV41_MANIFEST): $(DSV41_DIR)/manifest.json | $(MDIR)
	cp -f $< $@

# Furnace DeepSeek-V4.1 attention-dir HIP megakernels (TP4)
$(DSV41_KOUT)/libdsv41_aux_fused.so: $(DSV41_KSRC)/attention/dsv41_aux_fused.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_compress_index.so: $(DSV41_KSRC)/attention/dsv41_compress_index.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_markov_draft.so: $(DSV41_KSRC)/attention/dsv41_markov_draft.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_sparse_attn.so: $(DSV41_KSRC)/attention/dsv41_sparse_attn.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_tv_w8a16.so: $(DSV41_KSRC)/attention/dsv41_tv_w8a16.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

# Furnace DeepSeek-V4.1 moe-dir HIP megakernels (TP4)
$(DSV41_KOUT)/libdsv41_fp8_block32.so: $(DSV41_KSRC)/moe/dsv41_fp8_block32.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_mxfp4_moe.so: $(DSV41_KSRC)/moe/dsv41_mxfp4_moe.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -I$(DSV41_KSRC)/attention $< -o $@

# TP8 builds for TP8-capable kernels
$(DSV41_KOUT)/libdsv41_aux_fused_tp8.so: $(DSV41_KSRC)/attention/dsv41_aux_fused.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -DFURNACE_TILE_TP=8 -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_markov_draft_tp8.so: $(DSV41_KSRC)/attention/dsv41_markov_draft.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -DFURNACE_TILE_TP=8 -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_tv_w8a16_tp8.so: $(DSV41_KSRC)/attention/dsv41_tv_w8a16.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -DFURNACE_TILE_TP=8 -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_fp8_block32_tp8.so: $(DSV41_KSRC)/moe/dsv41_fp8_block32.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -DFURNACE_TILE_TP=8 -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_sparse_attn_tp8.so: $(DSV41_KSRC)/attention/dsv41_sparse_attn.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -DFURNACE_TILE_TP=8 -I$(DSV41_KSRC)/attention $< -o $@

$(DSV41_KOUT)/libdsv41_mxfp4_moe_tp8.so: $(DSV41_KSRC)/moe/dsv41_mxfp4_moe.hip $(DSV41_HDR_DEPS) | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -DFURNACE_TILE_TP=8 -I$(DSV41_KSRC)/attention $< -o $@

# Zero-Graph 4-GPU HSA/AQL packet engine & GPU-resident glue kernels
$(DSV41_KOUT)/libdsv41_aql_switch.so: $(DSV41_KSRC)/aql_dsv41_4gpu.hip include/laminar/models/deepseek_v41/dsv41_aql_runtime.hpp | $(DSV41_KOUT)
	$(HIPCC) $(DSV41_HIPFLAGS) -Iinclude -I/opt/rocm/include $< -o $@ -lhsa-runtime64

# Extract raw AMDGPU HSACO .elf code objects for direct HSA AQL loading
$(DSV41_KOUT)/dsv41_%.elf: $(DSV41_KOUT)/libdsv41_%.so
	$(OBJCOPY) --dump-section=.hip_fatbin=$@.fb $<
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--$(ARCH) --input=$@.fb --output=$@ --unbundle
	rm -f $@.fb
