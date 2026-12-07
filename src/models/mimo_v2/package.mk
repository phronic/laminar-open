# SPDX-License-Identifier: Apache-2.0
# Standalone MiMo-V2 Model Package build fragment (included by top-level Makefile).
#
# Builds:
#   - $(MDIR)/liblaminar_model_mimo_v2.so          (standalone dynamic plugin implementing ModelPackage ABI v1)
#   - $(KDIR)/mimo_v2/liblaminar_*.so + *.elf      (MiMo-V2 HIP/HSA megakernels)
#   - $(KDIR)/mimo_v2/fmha_v3_hd192x128_causal*.co (prebuilt MI300 FMHA v3 ASM modules)

MIMO_V2_DIR      := src/models/mimo_v2
MIMO_V2_KSRC     := $(MIMO_V2_DIR)/kernels
MIMO_V2_KOUT     := $(KDIR)/mimo_v2

MIMO_V2_CPP_SRCS := \
    $(MIMO_V2_DIR)/mimo_runtime.cpp \
    $(MIMO_V2_DIR)/multimodal_gpu.cpp \
    $(MIMO_V2_DIR)/mimo_kv_transfer.cpp \
    $(MIMO_V2_DIR)/mimo_model.cpp

MIMO_V2_HIP_SRCS := \
    $(MIMO_V2_DIR)/mimo_gpu_ops.hip

MIMO_V2_CPP_OBJS := $(patsubst src/%.cpp,$(OBJ)/%.o,$(MIMO_V2_CPP_SRCS))
MIMO_V2_HIP_OBJS := $(patsubst src/%.hip,$(OBJ)/%.o,$(MIMO_V2_HIP_SRCS))
MIMO_V2_PLUGIN   := $(MDIR)/liblaminar_model_mimo_v2.so
MIMO_V2_MANIFEST := $(MDIR)/mimo_v2.manifest.json

MIMO_V2_KERNEL_NAMES := moear_qkv verify_attn xgpu_o dense_mlp persistent draft_mlp draft_head tp4_moe ep4_moe aql_switch prefill_ar rope_kv
MIMO_V2_TP8_KERNEL_NAMES := moear_qkv_tp8 xgpu_o_tp8 dense_mlp_tp8 persistent_tp8 draft_mlp_tp8 draft_head_tp8 tp8_moe aql_switch_tp8 prefill_ar_tp8
MIMO_V2_KERNEL_NAMES += $(MIMO_V2_TP8_KERNEL_NAMES)
MIMO_V2_KERNEL_SOS   := $(patsubst %,$(MIMO_V2_KOUT)/liblaminar_%.so,$(MIMO_V2_KERNEL_NAMES))
MIMO_V2_KERNEL_ELFS  := $(patsubst %,$(MIMO_V2_KOUT)/laminar_%.elf,$(filter-out prefill_ar rope_kv ep4_moe,$(MIMO_V2_KERNEL_NAMES)))
MIMO_V2_FMHA_COS     := $(MIMO_V2_KOUT)/fmha_v3_hd192x128_causal_group.co $(MIMO_V2_KOUT)/fmha_v3_hd192x128_causal.co

MODEL_PLUGINS        += $(MIMO_V2_PLUGIN) $(MIMO_V2_MANIFEST)
MODEL_KERNEL_TARGETS += $(MIMO_V2_KERNEL_SOS) $(MIMO_V2_KERNEL_ELFS) $(MIMO_V2_FMHA_COS)
MODEL_DEPS           += $(MIMO_V2_CPP_OBJS:.o=.d)

.PHONY: model-mimo_v2
model-mimo_v2: $(MIMO_V2_PLUGIN) $(MIMO_V2_MANIFEST) $(MIMO_V2_KERNEL_SOS) $(MIMO_V2_KERNEL_ELFS) $(MIMO_V2_FMHA_COS)
$(MIMO_V2_KOUT):
	mkdir -p $@

$(OBJ)/models/mimo_v2/mimo_gpu_ops.o: $(MIMO_V2_DIR)/mimo_gpu_ops.hip include/laminar/models/mimo_v2/mimo_gpu_ops.hpp
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPOBJFLAGS) -c $< -o $@

$(MIMO_V2_PLUGIN): $(MIMO_V2_CPP_OBJS) $(MIMO_V2_HIP_OBJS) $(CORE_LIB) | $(MDIR)
	$(HIPCC) --offload-arch=$(ARCH) -std=c++20 -shared -fPIC $(MIMO_V2_CPP_OBJS) $(MIMO_V2_HIP_OBJS) \
	    -L$(BUILD) -Wl,-rpath,'$$ORIGIN/..' -llaminar_core $(LDFLAGS) -o $@


$(MIMO_V2_MANIFEST): $(MIMO_V2_DIR)/manifest.json | $(MDIR)
	cp -f $< $@
# MiMo-V2 kernel shared libraries (built in parallel with `make -j16`)
$(addprefix $(MIMO_V2_KOUT)/liblaminar_,$(addsuffix .so,$(MIMO_V2_TP8_KERNEL_NAMES))): private HIPFLAGS += -DSPEC_TP=8
$(MIMO_V2_KOUT)/liblaminar_tp8_moe.so: private HIPFLAGS += -DFURNACE_MIMO_MOE_I=256

$(MIMO_V2_KOUT)/liblaminar_moear_qkv.so $(MIMO_V2_KOUT)/liblaminar_moear_qkv_tp8.so: $(MIMO_V2_KSRC)/mimo_moear_qkv.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_verify_attn.so: $(MIMO_V2_KSRC)/mimo_verify_attn.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -mllvm -enable-post-misched=0 -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_xgpu_o.so $(MIMO_V2_KOUT)/liblaminar_xgpu_o_tp8.so: $(MIMO_V2_KSRC)/mimo_xgpu_o.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_dense_mlp.so $(MIMO_V2_KOUT)/liblaminar_dense_mlp_tp8.so: $(MIMO_V2_KSRC)/mimo_dense_mlp.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_persistent.so $(MIMO_V2_KOUT)/liblaminar_persistent_tp8.so: $(MIMO_V2_KSRC)/mimo_persistent_layer.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_draft_mlp.so $(MIMO_V2_KOUT)/liblaminar_draft_mlp_tp8.so: $(MIMO_V2_KSRC)/mimo_draft_mlp_fp8.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_draft_head.so $(MIMO_V2_KOUT)/liblaminar_draft_head_tp8.so: $(MIMO_V2_KSRC)/mimo_draft_head.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_tp4_moe.so $(MIMO_V2_KOUT)/liblaminar_tp8_moe.so: $(MIMO_V2_KSRC)/mimo_mxfp4_moe.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_ep4_moe.so: $(MIMO_V2_KSRC)/mimo_mxfp4_moe.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -DFURNACE_MIMO_MOE_I=2048 -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_aql_switch.so $(MIMO_V2_KOUT)/liblaminar_aql_switch_tp8.so: $(MIMO_V2_KSRC)/aql_full_mimo_4gpu.hip kernels/runtime/hw_profiler.hpp | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -Ikernels/runtime -I$(MIMO_V2_KSRC) $< -o $@ -lhsa-runtime64

$(MIMO_V2_KOUT)/liblaminar_prefill_ar.so $(MIMO_V2_KOUT)/liblaminar_prefill_ar_tp8.so: $(MIMO_V2_KSRC)/mimo_prefill_ar.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/liblaminar_rope_kv.so: $(MIMO_V2_KSRC)/mimo_rope_kv.hip $(MIMO_V2_KSRC)/megakernel_model_spec.cuh | $(MIMO_V2_KOUT)
	$(HIPCC) $(HIPFLAGS) -I$(MIMO_V2_KSRC) $< -o $@

$(MIMO_V2_KOUT)/laminar_%.elf: $(MIMO_V2_KOUT)/liblaminar_%.so
	$(OBJCOPY) --dump-section=.hip_fatbin=$@.fb $<
	$(BUNDLER) --type=o --targets=hipv4-amdgcn-amd-amdhsa--$(ARCH) --input=$@.fb --output=$@ --unbundle
	rm -f $@.fb

$(MIMO_V2_KOUT)/%.co: $(MIMO_V2_KSRC)/%.co | $(MIMO_V2_KOUT)
	cp -f $< $@
