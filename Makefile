# Makefile — build project Nimformer

.DEFAULT_GOAL := all

NIM      := nim
NIMFLAGS := -d:release --hints:off --mm:arc --opt:speed --path:. --path:test/codestral --path:test/deepseek-inference --path:test/spectron --path:kernelfortest
INFER_LORA_NIMCACHE := nimcache/infer-lora
INFER_LORA_NIMFLAGS := $(NIMFLAGS) -d:codestralInference
NIM_INFER_NIMCACHE := nimcache/nim-inference
BYBYLANG_TEST_BINS := test/bybylang_test/native_gpu_test_bin test/bybylang_test/cpu_test_bin test/bybylang_test/capi_test_bin
C_API_SRC := nimformers_lib.nim
C_API_NIMCACHE := nimcache/c-api
C_API_CHECK_NIMCACHE := nimcache/c-api-check

TEST_SRC  := test/spectron/test_nimformer.nim

# ── OS detection ──
ifeq ($(OS),Windows_NT)
    IS_WINDOWS := yes
    IS_MACOS := no
else
    IS_WINDOWS := no
    UNAME_S := $(shell uname -s)
    ifeq ($(UNAME_S),Darwin)
        IS_MACOS := yes
    else
        IS_MACOS := no
    endif
endif

# Shared-library name for the C ABI (C, Python, Rust, and other FFI consumers).
ifeq ($(IS_WINDOWS),yes)
    C_API_LIB := nimformers.dll
else
    ifeq ($(IS_MACOS),yes)
        C_API_LIB := libnimformers.dylib
    else
        C_API_LIB := libnimformers.so
    endif
endif

PYTHON ?= python3
PYTEST ?= pytest
PYTEST_FLAGS ?= -v

ifeq ($(IS_WINDOWS),yes)
    EXE_EXT    := 
    RUN_PREFIX :=
    RM_F        = del /Q /F
    RM_RF       = rmdir /S /Q
else
    EXE_EXT    :=
    RUN_PREFIX := ./
    RM_F        = rm -f
    RM_RF       = rm -rf
endif

TEST_BIN  := test_nimformer$(EXE_EXT)
HOOK_PLUGIN_BIN := test_hook_plugin_bin$(EXE_EXT)
SPECTRON_BUILD_NIMCACHE := nimcache/spectron-build
SPECTRON_PACK_BIN := $(SPECTRON_BUILD_NIMCACHE)/pack_tokens$(EXE_EXT)
SPECTRON_BLOCK_BIN := $(SPECTRON_BUILD_NIMCACHE)/block_decode$(EXE_EXT)
SPECTRON_DATA_REPO ?= bobbydeveloper2014/bybyai-spectron
SPECTRON_DATA_REPO_TYPE ?= model
SPECTRON_DATA_REVISION ?= main
SPECTRON_DATA_SUBDIR ?= data/scale5b
# hf download keeps the repo layout, so the corpus lands in $(SPECTRON_DATA_ROOT)/$(SPECTRON_DATA_SUBDIR).
SPECTRON_DATA_ROOT ?= test/spectron
SPECTRON_MODELS_DIR ?= test/spectron/models

# ── Mamba binaries: graft / finetune (LoRA) / inference ──
GRAFT_SRC       := test/codestral/graft_attention.nim
FINETUNE_SRC    := test/codestral/finetune_lora.nim
INFER_LORA_SRC  := test/codestral/infer_lora.nim
NIM_INFER_SRC   := test/deepseek-inference/nim_inference.nim
SPECTRON_SRC    := test/spectron/test_inferencespectron.nim
COMPACT_LORA_SRC := test/codestral/compact_lora_checkpoint.nim
MIGRATE_LORA_SRC := test/codestral/migrate_lora_json_to_bin.nim
MAMBA3_FINETUNE_SRC := test/mamba3/finetune_lora.nim

GRAFT_BIN       := graft_attention_bin$(EXE_EXT)
FINETUNE_BIN    := finetune_lora_bin$(EXE_EXT)
FINETUNE_RAM_ONLY ?= 1
FINETUNE_BACKEND ?= auto
FINETUNE_ACCELERATED_GEMM ?= 1
INFER_LORA_BIN  := infer_lora_bin$(EXE_EXT)
COMPACT_LORA_BIN := compact_lora_checkpoint$(EXE_EXT)
MIGRATE_LORA_BIN := migrate_lora_json_to_bin$(EXE_EXT)
MAMBA3_HF_FINETUNE_BIN := mamba3_hf_finetune_bin$(EXE_EXT)
NIM_INFER_BIN   := nim_inference$(EXE_EXT)
SPECTRON_BIN    := test_inferencespectron$(EXE_EXT)
CLEAN_BINS      := $(TEST_BIN) $(GRAFT_BIN) $(FINETUNE_BIN) $(INFER_LORA_BIN) $(C_API_LIB) nimformers-worker \
                   $(COMPACT_LORA_BIN) $(MIGRATE_LORA_BIN) $(MAMBA3_HF_FINETUNE_BIN) $(NIM_INFER_BIN) $(SPECTRON_BIN) \
                   $(HOOK_PLUGIN_BIN) $(BYBYLANG_TEST_BINS) $(addsuffix .nim,$(BYBYLANG_TEST_BINS))

.PHONY: shaders all build clean spectron-nexus \
        download download-models download-fir-models download-datasets download-codestral-tokenizer \
        download-spectron-scale-data download-spectron-hrm-eos \
        prepare-spectron-data prepare-spectron-scale-data prepare-spectron-eos-data build-spectron-packer \
        build-graft build-finetune build-infer-lora build-compact-lora \
        build-migrate-lora build-nim-inference build-spectron-trainer build-shared build-for-python \
        init-submodules \
        python-test python-example c-example bybylang-test hook-plugin-test bench-gflops \
        graft finetune-mamba finetune-codestral-vulkan finetune-codestral-metal hf-train build-hf-train infer-lora infer-mamba infer-deepseek mamba-pipeline \
        build-formers build-formers-arm64 formers-cli firlift formers flash-attention-test q4-gemv-test q4-gemm-test formers-test formers-fir-test formers-smoke formers-clean

all: build

# Umbrella build: shared runtime/worker for Nim, C, Python and other FFI users,
# plus the Spectron training executable kept as the repository's primary demo.
build: build-shared
	$(NIM) check $(NIMFLAGS) --nimcache:$(SPECTRON_BUILD_NIMCACHE) $(TEST_SRC)
	$(NIM) c $(NIMFLAGS) --nimcache:$(SPECTRON_BUILD_NIMCACHE) $(TEST_SRC)

# ── Spectron-Nexus: make spectron-nexus <command> [backend=metal|vulkan] [ARGS='...'] ──
#   training      build test/spectron/test_nimformer for the backend, then train
#   inference     build the chat, then answer with confidence-guided parallel block generation
#   block-decode  build block_decode, then compare block decoding with greedy decoding
# The backend defaults to metal on macOS and vulkan elsewhere; only GPU backends are accepted.
ifeq ($(IS_MACOS),yes)
backend ?= metal
else
backend ?= vulkan
endif
SPECTRON_NEXUS_COMMANDS := training inference block-decode
SPECTRON_NEXUS_COMMAND := $(word 2,$(MAKECMDGOALS))
SPECTRON_NEXUS_NIMCACHE := nimcache/spectron-nexus-$(backend)
SPECTRON_NEXUS_FLAGS = $(NIMFLAGS) -d:backend=$(backend)
define SPECTRON_ARGS_NEWLINE


endef
ifeq ($(firstword $(MAKECMDGOALS)),spectron-nexus)
# The command words are arguments of spectron-nexus, not targets of their own.
$(SPECTRON_NEXUS_COMMANDS):
	@:
endif

spectron-nexus:
ifneq ($(backend),metal)
ifneq ($(backend),vulkan)
	@echo "[spectron-nexus] backend must be metal or vulkan (got '$(backend)')"
	@exit 1
endif
endif
ifeq ($(SPECTRON_NEXUS_COMMAND),training)
	@echo "[spectron-nexus] training on $(backend)"
	$(NIM) c $(SPECTRON_NEXUS_FLAGS) --nimcache:$(SPECTRON_NEXUS_NIMCACHE)/training $(TEST_SRC)
	$(RUN_PREFIX)test/spectron/$(TEST_BIN) $(subst $(SPECTRON_ARGS_NEWLINE), ,$(ARGS))
else ifeq ($(SPECTRON_NEXUS_COMMAND),inference)
	@echo "[spectron-nexus] inference on $(backend)"
	$(NIM) c $(SPECTRON_NEXUS_FLAGS) --nimcache:$(SPECTRON_NEXUS_NIMCACHE)/inference -o:$(SPECTRON_BIN) $(SPECTRON_SRC)
	$(RUN_PREFIX)$(SPECTRON_BIN) $(ARGS)
else ifeq ($(SPECTRON_NEXUS_COMMAND),block-decode)
	@echo "[spectron-nexus] block decoding on $(backend)"
	$(NIM) c $(SPECTRON_NEXUS_FLAGS) --nimcache:$(SPECTRON_NEXUS_NIMCACHE)/block -o:$(SPECTRON_BLOCK_BIN) test/spectron/block_decode.nim
	$(SPECTRON_BLOCK_BIN) $(ARGS)
else
	@echo "Usage: make spectron-nexus training|inference|block-decode [backend=metal|vulkan] [ARGS='...']"
	@exit 1
endif

clean:
ifeq ($(IS_WINDOWS),yes)
	-$(RM_F) $(CLEAN_BINS) $(addsuffix .exe,$(CLEAN_BINS))
	-if exist nimcache $(RM_RF) nimcache
	-del /Q /F model_*.nimq 2>nul
else
	$(RM_F) $(CLEAN_BINS) $(addsuffix .exe,$(CLEAN_BINS))
	$(RM_RF) nimcache
	$(RM_F) model_*.nimq
endif

# Download public Hugging Face assets into the paths used by inference/training.
download-models: download-fir-models download-spectron-hrm-eos
	@set -eu; \
	mkdir -p test/deepseek-inference/models test/codestral/models/hf \
	  test/mamba3/models/mamba3-siso-187m test/mamba3/models/runs/mamba3-siso-187m-gated \
	  test/mamba3/models/mamba3-siso-1.5b test/mamba3/models/runs/mamba3-siso-1.5b-gated \
	  test/math_spectronnexus/models; \
	curl -fL --retry 3 -C - https://huggingface.co/bobbydeveloper2014/Math-SpectronNexus/resolve/main/sequence_program.nimq -o test/math_spectronnexus/models/sequence_program.nimq; \
	curl -fL --retry 3 -C - https://huggingface.co/bobbydeveloper2014/bybyai-spectron/resolve/main/spectron_bpe_tokenizer.json -o test/spectron/models/spectron_bpe_tokenizer.json; \
	for file in model.nimq config.json tokenizer.json tokenizer_config.json; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/deepseek-coder-6.7b-nimq/resolve/main/$$file" -o "test/deepseek-inference/models/$$file"; \
	done; \
	for file in config.json params.json generation_config.json special_tokens_map.json tokenizer.json tokenizer_config.json tokenizer.model tokenizer.model.v3 chat_template.jinja; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/codestral-v0.1-7b-nimq/resolve/main/$$file" -o "test/codestral/models/hf/$$file"; \
	done; \
	curl -fL --retry 3 -C - https://huggingface.co/bobbydeveloper2014/codestral-v0.1-7b-nimq/resolve/main/codestral_mamba_only.nimq -o test/codestral/models/codestral_mamba_only.nimq; \
	curl -fL --retry 3 -C - https://huggingface.co/bobbydeveloper2014/codestral-v0.1-nimq-qlora-linearattention/resolve/main/jamba_parallel_lora.bin -o test/codestral/models/jamba_parallel_lora.bin; \
	echo 'test/codestral/models/hf' > test/codestral/models/jamba_parallel_lora.bin.hf_tokenizer_dir; \
	for file in mamba3_siso_187m.nimq; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/mamba-siso-175m-nimq/resolve/main/$$file" -o "test/mamba3/models/$$file"; \
	done; \
	for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/mamba-siso-175m-nimq/resolve/main/$$file" -o "test/mamba3/models/mamba3-siso-187m/$$file"; \
	done; \
	for file in lora.bin; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/mamba-siso-175m-nimq/resolve/main/$$file" -o "test/mamba3/models/runs/mamba3-siso-187m-gated/$$file"; \
	done; \
	echo 'test/mamba3/models/mamba3-siso-187m' > test/mamba3/models/runs/mamba3-siso-187m-gated/lora.bin.hf_tokenizer_dir; \
	curl -fL --retry 3 -C - https://huggingface.co/bobbydeveloper2014/mamba-siso-1.5b-nimq/resolve/main/mamba3_siso_1.5b.nimq -o test/mamba3/models/mamba3_siso_1.5b.nimq; \
	for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/mamba-siso-1.5b-nimq/resolve/main/$$file" -o "test/mamba3/models/mamba3-siso-1.5b/$$file"; \
	done; \
	for file in lora-g1.bin; do \
	  curl -fL --retry 3 -C - "https://huggingface.co/bobbydeveloper2014/mamba-siso-1.5b-nimq/resolve/main/$$file" -o "test/mamba3/models/runs/mamba3-siso-1.5b-gated/$$file"; \
	done; \
	echo 'test/mamba3/models/mamba3-siso-1.5b' > test/mamba3/models/runs/mamba3-siso-1.5b-gated/lora-g1.bin.hf_tokenizer_dir

download-spectron-hrm-eos:
	@if [ -s "$(SPECTRON_MODELS_DIR)/finetune.nimq" ]; then \
	  echo "Using local $(SPECTRON_MODELS_DIR)/finetune.nimq"; \
	else \
	  command -v hf >/dev/null 2>&1 || { echo "hf not found: pip install -U huggingface_hub"; exit 1; }; \
	  hf download $(SPECTRON_DATA_REPO) finetune.nimq --local-dir "$(SPECTRON_MODELS_DIR)"; \
	fi
	@test -s "$(SPECTRON_MODELS_DIR)/finetune.nimq"

# FIR models used by formers-cli (weights, tokenizer and model.fir in each folder).
# Needs the Hugging Face CLI: pip install -U huggingface_hub
FIR_MODEL_REPOS := forge-500m-chat forge-500m-chat-fir gpt2-125m huihui-moe-fir
download-fir-models:
	@command -v hf >/dev/null 2>&1 || { echo "hf not found: pip install -U huggingface_hub"; exit 1; }
	@set -eu; for m in $(FIR_MODEL_REPOS); do \
	  echo "[download] bobbydeveloper2014/$$m -> models/$$m"; \
	  hf download bobbydeveloper2014/$$m --local-dir models/$$m; \
	done

# Repair tokenizer assets without downloading multi-GB model weights again.
download-codestral-tokenizer:
	bash test/codestral/download_codestral_tokenizer.sh "$(INFER_LORA_DEFAULT_HFDIR)"

build-spectron-packer:
	$(NIM) c $(NIMFLAGS) --nimcache:$(SPECTRON_BUILD_NIMCACHE)/pack -o:$(SPECTRON_PACK_BIN) test/spectron/pack_tokens.nim

prepare-spectron-data: build-spectron-packer
	$(PYTHON) -B test/spectron/prepare_packed_data.py --packer "$(SPECTRON_PACK_BIN)" $(ARGS)

prepare-spectron-scale-data: build-spectron-packer
	$(PYTHON) -B test/spectron/prepare_scale_data.py --packer "$(SPECTRON_PACK_BIN)" $(ARGS)

prepare-spectron-eos-data: build-spectron-packer
	$(PYTHON) -B test/spectron/prepare_eos_data.py --packer "$(SPECTRON_PACK_BIN)" $(ARGS)

download-spectron-scale-data:
	@command -v hf >/dev/null 2>&1 || { echo "hf not found: pip install -U huggingface_hub"; exit 1; }
	hf download $(SPECTRON_DATA_REPO) --repo-type $(SPECTRON_DATA_REPO_TYPE) --revision $(SPECTRON_DATA_REVISION) \
	  --include "$(SPECTRON_DATA_SUBDIR)/*" --exclude "$(SPECTRON_DATA_SUBDIR)/eos/*" \
	  --local-dir "$(SPECTRON_DATA_ROOT)"
	@test -s "$(SPECTRON_DATA_ROOT)/$(SPECTRON_DATA_SUBDIR)/manifest.json"
	@test -s "$(SPECTRON_DATA_ROOT)/$(SPECTRON_DATA_SUBDIR)/python-code-jsonl.bin" || { echo "Downloaded Spectron corpus is missing python-code-jsonl.bin"; exit 1; }
	@test -s "$(SPECTRON_DATA_ROOT)/$(SPECTRON_DATA_SUBDIR)/python-code-jsonl.tokens" || { echo "Downloaded Spectron corpus is missing the Python JSONL token receipt"; exit 1; }

download: download-datasets

download-datasets: download-spectron-scale-data
	@set -eu; \
	mkdir -p test/spectron; \
	for shard in 1 2 3 4 5; do \
	  file="python_code_dataset_$${shard}.jsonl"; \
	  curl -fL --retry 3 -C - "https://huggingface.co/datasets/bobbydeveloper2014/python-code/resolve/main/$$file" -o "test/spectron/$$file"; \
	done; \
	curl -fL --retry 3 -C - https://huggingface.co/datasets/bobbydeveloper2014/mega-nim-python-code/resolve/main/nim_python_code_dataset_mega.jsonl -o test/spectron/nim_python_code_dataset_mega.jsonl

# ══════════════════════════════════════════════════════════════════
# Mamba: graft (Attention grafted into a Mamba-only checkpoint) / LoRA finetune /
# inference. Every target BUILDS AND THEN RUNS with sensible defaults when
# no ARGS are given - it always logs what it runs (which values,
# defaults or ARGS) and prints argument help when a required file is missing.
# ══════════════════════════════════════════════════════════════════

# Per-target defaults (override with environment variables or make graft ARGS="...")
# GRAFT_DEFAULT_OLD = GRAFT_DEFAULT_OUT = test/codestral/models/codestral_mamba_only.nimq:
# DELIBERATE - this .nimq is the output of quantize_codestral.nim (see the usage
# in that file) AND ALSO the CFG_NIMQ_PATH_DEFAULT that finetune_lora.nim
# reads back (finetune-mamba defaults to no argv). Graft OVERWRITES that very file
# (it reads everything into RAM first, then writes - safe with the current jamba_hybrid.
# loadCheckpoint/saveCheckpoint) so finetune-mamba always sees the
# "grafted" file without renaming. To keep the original, pass ARGS
# with another output name.
GRAFT_DEFAULT_OLD     := test/codestral/models/codestral_mamba_only.nimq
GRAFT_DEFAULT_PATTERN := $(shell python3 -c "print('MMMA'*16)" 2>/dev/null || echo MMMA)
GRAFT_DEFAULT_OUT     := test/codestral/models/codestral_mamba_only.nimq

INFER_LORA_DEFAULT_CKPT  := test/codestral/models/jamba_parallel_lora.bin
# The "[INST] ...[/INST] " template is for Codestral (Mistral tokenizer V3),
# not ChatML "<|user|>/<|assistant|>" (see
# finetune_lora.nim/lineToText and infer_lora.nim). The space after
# "[/INST]" is kept to match the training distribution (see the comment in infer_lora.nim).
INFER_LORA_DEFAULT_PROMPT:= [INST] Xin chao[/INST] 
INFER_LORA_DEFAULT_TEMP  := 0.7
# ADDED: infer_lora.nim (the "no LoRA checkpoint" fallback branch) still loads
# the REAL tokenizer through newHfTokenizer(hfDir) AND reads the base weights through nimqPath -
# the Makefile did NOT pass these 2 values BEFORE, so they fell back to the
# CFG_HF_DIR_DEFAULT/CFG_NIMQ_PATH_DEFAULT hard-coded SEPARATELY in infer_lora.nim
# (each binary used to have its own default path); set here to match
# the tokenizer and base checkpoint in test/codestral/models/.
INFER_LORA_DEFAULT_HFDIR := test/codestral/models/hf
INFER_LORA_DEFAULT_NIMQ  := $(GRAFT_DEFAULT_OUT)

# infer-deepseek (nim_inference.nim) is NOT part of the Mamba/LoRA pipeline -
# it is separate inference for another, GPTQ model (deepseek-coder). The default
# backend is "auto", like the parameterless newBackend() used across the repo.
INFER_DEEPSEEK_DEFAULT_MODEL   := test/deepseek-inference/models
INFER_DEEPSEEK_DEFAULT_NIMQ    := test/deepseek-inference/models/model.nimq
INFER_DEEPSEEK_DEFAULT_BACKEND := auto

build-graft:
	$(NIM) check $(NIMFLAGS) $(GRAFT_SRC)
	$(NIM) c $(NIMFLAGS) -o:$(GRAFT_BIN) $(GRAFT_SRC)

build-finetune:
	$(NIM) check $(NIMFLAGS) $(FINETUNE_SRC)
	$(NIM) c $(NIMFLAGS) -o:$(FINETUNE_BIN) $(FINETUNE_SRC)

# Direct Hugging Face source loading is opt-in and requires nimpy + Python torch.
build-hf-train:
	$(NIM) c $(NIMFLAGS) -d:mamba3HfSource -o:$(MAMBA3_HF_FINETUNE_BIN) $(MAMBA3_FINETUNE_SRC)

hf-train: build-hf-train
	$(RUN_PREFIX)$(MAMBA3_HF_FINETUNE_BIN) $(ARGS)

# Infer defaults: independent decode kernels in one session + resident GPU
# prefill (R/P/G). One-dispatch is opt-in after the Iris 640 end-to-end A/B.
# Compare paths with: make infer-lora BYBY_ONE_DISPATCH=1 /
# BYBY_PREFILL_RESIDENT=0 /
# BYBY_GEMV_VARIANT=0 / BYBY_PREFILL_PARALLEL=0 / BYBY_MAMBA_SCAN_PARALLEL=0 /
# BYBY_LP_SCAN_SERIAL=1 / BYBY_FP4_PAD_M=0.
# LoRA is always merged into the resident FP4-KM base (bounded in-place merge).
export BYBY_MODEL_MMAP ?= 1
export BYBY_MERGE_SCRATCH_MIB ?= 64
export BYBY_GEMV_TG ?= auto
export BYBY_ONE_DISPATCH ?= 0
# Auto selects the available backend; request Vulkan explicitly when needed.
export BYBY_INFER_BACKEND ?= auto
export BYBY_VULKAN_DEVICE_LOCAL ?= auto
export BYBY_PREFILL_RESIDENT ?= 1
export BYBY_GEMV_VARIANT ?= auto
export BYBY_PREFILL_FP4_KERNEL ?= auto
export BYBY_GPU_AUTOTUNE ?= 1
export BYBY_Q4_TUNED ?= 1
export BYBY_VULKAN_TENSOR_CORES ?= 1
export BYBY_MERGE_ALL_LAYERS_SESSION ?= 1
export BYBY_MERGE_QKV_ATTN_SESSION ?= 1
export BYBY_DISABLE_KV_RESIDENT ?= 0
export BYBY_DECODE_PROFILE ?= 1
export BYBY_PREFILL_PROFILE ?= 1
export BYBY_INFER_VERBOSE ?= 1
export BYBY_DEBUG_SAMPLING ?= 0
export BYBY_G_DIAGNOSTICS ?= 0
export BYBY_TRACE_BLOCKS ?= 0
export BYBY_MACOS_HIGH_PRIORITY ?= 1

build-infer-lora:
	$(NIM) check $(NIMFLAGS) kernelfortest/fp4_gemv_gpu.nim
	$(NIM) check $(INFER_LORA_NIMFLAGS) $(INFER_LORA_SRC)
	$(NIM) c $(INFER_LORA_NIMFLAGS) --nimcache:$(INFER_LORA_NIMCACHE) -o:$(INFER_LORA_BIN) $(INFER_LORA_SRC)

build-compact-lora:
	$(NIM) check $(NIMFLAGS) $(COMPACT_LORA_SRC)
	$(NIM) c $(NIMFLAGS) -o:$(COMPACT_LORA_BIN) $(COMPACT_LORA_SRC)

build-migrate-lora:
	$(NIM) check $(NIMFLAGS) $(MIGRATE_LORA_SRC)
	$(NIM) c $(NIMFLAGS) -o:$(MIGRATE_LORA_BIN) $(MIGRATE_LORA_SRC)

build-nim-inference:
	$(NIM) check $(NIMFLAGS) $(NIM_INFER_SRC)
	$(NIM) c $(NIMFLAGS) --nimcache:$(NIM_INFER_NIMCACHE) -o:$(NIM_INFER_BIN) $(NIM_INFER_SRC)

# Build test/spectron/test_nimformer for one GPU backend without running it (Colab uses vulkan).
SPECTRON_TRAIN_BACKEND ?= vulkan
build-spectron-trainer:
	$(NIM) c $(NIMFLAGS) -d:backend=$(SPECTRON_TRAIN_BACKEND) --nimcache:nimcache/spectron-$(SPECTRON_TRAIN_BACKEND) $(TEST_SRC)

# Ensure the vendored runtime is checked out at the commit pinned by this
# framework revision. A normal `git pull` does not update submodule contents.
init-submodules:
	git submodule update --init --recursive vendor/bybylang

build-shared: init-submodules
	$(NIM) check $(NIMFLAGS) --nimcache:$(C_API_CHECK_NIMCACHE) $(C_API_SRC)
	$(NIM) c $(NIMFLAGS) --app:lib --nimcache:$(C_API_NIMCACHE) -o:$(C_API_LIB) $(C_API_SRC)
	$(NIM) c $(NIMFLAGS) --nimcache:nimcache/shared-worker -o:nimformers-worker$(EXE_EXT) parallel/worker.nim
	@echo "Built $(C_API_LIB) (C ABI v2) and nimformers-worker$(EXE_EXT); header: include/nimformers.h"

# Compatibility alias retained for older Python-specific setup instructions.
build-for-python: build-shared
	@echo "build-for-python is a compatibility alias; use make build for the full build"

python-test: build-shared
	@echo "[python-test] Suite: test/python_test"
	@echo "[python-test] Library: $(C_API_LIB) (C ABI v2)"
	$(PYTEST) $(PYTEST_FLAGS) test/python_test
	@echo "[python-test] Suite finished."

python-example: build-shared
	$(PYTHON) examples/python/basic.py

c-example: build-shared
	$(CC) -Iinclude examples/c/smoke.c -L. -lnimformers -Wl,-rpath,$(CURDIR) -o examples/c/smoke
	DYLD_LIBRARY_PATH=. LD_LIBRARY_PATH=. ./examples/c/smoke

bybylang-test:
	bash ./test/bybylang_test/run.sh

bench-gflops: build-shared
	$(PYTHON) benchmarks/bench_gflops.py

hook-plugin-test:
	$(NIM) c $(NIMFLAGS) --path:examples/nim/plugins --nimcache:nimcache/hook-plugin-test -o:$(HOOK_PLUGIN_BIN) test/hooks/test_hook_plugin.nim
	$(RUN_PREFIX)$(HOOK_PLUGIN_BIN)

# ── graft: build + RUN AUTOMATICALLY. No ARGS -> the GRAFT_DEFAULT_*
# defaults. If the default old.bin/.nimq does not exist, PRINTS HELP
# and stops (does not run blindly). ──
# custom example: make graft ARGS="checkpoint.bin MMAMMSM out.bin"
graft: build-graft
ifeq ($(strip $(ARGS)),)
	@echo "[graft] No ARGS -> using the defaults:"
	@echo "[graft]   old     = $(GRAFT_DEFAULT_OLD)"
	@echo "[graft]   pattern = $(GRAFT_DEFAULT_PATTERN)"
	@echo "[graft]   out     = $(GRAFT_DEFAULT_OUT)"
	@if [ "$(GRAFT_DEFAULT_OLD)" = "$(GRAFT_DEFAULT_OUT)" ]; then \
		echo "[graft] NOTE: out has the same name as old (deliberate, see the GRAFT_DEFAULT_* comment in the Makefile) - $(GRAFT_DEFAULT_OLD) will be OVERWRITTEN after grafting."; \
	fi
	@if [ ! -f "$(GRAFT_DEFAULT_OLD)" ]; then \
		echo "[graft] ERROR: $(GRAFT_DEFAULT_OLD) not found."; \
		echo "[graft] This file must exist first (output of test/codestral/quantize_codestral_bin <hf_dir> $(GRAFT_DEFAULT_OLD))."; \
		echo "[graft] Usage: make graft ARGS=\"<old.bin> <pattern vd MMAMMSM> <out.bin>\""; \
		echo "[graft]         or: make graft ARGS=\"--from-hf <hf.bin> <vocab> <embedDim> <nHeads> <ffMult> <nLayers> <pattern> <out.bin>\""; \
		exit 1; \
	fi
	@echo "[graft] Running: $(RUN_PREFIX)$(GRAFT_BIN) $(GRAFT_DEFAULT_OLD) $(GRAFT_DEFAULT_PATTERN) $(GRAFT_DEFAULT_OUT)"
	$(RUN_PREFIX)$(GRAFT_BIN) $(GRAFT_DEFAULT_OLD) $(GRAFT_DEFAULT_PATTERN) $(GRAFT_DEFAULT_OUT)
else
	@echo "[graft] Running with the given ARGS: $(RUN_PREFIX)$(GRAFT_BIN) $(ARGS)"
	$(RUN_PREFIX)$(GRAFT_BIN) $(ARGS)
endif

# ── finetune-mamba: finetune_lora.nim NOW READS ARGV (optional) and falls back
# to its fixed config (CFG_*_DEFAULT in finetune_lora.nim) when nothing is given.
# argv order: initMode oldCheckpoint hfDir hfSource nimqPath outCheckpointPath ──
# custom example: make finetune-mamba ARGS="codestral - test/codestral/models/hf nimq test/codestral/models/codestral_mamba_only.nimq test/codestral/models/my_lora.bin"
# (use "-" for a parameter that keeps its default when a later one must be set)
finetune-mamba: build-finetune
ifeq ($(strip $(ARGS)),)
	@echo "[finetune-mamba] No ARGS -> using the fixed config in finetune_lora.nim (CFG_*_DEFAULT)."
	@echo "[finetune-mamba] Running: $(RUN_PREFIX)$(FINETUNE_BIN)"
	$(FINETUNE_ENV) $(RUN_PREFIX)$(FINETUNE_BIN)
else
	@echo "[finetune-mamba] Running with the given ARGS: $(RUN_PREFIX)$(FINETUNE_BIN) $(ARGS)"
	$(FINETUNE_ENV) $(RUN_PREFIX)$(FINETUNE_BIN) $(ARGS)
endif

# RAM-only Codestral runs. Vulkan uses cooperative matrices when the device
# exposes them; Metal uses the register-blocked SIMD GEMM path.
ifeq ($(IS_WINDOWS),yes)
FINETUNE_ENV = set BYBY_FINETUNE_RAM_ONLY=$(FINETUNE_RAM_ONLY)&& set BYBY_FINETUNE_BACKEND=$(FINETUNE_BACKEND)&& set BYBY_FINETUNE_ACCELERATED_GEMM=$(FINETUNE_ACCELERATED_GEMM)&&
else
FINETUNE_ENV = env BYBY_FINETUNE_RAM_ONLY=$(FINETUNE_RAM_ONLY) BYBY_FINETUNE_BACKEND=$(FINETUNE_BACKEND) BYBY_FINETUNE_ACCELERATED_GEMM=$(FINETUNE_ACCELERATED_GEMM)
endif

finetune-codestral-vulkan: FINETUNE_BACKEND = vulkan
finetune-codestral-vulkan: finetune-mamba

finetune-codestral-metal: FINETUNE_BACKEND = metal
finetune-codestral-metal: finetune-mamba

# ── infer-lora: no ARGS -> the INFER_LORA_DEFAULT_* defaults.
# If the default checkpoint does not exist, prints help and stops. ──
# full argv: ckptPath prompt temperature hfDir nimqPath (the last 2 are NEW -
# infer_lora.nim needs both hfDir (the real tokenizer) AND nimqPath (the base
# weights, used when falling back to pure Mamba with no LoRA checkpoint yet)).
# custom example: make infer-lora ARGS="test/codestral/models/jamba_lora.bin '[INST] Xin chao[/INST] ' 0.7 test/codestral/models/hf test/codestral/models/codestral_mamba_only.nimq"
infer-lora: build-infer-lora
ifeq ($(strip $(ARGS)),)
	@echo "[infer-lora] No ARGS -> using the defaults:"
	@echo "[infer-lora]   checkpoint prefix (name)     = $(INFER_LORA_DEFAULT_CKPT)"
	@echo "[infer-lora]   LoRA adapter (if any)        = $(INFER_LORA_DEFAULT_CKPT)"
	@echo "[infer-lora]   prompt      = $(INFER_LORA_DEFAULT_PROMPT)"
	@echo "[infer-lora]   temperature = $(INFER_LORA_DEFAULT_TEMP)"
	@echo "[infer-lora]   hfDir       = $(INFER_LORA_DEFAULT_HFDIR)"
	@echo "[infer-lora]   nimqPath    = $(INFER_LORA_DEFAULT_NIMQ)"
	@if [ -f "$(INFER_LORA_DEFAULT_CKPT)" ]; then \
		echo "[infer-lora] Found $(INFER_LORA_DEFAULT_CKPT) -> using the trained LoRA."; \
	else \
		echo "[infer-lora] $(INFER_LORA_DEFAULT_CKPT) NOT found - infer_lora.nim will AUTOMATICALLY"; \
		echo "[infer-lora] fall back to PURE Mamba from the pretrained base (no error, see loadPureMambaForInfer)."; \
		echo "[infer-lora] Run 'make finetune-mamba' first to use a fine-tuned version."; \
	fi
	@if [ ! -f "$(INFER_LORA_DEFAULT_NIMQ)" ]; then \
		echo "[infer-lora] WARNING: $(INFER_LORA_DEFAULT_NIMQ) not found - run 'make graft' (or quantize_codestral_bin) first."; \
	fi
	@echo "[infer-lora] Running: $(RUN_PREFIX)$(INFER_LORA_BIN) $(INFER_LORA_DEFAULT_CKPT) \"$(INFER_LORA_DEFAULT_PROMPT)\" $(INFER_LORA_DEFAULT_TEMP) \"$(INFER_LORA_DEFAULT_HFDIR)\" $(INFER_LORA_DEFAULT_NIMQ)"
	$(RUN_PREFIX)$(INFER_LORA_BIN) "$(INFER_LORA_DEFAULT_CKPT)" "$(INFER_LORA_DEFAULT_PROMPT)" "$(INFER_LORA_DEFAULT_TEMP)" "$(INFER_LORA_DEFAULT_HFDIR)" "$(INFER_LORA_DEFAULT_NIMQ)"
else
	@echo "[infer-lora] Running with the given ARGS: $(RUN_PREFIX)$(INFER_LORA_BIN) $(ARGS)"
	$(RUN_PREFIX)$(INFER_LORA_BIN) $(ARGS)
endif

# ── infer-mamba: ALIAS of infer-lora - the RIGHT inference for the
# Mamba pipeline (graft -> finetune-mamba -> infer-mamba), using the
# FINE-TUNED checkpoint (base .bin + .lora.json adapter) through infer_lora_bin, NOT
# a separate GPTQ model. For the deepseek GPTQ model,
# unrelated to Mamba, use 'make infer-deepseek'. ──
infer-mamba: infer-lora

# ── infer-deepseek: inference through nim_inference.nim - a COMPLETELY SEPARATE GPTQ model
# (deepseek-coder), NOT sharing the Mamba graft/finetune
# pipeline. Default backend "auto" (like the parameterless newBackend() used
# across the repo - picks an available GPU, raises if there is none instead of
# silently falling back to the CPU). ──
# custom example: make infer-deepseek ARGS="test/deepseek-inference/models test/deepseek-inference/models/model.nimq auto"
infer-deepseek: build-nim-inference
ifeq ($(strip $(ARGS)),)
	@echo "[infer-deepseek] No ARGS -> using the defaults:"
	@echo "[infer-deepseek]   modelPath = $(INFER_DEEPSEEK_DEFAULT_MODEL)"
	@echo "[infer-deepseek]   nimqPath  = $(INFER_DEEPSEEK_DEFAULT_NIMQ)"
	@echo "[infer-deepseek]   backend   = $(INFER_DEEPSEEK_DEFAULT_BACKEND)"
	@if [ ! -f "$(INFER_DEEPSEEK_DEFAULT_NIMQ)" ]; then \
		echo "[infer-deepseek] WARNING: $(INFER_DEEPSEEK_DEFAULT_NIMQ) not found in the current directory - loading the weights will fail."; \
		echo "[infer-deepseek] Usage: make infer-deepseek ARGS=\"<modelPath> <nimqPath> <backend> <prompt> <maxNewTokens> <temperature> <topP> <systemText>\""; \
	fi
	@echo "[infer-deepseek] Running: $(RUN_PREFIX)$(NIM_INFER_BIN) $(INFER_DEEPSEEK_DEFAULT_MODEL) $(INFER_DEEPSEEK_DEFAULT_NIMQ) $(INFER_DEEPSEEK_DEFAULT_BACKEND)"
	$(RUN_PREFIX)$(NIM_INFER_BIN) "$(INFER_DEEPSEEK_DEFAULT_MODEL)" "$(INFER_DEEPSEEK_DEFAULT_NIMQ)" "$(INFER_DEEPSEEK_DEFAULT_BACKEND)"
else
	@echo "[infer-deepseek] Running with the given ARGS: $(RUN_PREFIX)$(NIM_INFER_BIN) $(ARGS)"
	$(RUN_PREFIX)$(NIM_INFER_BIN) $(ARGS)
endif

# ── formers.n: the llama.cpp-style CLI and FIR lifter live in their own repository
# (https://github.com/bobbyshop-vui/formers.n) and import this framework as an
# installed Nimble package. These targets only forward to a sibling checkout and
# point it at THIS checkout instead of the installed package ──
#   make formers-cli                      build formers-cli and firlift in $(FORMERS_N_DIR)
#   make firlift                          build only the lifter
#   make formers                          build, then chat with FORMERS_MODELS
#   make formers FORMERS_MODELS=test/deepseek-inference/models
#   make formers ARGS='--models test/codestral/models -p "..." -n 128'
FORMERS_N_DIR  ?= $(abspath $(CURDIR)/../formers.n)
FORMERS_N_MAKE  = $(MAKE) -C $(FORMERS_N_DIR) NIMFORMERS_DIR=$(CURDIR) FORMERS_MODELS_ROOT=$(CURDIR)
FORMERS_CLI    := $(FORMERS_N_DIR)/formers-cli
FORMERS_MODELS ?= test/codestral/models

build-formers:
	$(FORMERS_N_MAKE) build

build-formers-arm64:
	$(FORMERS_N_MAKE) build-arm64

formers-cli: build-formers

firlift:
	$(FORMERS_N_MAKE) firlift

formers: build-formers
ifeq ($(strip $(ARGS)),)
	@if [ ! -d "$(FORMERS_MODELS)" ]; then \
		echo "[formers] $(FORMERS_MODELS) not found - run make download-models, or pass FORMERS_MODELS=<dir> / ARGS='--models <dir> ...'"; \
		exit 1; \
	fi
	$(FORMERS_CLI) --models "$(FORMERS_MODELS)" -cnv
else
	$(FORMERS_CLI) $(ARGS)
endif

flash-attention-test:
	nim c -d:release --hints:off --path:vendor/bybylang --nimcache:nimcache/test-flash \
	  -o:nimcache/test-flash/test_flash_attention test/deepseek-inference/test_flash_attention.nim
	nimcache/test-flash/test_flash_attention $(ARGS)

q4-gemv-test:
	nim c -d:release --hints:off --path:. --path:vendor/bybylang --path:kernelfortest --nimcache:nimcache/bench-q4gemv \
	  -o:nimcache/bench-q4gemv/bench_q4_gemv test/deepseek-inference/bench_q4_gemv.nim
	nimcache/bench-q4gemv/bench_q4_gemv $(ARGS)

q4-gemm-test:
	nim c -d:release --hints:off --path:. --path:vendor/bybylang --path:kernelfortest --nimcache:nimcache/test-q4gemm \
	  -o:nimcache/test-q4gemm/test_q4_gemm test/deepseek-inference/test_q4_gemm.nim
	nimcache/test-q4gemm/test_q4_gemm $(ARGS)

formers-test:
	$(FORMERS_N_MAKE) test

formers-fir-test:
	$(FORMERS_N_MAKE) fir-test

formers-smoke:
	$(FORMERS_N_MAKE) smoke

formers-clean:
	$(FORMERS_N_MAKE) clean

# ── mamba-pipeline: runs the whole finetunemamba.sh (existing env variables
# set SKIP_TO_FINETUNE automatically when an adaptive checkpoint exists - see the script) ──
mamba-pipeline:
	@echo "[mamba-pipeline] Running ./test/codestral/finetunemamba.sh (set env variables before make to customise, e.g. SKIP_TO_FINETUNE=1 make mamba-pipeline)"
	./test/codestral/finetunemamba.sh
# ── Compiles every Vulkan shader (.comp -> .spv). Needs glslc (Vulkan SDK / brew install shaderc).
# Usage: make shaders   (add -B to force a rebuild)
VK_KERNEL_DIR := vendor/bybylang/backends/vulkan/kernels
shaders:
	@command -v glslc >/dev/null || { echo "[shaders] glslc not found - brew install shaderc (or install the Vulkan SDK)"; exit 1; }
	@for f in $(VK_KERNEL_DIR)/*.comp; do \
		out=$${f%.comp}.spv; \
		if [ ! -f "$$out" ] || [ "$$f" -nt "$$out" ]; then \
			echo "[shaders] glslc $$f"; glslc --target-env=vulkan1.1 "$$f" -o "$$out" || exit 1; \
		fi; \
	done
	@echo "[shaders] done."
