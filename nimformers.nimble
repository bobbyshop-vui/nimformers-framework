# Nim package facade and dynamic C ABI bindings.
version       = "2.1.0"
author        = "Nimformers contributors"
description   = "Nim inference, tensor kernels, and BybyLang runtime"
license       = "MIT"
srcDir        = "."
requires "nim >= 2.0.0"

# Keep the package allowlisted: tests, model weights, checkpoints, and build
# caches are excluded. The target-built C ABI library and worker are added by
# the before-install hook below.
installFiles = @[
  "LICENSE", "nimformers.nim", "nimformers_shared.nim",
  "bindings/nimformers_shared.nim",
  "docs/forward-hooks.md", "docs/forward-hooks.vi.md",
  "nimformers_lib.nim", "include/nimformers.h",
  "examples/nim/native_process_group.nim", "examples/nim/shared_library.nim",
  "examples/nim/custom_forward_hooks.nim", "examples/bybylang/shared_library.bybylang",
  "examples/nim/plugins/token_hook_plugin.nim",
  "nimformer.nim", "backend.nim", "customfloat.nim", "quant.nim",
  "tensor_ops.nim", "trace.nim", "mapped_weights.nim", "fp4_gemv_gpu.nim",
  "fp4_gemv_vm.nim", "mamba2_vm_kernels.nim", "mamba2_full_vm.nim",
  "prefill_profile.nim",
  "session_vm.nim", "session_vm_dispatch.nim", "jit_vm.nim",
  "parallel/vm.nim", "parallel/formers_batch.nim", "parallel/worker.nim",
  "mamba2_ssm_gpu.nim",
  "kernelfortest/fp4_gemv_gpu.nim", "kernelfortest/fp4_gemv_vm.nim",
  "test/codestral/prefill_profile.nim", "test/codestral/mamba2_vm_kernels.nim",
  "test/codestral/mamba2_full_vm.nim", "test/codestral/sentencepiece_native.nim",
  "test/deepseek-inference/nim_inference.nim",
  "test/deepseek-inference/native_hf_tokenizer.nim",
  "test/deepseek-inference/tokenizer_chat_template.nim",
  "test/deepseek-inference/tokenizer_regex.nim",
  "test/deepseek-inference/tokenizer_unicode.nim",
  "vendor/bybylang/bybylang.nim", "vendor/bybylang/diag.nim",
  "vendor/bybylang/distributed.nim", "vendor/bybylang/gpubackend.nim",
  "vendor/bybylang/mapped_file.nim", "vendor/bybylang/micro_kernel.nim",
  "vendor/bybylang/probe.nim", "vendor/bybylang/probe_data.nim",
  "vendor/bybylang/probe_weights.nim",
  # Modules that downstream packages (formers.n) import by name. They are
  # found through the package root plus its test/codestral, test/mamba3,
  # test/deepseek-inference, test/spectron, kernelfortest and vendor/bybylang
  # directories, which the consumer adds with --path.
  "gpu_layers.nim", "test/codestral/hf_tokenizer.nim",
  "test/codestral/hybrid_block_kernel.nim", "test/codestral/infer_lora.nim",
  "test/codestral/inplace_lora_merge.nim", "test/codestral/jamba_hybrid.nim",
  "test/codestral/linear_plus_infer.nim",
  "test/codestral/load_codestral_into_jamba.nim", "test/codestral/lora.nim",
  "test/codestral/mamba2_fused_step.nim", "test/codestral/mamba2_real.nim",
  "test/codestral/merge_gpu.nim", "test/codestral/od_core.nim",
  "test/codestral/onedispatch.nim", "test/codestral/prefill_gpu.nim",
  "test/codestral/prefill_inference_kernels.nim",
  "test/codestral/pytorch_bin_loader.nim",
  "test/codestral/quantize_lora_bin_4bit.nim", "test/codestral/rawbin.nim",
  "test/codestral/sharded_hf_loader.nim", "test/mamba3/infer_lora.nim",
  "test/mamba3/m3_block_kernel.nim", "test/mamba3/m3_config.nim",
  "test/mamba3/m3_diagnostics.nim", "test/mamba3/m3_formers_infer.nim",
  "test/mamba3/m3_gpu_runtime.nim", "test/mamba3/m3_hybrid.nim",
  "test/mamba3/m3_inference_kernels.nim",
  "test/mamba3/m3_inplace_lora_merge.nim", "test/mamba3/m3_loader.nim",
  "test/mamba3/m3_lora.nim", "test/mamba3/m3_merge_gpu.nim",
  "test/mamba3/m3_onedispatch.nim", "test/mamba3/m3_tokenizer.nim",
  "test/mamba3/m3_training_kernels.nim", "test/mamba3/mamba3_real.nim",
  "test/spectron/eos_training.nim", "test/spectron/lan_training.nim",
  "test/spectron/packed_corpus.nim", "test/spectron/packed_training.nim",
  "test/spectron/spectron_inference.nim", "test/spectron/spectron_moe.nim",
  "test/spectron/test_nimformer.nim",
  "vendor/bybylang/backends/cpu/cpu_backend.nim",
  "vendor/bybylang/backends/cpu/cpu_jit.nim",
  "vendor/bybylang/backends/metal/metal_backend.nim",
  "vendor/bybylang/backends/vulkan/q4_autotune.nim",
  "vendor/bybylang/backends/vulkan/vulkan_caps.nim",
  "vendor/bybylang/backends/vulkan/vulkan_driver.nim",
  "vendor/bybylang/distributed_lan.nim",
  "vendor/bybylang/micro_kernel/jit_vm.nim",
  "vendor/bybylang/micro_kernel/session_vm.nim",
  "vendor/bybylang/micro_kernel/session_vm_dispatch.nim",
  "vendor/bybylang/micro_kernel/slot_layout.nim",
  "vendor/bybylang/micro_kernel/tile_gemm.nim", "vm_interp.nim",
  # Objective-C shims and headers that those modules compile or embed.
  "test/codestral/inplace_weight_io.m", "test/codestral/merge_gpu_common.h",
  "test/codestral/merge_gpu_metal.m", "test/mamba3/m3_inplace_weight_io.m",
  "test/mamba3/m3_merge_gpu_metal.m", "test/mamba3/merge_gpu_common.h",
  # Small model definitions used as FIR fixtures by formers.n tests.
  "models/gpt2-125m/model.fir", "models/gpt2-125m/config.json",
  "models/mamba3-1.5b/model.fir", "models/mamba3-1.5b/config.json",
  "models/forge-500m-chat-fir/model.fir",
  "models/forge-500m-chat-fir/config.json", "models/huihui-moe-fir/model.fir",
  "models/huihui-moe-fir/config.json", "models/FIR.md",
]
installDirs = @[
  "vendor/bybylang/backends", "vendor/bybylang/micro_kernel"
]

const nimFlags = "-d:release --hints:off --mm:arc --opt:speed --path:. " &
  "--path:test/codestral --path:test/deepseek-inference --path:kernelfortest"
const sharedLibrary = when defined(windows): "nimformers.dll"
  elif defined(macosx): "libnimformers.dylib"
  else: "libnimformers.so"
const workerExecutable = when defined(windows): "nimformers-worker.exe"
  else: "nimformers-worker"
const sharedLibraryPath = "lib/" & sharedLibrary
const workerExecutablePath = "lib/" & workerExecutable

installFiles.add(sharedLibraryPath)
installFiles.add(workerExecutablePath)

proc prepareBybyLang() =
  ## Check out the exact BybyLang revision pinned by this framework commit.
  ## Git clones made by Nimble do not initialize submodules automatically.
  exec "git submodule update --init --recursive vendor/bybylang"

task buildShared, "Build the Nimformers shared library and worker executable":
  prepareBybyLang()
  when defined(windows):
    exec "if not exist lib mkdir lib"
  else:
    exec "mkdir -p lib"
  exec "nim c " & nimFlags & " --app:lib --nimcache:nimcache/c-api -o:" &
    sharedLibraryPath & " nimformers_lib.nim"
  exec "nim c " & nimFlags & " --nimcache:nimcache/shared-worker -o:" &
    workerExecutablePath & " parallel/worker.nim"

before build:
  buildSharedTask()

before install:
  buildSharedTask()
