# Nimformer Framework

[English](readme.md) | [Tiếng Việt](readme.vi.md)

> **formers.n** (`../formers.n/`) là runner dùng ngay của framework: một
> `formers-cli` kiểu llama.cpp tự nhận diện model trong thư mục và chạy DeepSeek/Llama,
> Codestral (Mamba-2, LoRA) hoặc Mamba-3 SISO 187M/1.5B. Build bằng `make formers-cli`;
> cách dùng ở [mục formers.n](#chạy-deepseek-codestral-hoặc-mamba-3-bằng-formersn-formers-cli)
> và [`../formers.n/README.md`](https://github.com/bobbyshop-vui/formers.n/blob/main/README.md). Mới: **FIR**, IR phía model
> (`--fir`) cho phép model tự khai báo micro-kernel; xem [FIR](docs/vi/fir.md).

**Benchmark** (tok/s prefill/decode trên Tesla T4 và Intel Iris Plus 640):
[DeepSeek Coder 6.7B](test/deepseek-inference/benchmark.md) ·
[Codestral Mamba + QLoRA](test/codestral/benchmark.md) ·
[Mamba-3 SISO + LoRA](test/mamba3/benchmark.md) ·
[GPT-2 125M via FIR](models/gpt2-125m/benchmark.md) ·
[TinyLlama](models/tinyllama/benchmark.md)

Nimformer là framework Nim cho inference và training transformer trên GPU
Metal/Vulkan. Tài liệu API, hướng dẫn sử dụng, định dạng file và lập trình
GPU BybyLang nằm trong [`docs/`](docs/vi/README.md).

Bắt đầu ở [mục lục tài liệu](docs/vi/README.md), rồi xem
[Bắt đầu sử dụng](docs/vi/getting-started.md) để có chương trình tối thiểu.

Các hướng dẫn thực hành:

- [Lệnh Make](docs/vi/make-commands.md): target build/run, vị trí binary,
  dữ liệu cần có, `ARGS`, backend và cleanup.
- [Train/chat Spectron với `test_nimformer`](docs/vi/spectron-guide.md): cấu
  hình, JSONL, BPE, checkpoint/resume, loss và ví dụ import Nim.
- [Python từ source đến API](docs/vi/python-guide.md): wrapper/shared library,
  NumPy, lượng tử hóa, NIMQ, micro-VM và xử lý lỗi.
- [BybyLang thực hành](docs/vi/bybylang-guide.md): compiler, DSL/AOT, session,
  micro-kernel và C ABI.
- [formers.n](#chạy-deepseek-codestral-hoặc-mamba-3-bằng-formersn-formers-cli): một
  `formers-cli` kiểu llama.cpp cho DeepSeek/Llama, Codestral (Mamba-2, LoRA)
  và Mamba-3 SISO (một prompt; không chat).

- [FIR (formers IR)](docs/vi/fir.md): file đồ thị model mỏng, khai báo tên micro-kernel,
  kernel backend và kích thước; `--fir` chạy inference resident Mamba-3 qua file này.

Chương trình/dữ liệu theo model nằm trong `test/spectron/`,
`test/codestral/`, `test/mamba3/`, `test/deepseek-inference/`; asset nằm trong `models/` của
mỗi phần. Module micro-kernel FP4 GEMV nằm trong `kernelfortest/`;
runtime chung ở thư mục gốc.


## Python và C ABI

Core framework có shared library với C ABI ổn định (`nimformers_lib.nim`), cung
cấp chọn backend, tensor sở hữu bộ nhớ, kernel toán/neural network,
lượng tử hóa int8/int4/fp8/fp4/CustomFloat, state dict NIMQ, tạo/dispatch
bytecode micro-VM, resident weights, tokenizer và inference Llama.

Backend `cpu` chạy cùng API, session, resident weights và micro-kernel mà
không cần GPU. Nó dùng kernel SSE4/AVX2/AVX-512/NEON chọn lúc chạy, chính
sách SSE cho op nhỏ (tránh hạ xung AVX) và chia block matmul theo L3; xem
[`docs/vi/cpu-backend.md`](docs/vi/cpu-backend.md).

Build và chạy test Python:

```sh
make build-for-python
make python-test
```

```python
import numpy as np
from nimformers import Context

with Context() as ctx:                 # auto -> Metal/Vulkan
    a = np.random.randn(4, 8).astype(np.float32)
    b = np.random.randn(8, 16).astype(np.float32)
    print(ctx.matmul(a, b).shape)
    print(ctx.softmax(a).sum(axis=-1))
```

Package ở `nimformers/`, header C ở `include/nimformers.h`, ví dụ ở
`examples/python/` và `examples/c/`. Tài liệu đầy đủ:
[`docs/vi/python-api.md`](docs/vi/python-api.md).

Compiler BybyLang vendored cũng có thể import cùng ABI:

```sh
make bybylang-test     # test/bybylang_test/*.bybylang
```

Đo GFLOPS matmul FP32 trên CPU, Metal và Vulkan:

```sh
python3 benchmarks/bench_gflops.py --backends cpu,metal,vulkan

# chế độ tile 8096^3 (tránh watchdog iGPU với một dispatch quá lớn)
python3 benchmarks/bench_gflops.py --gpu-8096
```


## Ghi nhận đồng tác giả model AI và lời cảm ơn

Các nhà phát triển model sau được ghi nhận; liên kết GitHub dùng để tham khảo:

- **Mistral AI** ([@mistralai](https://github.com/mistralai)): Devstral, Codestral, Mistral Large
- **RWKV** ([@RWKV](https://github.com/RWKV)): RWKV-3
- **Anthropic** ([@anthropics](https://github.com/anthropics), [@claude](https://github.com/claude)): Claude Sonnet 4.6, Claude Sonnet 5, Claude Sonnet 5.5, Claude Opus 4.6, Claude Opus 5, Claude Opus 5.5, Claude Fable 5
- **Google DeepMind** ([@google-deepmind](https://github.com/google-deepmind)): Gemini 3.8 Flash, Gemini 3.7 Flash
- **Moonshot AI** ([@MoonshotAI](https://github.com/MoonshotAI)): Kimi K3
- **Allen Institute for AI (Ai2)** ([@allenai](https://github.com/allenai)): SERA-8B
- **NVIDIA** ([@nvidia](https://github.com/nvidia)): Nemotron 3 Ultra
- **DeepSeek** ([@deepseek-ai](https://github.com/deepseek-ai)): DeepSeek V4 Pro, DeepSeek V4.1 Flash
- **Meta** ([@facebookresearch](https://github.com/facebookresearch), [@meta-llama](https://github.com/meta-llama)): Muse Spark, Llama 3.2
- **Alibaba / Qwen team** ([@QwenLM](https://github.com/QwenLM)): Qwen-Coder-Next
- **TinyLlama** ([@TinyLlama](https://github.com/TinyLlama)): TinyLlama 1.1B
- **OpenAI** ([@openai](https://github.com/openai)): GPT-6 Luna, GPT-5.6 Luna, GPT-6.1 Sol
- **xAI** ([@xai-org](https://github.com/xai-org)): Grok 4.6, Grok 4.7

Danh sách ghi nhận model AI và nhà phát triển này không thay thế công lao
cá nhân hoặc hàm ý các nhà phát triển bảo chứng cho project.


## Model Hugging Face và inference

Các repository chứa file model dùng bởi target inference:

| Repository | Nội dung | Mã nguồn GitHub | Target Make |
| --- | --- | --- | --- |
| [DeepSeek Coder 6.7B NimQ](https://huggingface.co/bobbydeveloper2014/deepseek-coder-6.7b-nimq) | `model.nimq`, `config.json` và tokenizer | [DeepSeek inference](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/test/deepseek-inference) | `infer-deepseek`, `formers` |
| [Codestral v0.1 7B NimQ](https://huggingface.co/bobbydeveloper2014/codestral-v0.1-7b-nimq) | trọng số base, config và tokenizer Tekken/HF | [Codestral inference](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/test/codestral) | base của `infer-lora`, `formers` |
| [Codestral v0.1 QLoRA LinearAttention](https://huggingface.co/bobbydeveloper2014/codestral-v0.1-nimq-qlora-linearattention) | checkpoint adapter `jamba_parallel_lora.bin`, dùng base Codestral NimQ trên | [Codestral LoRA](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/test/codestral) | adapter của `infer-lora`, `formers` |
| [Mamba-3 SISO 187M NimQ + LoRA](https://huggingface.co/bobbydeveloper2014/mamba-siso-175m-nimq) | trọng số NimQ, config/tokenizer ở root repo và gated LoRA | [Mamba-3](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/test/mamba3) | `infer-lora`, `formers` |
| [Mamba-3 SISO 1.5B NimQ + LoRA](https://huggingface.co/bobbydeveloper2014/mamba-siso-1.5b-nimq) | trọng số NimQ, config/tokenizer ở root repo và gated LoRA | [Mamba-3](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/test/mamba3) | `infer-lora`, `formers` |
| [forge-500m-chat](https://huggingface.co/bobbydeveloper2014/forge-500m-chat) | Trọng số, tokenizer và code model (`models/forge-500m-chat`) | [forge-500m-chat](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/models/forge-500m-chat) | `formers`, `download-fir-models` |
| [forge-500m-chat-fir](https://huggingface.co/bobbydeveloper2014/forge-500m-chat-fir) | `model.fir`, `config.json`, trọng số và tokenizer (`models/forge-500m-chat-fir`) | [forge-500m-chat-fir](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/models/forge-500m-chat-fir) | `formers`, `download-fir-models` |
| [gpt2-125m](https://huggingface.co/bobbydeveloper2014/gpt2-125m) | `model.safetensors`, `model.fir` và tokenizer (`models/gpt2-125m`) | [gpt2-125m](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/models/gpt2-125m) | `formers`, `download-fir-models` |
| [huihui-moe-fir](https://huggingface.co/bobbydeveloper2014/huihui-moe-fir) | `model.fir`, trọng số và tokenizer (`models/huihui-moe-fir`) | [huihui-moe-fir](https://github.com/bobbyshop-vui/nimformers-framework/tree/main/models/huihui-moe-fir) | `formers`, `download-fir-models` |
| [Math-SpectronNexus](https://huggingface.co/bobbydeveloper2014/Math-SpectronNexus) | Checkpoint sequence program `sequence_program.nimq` | [Math SpectronNexus](test/math_spectronnexus/README.md) | `research_sequence`, `explore_sequence`, `download-models` |
| [bybyai-spectron](https://huggingface.co/bobbydeveloper2014/bybyai-spectron) | Checkpoint `test_nimformer` `finetune.nimq` và tokenizer BPE đi kèm | [Trainer Spectron](docs/vi/spectron-guide.md) | `spectron-nexus inference`, `download-models` |

`make download-models` tải toàn bộ các repo trên về đúng các đường dẫn đó, gồm checkpoint SpectronNexus vào `test/math_spectronnexus/models/sequence_program.nimq` và checkpoint/tokenizer `test_nimformer` vào `test/spectron/models/` (`make download-fir-models` chỉ tải nhóm FIR; cần CLI `hf` từ `pip install -U huggingface_hub`).

Để các công cụ Hugging Face tự nhận token từ file môi trường cục bộ đã được Git bỏ qua, nạp file trong shell trước khi dùng `hf` hoặc `huggingface_hub`:

```sh
set -a
source .env.huggingface
set +a
```

### Benchmark inference

Tok/s prefill và decode của từng model trên Colab Tesla T4 (Vulkan) và
MacBook Pro Intel Iris Plus 640 (Metal và Vulkan/MoltenVK), kèm máy test và
lệnh đã chạy:

| Model | Benchmark |
| --- | --- |
| DeepSeek Coder 6.7B (`nim_inference`) | [`test/deepseek-inference/benchmark.md`](test/deepseek-inference/benchmark.md) |
| Codestral Mamba + QLoRA (`infer_lora`) | [`test/codestral/benchmark.md`](test/codestral/benchmark.md) |
| Mamba-3 SISO 187M + LoRA (`test/mamba3/infer_lora_bin`) | [`187M`](test/mamba3/benchmark.md#mamba-3-siso-187m) |
| Mamba-3 SISO 1.5B + LoRA (`test/mamba3/infer_lora_bin`) | [`1.5B`](test/mamba3/benchmark.md#mamba-3-siso-15b) |
| GPT-2 125M qua FIR (`formers-cli`) | [`models/gpt2-125m/benchmark.md`](models/gpt2-125m/benchmark.md) |
| TinyLlama (`formers-cli`) | [`models/tinyllama/benchmark.md`](models/tinyllama/benchmark.md) |


### Mamba-3 SISO: tách riêng 187M và 1.5B

Pipeline Mamba-3 dùng chung binary train/infer cho hai base riêng. Model nhỏ là
**187M**; bộ model local hiện tại không có bản 125M. Cả hai cấu hình dùng base
FP4-KM và gated fusion Mamba-3 + Linear++ (`G`) ở layer cuối.

- **187M:** 12 layer, hidden 768. Thư mục config/tokenizer:
  `test/mamba3/models/mamba3-siso-187m/`; base: `test/mamba3/models/mamba3_siso_187m.nimq`.
  Checkpoint LoRA: `test/mamba3/models/runs/mamba3-siso-187m-gated/lora.bin`; scratch:
  `test/mamba3/models/runs/mamba3-siso-187m-gated/scratch/`. Pattern: 11 block `R` + một `G`.
- **1.5B:** 24 layer, hidden 2048. Thư mục config/tokenizer:
  `test/mamba3/models/mamba3-siso-1.5b/`; base:
  `test/mamba3/models/mamba3_siso_1.5b.nimq`. Checkpoint LoRA:
  `test/mamba3/models/runs/mamba3-siso-1.5b-gated/lora-g1.bin`; scratch:
  `test/mamba3/models/runs/mamba3-siso-1.5b-gated/scratch-g1/`. Pattern: 23 block `R` + một `G`.

Mỗi checkpoint ghi đường dẫn base và topology riêng. Giữ checkpoint và state
resume riêng giữa hai bản. Build binary infer chung rồi chọn checkpoint:

```sh
make -f test/mamba3/Makefile infer

# 187M
BYBY_METAL_JIT_LOG=0 BYBY_MAX_NEW_TOKENS=64 test/mamba3/infer_lora_bin \
  test/mamba3/models/runs/mamba3-siso-187m-gated/lora.bin 'Write a Python palindrome function' 0.7

# 1.5B
BYBY_METAL_JIT_LOG=0 BYBY_MAX_NEW_TOKENS=64 test/mamba3/infer_lora_bin \
  test/mamba3/models/runs/mamba3-siso-1.5b-gated/lora-g1.bin 'Write a Python palindrome function' 0.7
```

Tham số cuối là temperature; giới hạn sinh đặt bằng `BYBY_MAX_NEW_TOKENS`.
Xem [hướng dẫn Mamba-3](test/mamba3/README.md) để tải model và chạy lệnh
finetune/resume riêng. `make infer-lora` / `make finetune-mamba` ở thư mục gốc
chọn pipeline Codestral; các lệnh trên chọn Mamba-3. Benchmark một lần chạy 1.5B trên
Iris Plus 640 (Metal): prefill 18 token trong 1.822 s (9.88 tok/s; setup 0.039 s),
decode 64 token trong 13.084 s (4.89 tok/s; steady 4.90 tok/s), tổng 14.906 s.



Chạy hai model này qua `formers-cli` (Mamba-3 chỉ hỗ trợ một prompt, không có `-cnv`):

```sh
make build-formers

# 187M + gated LoRA
../formers.n/formers-cli --models test/mamba3/models -m test/mamba3/models/mamba3_siso_187m.nimq --config test/mamba3/models/mamba3-siso-187m/config.json --tokenizer test/mamba3/models/mamba3-siso-187m --lora test/mamba3/models/runs/mamba3-siso-187m-gated/lora.bin -p 'Write a Python function to check if a string is a palindrome' -n 64 --temp 0.7 --backend metal

# 1.5B + gated LoRA
../formers.n/formers-cli --models test/mamba3/models -m test/mamba3/models/mamba3_siso_1.5b.nimq --config test/mamba3/models/mamba3-siso-1.5b/config.json --tokenizer test/mamba3/models/mamba3-siso-1.5b --lora test/mamba3/models/runs/mamba3-siso-1.5b-gated/lora-g1.bin -p 'Write a Python function to check if a string is a palindrome' -n 64 --temp 0.7 --backend metal
```

Dùng `--detect-only` cùng `-m`, `--config` và `--tokenizer` của từng model để xem nhánh nhận diện mà không nạp model hoặc sinh text; đổi `--lora FILE` thành `--no-lora` để chạy base không adapter. Bật `--verbose`
để xem thống kê runtime Mamba-3; `BYBY_METAL_JIT_LOG=0` ẩn log Metal JIT.

### Tải model

Các repo Hugging Face ở trên đều công khai. Từ thư mục gốc, chạy lệnh này
để tải trọng số, adapter, config và tokenizer vào các đường dẫn inference và
formers.n sử dụng:

```sh
make download-models
```

Target tự tạo thư mục dưới `test/`, dùng `curl` có retry và resume. Config và
tokenizer của hai model Mamba-3 được đặt ở hai thư mục riêng để không ghi đè
lẫn nhau; sidecar tokenizer LoRA được lưu đúng vị trí mà checkpoint tham chiếu.

| Repository Hugging Face | File tải về |
| --- | --- |
| [DeepSeek Coder 6.7B NimQ](https://huggingface.co/bobbydeveloper2014/deepseek-coder-6.7b-nimq) | `test/deepseek-inference/models/` |
| [Codestral v0.1 7B NimQ](https://huggingface.co/bobbydeveloper2014/codestral-v0.1-7b-nimq) | `test/codestral/models/` và `test/codestral/models/hf/` |
| [Codestral QLoRA LinearAttention](https://huggingface.co/bobbydeveloper2014/codestral-v0.1-nimq-qlora-linearattention) | `test/codestral/models/jamba_parallel_lora.bin` và sidecar tokenizer |
| [Mamba-3 SISO 187M NimQ + LoRA](https://huggingface.co/bobbydeveloper2014/mamba-siso-175m-nimq) | base ở `test/mamba3/models/`; config/tokenizer ở `test/mamba3/models/mamba3-siso-187m/`; adapter ở `test/mamba3/models/runs/mamba3-siso-187m-gated/` |
| [Mamba-3 SISO 1.5B NimQ + LoRA](https://huggingface.co/bobbydeveloper2014/mamba-siso-1.5b-nimq) | base ở `test/mamba3/models/`; config/tokenizer ở `test/mamba3/models/mamba3-siso-1.5b/`; adapter ở `test/mamba3/models/runs/mamba3-siso-1.5b-gated/` |
| [forge-500m-chat](https://huggingface.co/bobbydeveloper2014/forge-500m-chat) | `models/forge-500m-chat/` |
| [forge-500m-chat-fir](https://huggingface.co/bobbydeveloper2014/forge-500m-chat-fir) | `models/forge-500m-chat-fir/` |
| [gpt2-125m](https://huggingface.co/bobbydeveloper2014/gpt2-125m) | `models/gpt2-125m/` |
| [huihui-moe-fir](https://huggingface.co/bobbydeveloper2014/huihui-moe-fir) | `models/huihui-moe-fir/` |
| [Math-SpectronNexus](https://huggingface.co/bobbydeveloper2014/Math-SpectronNexus) | `test/math_spectronnexus/models/sequence_program.nimq` |
| [bybyai-spectron](https://huggingface.co/bobbydeveloper2014/bybyai-spectron) | `test/spectron/models/finetune.nimq` và `test/spectron/models/spectron_bpe_tokenizer.json` |

Bốn model cuối là model FIR. Mỗi repo là cả thư mục (weights, tokenizer, `model.fir`), tải bằng CLI `hf` (`pip install -U huggingface_hub`); `make download-fir-models` chỉ tải riêng nhóm này.

Các asset này công khai nên không cần `HF_TOKEN` hoặc đăng nhập Hugging Face.
Biến môi trường `HF_TOKEN` phía trên chỉ cần cho repo riêng tư/bị giới hạn hoặc
thao tác ghi lên Hugging Face.

Nếu đã có trọng số Codestral nhưng `newHfTokenizer` báo thiếu file, chỉ tải
config/tokenizer:

```sh
make download-codestral-tokenizer
```

Codestral inference đọc trực tiếp `tokenizer.model.v3` hoặc
`tokenizer.model` qua tokenizer Nim thuần trong
`test/codestral/sentencepiece_native.nim`, dùng quy tắc BPE/Unigram,
normalization và byte fallback của model. Không cần gói tokenizer Python
hay thư viện SentencePiece. `make build-infer-lora` dùng
`-d:codestralInference`, loại loader PyTorch/Nimpy khỏi build inference.


### Chạy DeepSeek Coder bằng `nim_inference`

`infer-deepseek` build `test/deepseek-inference/nim_inference.nim`. Đối số
đầu là thư mục model cục bộ chứa config/tokenizer, đối số hai là trọng số
`.nimq`; tiếp theo là backend, prompt, giới hạn token, temperature, top-p
và system prompt.

```sh
make infer-deepseek ARGS='./test/deepseek-inference/models ./test/deepseek-inference/models/model.nimq auto "Write a Python function for Fibonacci." 128 0.7 0.9 "You are an AI programming assistant."'
```

Chọn `metal`, `vulkan` hoặc `auto` khi máy hỗ trợ.

`nim_inference` load config/tokenizer bằng thư viện chuẩn Nim, đọc trực
tiếp vocabulary BPE byte-level, merge, added token và chat template
DeepSeek cục bộ. Không cần Nimpy, Transformers hay gói tokenizer Python.
Build riêng bằng `make build-nim-inference`.

Thêm `--no-progress` để ẩn dòng tok/s trực tiếp. Tốc độ:
[`test/deepseek-inference/benchmark.md`](test/deepseek-inference/benchmark.md).


### Chạy Codestral với adapter QLoRA

File adapter không chứa trọng số base Mamba. `infer_lora` đọc base `.nimq`
và thư mục tokenizer từ sidecar checkpoint. `make download-models` ghi
sidecar tokenizer mặc định. Chạy từ thư mục gốc:

```sh
make infer-lora \
  ARGS='test/codestral/models/jamba_parallel_lora.bin "Write a Python function to check if a string is a palindrome" 0.7 test/codestral/models/hf test/codestral/models/codestral_mamba_only.nimq'
```

Prompt mặc định được bọc trong template instruct Mistral v3:
`Write a Python function to check if a string is a palindrome` được gửi thành
`[INST] Write a Python function to check if a string is a palindrome[/INST]`
(đúng định dạng adapter đã train). Prompt đã bắt đầu bằng `[INST]` được gửi
nguyên văn; `BYBY_RAW_PROMPT=1` tắt việc bọc. Không truyền prompt thì dùng
prompt palindrome này.

`infer-lora` nhận `<checkpoint.bin> <prompt> <temperature> [hfDir]
[nimqPath]`. Metadata binary chọn base `.nimq`; sidecar trỏ thư mục
tokenizer model. Hai đối số cuối cấu hình nhánh base-Mamba fallback.
`infer-mamba` là alias `infer-lora`. Mặc định `auto` tự chọn backend trên
macOS và hệ khác. Theo loại thiết bị, dGPU dùng VRAM device-local, iGPU
dùng host-visible/shared memory. Ghi đè backend bằng
`make infer-lora BYBY_INFER_BACKEND=metal` hoặc `BYBY_INFER_BACKEND=vulkan`.

Tốc độ: [`test/codestral/benchmark.md`](test/codestral/benchmark.md).

#### Flag inference (`infer_lora`)

Mọi flag là biến môi trường, đặt trên dòng `make infer-lora` hoặc trước binary
(`BYBY_INFER_BACKEND=vulkan ./test/codestral/infer_lora_bin ...`). Giá trị đặt
tay luôn thắng mặc định. Chi tiết các nhánh prefill:
[`test/codestral/INFERENCE.md`](test/codestral/INFERENCE.md).

Prompt, sampling và output:

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `BYBY_RAW_PROMPT` | `0` | `1` gửi prompt nguyên văn, không bọc `[INST] ...[/INST]` |
| `BYBY_KEEP_TRAILING_WS` | `0` | `1` giữ khoảng trắng cuối prompt (mặc định bị cắt: nó tạo token `▁` lẻ) |
| `BYBY_MAX_NEW_TOKENS` | `60` | số token sinh |
| `BYBY_TOP_P` | `0.9` | nucleus sampling |
| `BYBY_MIN_P` | `0.05` | min-p sampling |
| `BYBY_REPEAT_PENALTY` | `1.1` | phạt lặp |
| `BYBY_REPEAT_WINDOW` | `64` | số token phạt lặp nhìn lại |
| `BYBY_ALLOW_SPECIAL` | `0` | `1` cho sampler chọn token điều khiển/đặc biệt |
| `BYBY_PROGRESS` | `auto` | `0` tắt dòng tok/s trực tiếp (chỉ bật khi stdout/stderr là TTY) |
| `BYBY_MACOS_HIGH_PRIORITY` | `1` | macOS: chạy thread inference ở QoS user-interactive; `0` giữ QoS kế thừa |

Backend và bộ nhớ:

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `BYBY_INFER_BACKEND` | `auto` | `auto`, `metal`, `vulkan` |
| `BYBY_MODEL_MMAP` | `1` | map `.nimq` thay vì đọc vào RAM (merge in-place cần) |
| `BYBY_MERGE_LORA_TRY_FP4` | `0` | `1` cho merge có guard thử lượng tử lại về 4-bit (chỉ giữ khi sai số delta RMS ≤ 0,1%) |
| `BYBY_MERGE_SCRATCH_MIB` | `64` | scratch GPU của merge in-place (tối đa 64) |
| `BYBY_MEMORY_LIMIT_MB` | `7000` | ngưỡng RSS tiến trình của merge in-place |
| `BYBY_KEEP_ZERO_LORA` | `0` | `1` giữ adapter toàn số 0 (mặc định bỏ: delta đúng bằng 0) |
| `BYBY_APPLY_LMHEAD_LORA` | tắt | `1` áp adapter LoRA lên `lm_head` |
| `BYBY_ONE_DISPATCH` | `0` | `1` chạy decode bằng một mega-kernel thường trú (thử nghiệm Metal) |
| `BYBY_OD_TG` | `16` | số threadgroup của kernel one-dispatch (phải cùng thường trú) |
| `BYBY_MVM_MAX_SCRATCH_MB` | tự động | Metal: giới hạn một buffer scratch micro-VM |
| `BYBY_VM_GROUPS` | `1` | `0` upload/đọc từng nhóm micro-VM riêng (nhánh cũ) |
| `BYBY_RMS_TG` | `256` | kích thước threadgroup của kernel RMSNorm |
| `BYBY_METAL_JIT_ARCHIVE` | `~/Library/Caches/nimformers/metal-jit.binarchive` | binary archive pipeline Metal |
| `BYBY_VULKAN_DEVICE` | GPU tốt nhất (dGPU, NVIDIA trước) | chỉ số thiết bị Vulkan |
| `BYBY_VULKAN_DEVICE_LOCAL` | `auto` | trọng số trong VRAM trên dGPU (`auto`/`1`), `0` để host-visible; iGPU luôn dùng bộ nhớ chung |
| `BYBY_VULKAN_SCRATCH` | `auto` | buffer scratch: `auto` (VRAM trên dGPU), `device`, `host` |
| `BYBY_VULKAN_MMAP_IMPORT` | `1` | iGPU: import trọng số đã mmap không copy (`VK_EXT_external_memory_host`) |
| `BYBY_VULKAN_POOL_MB` | `2048` | giới hạn buffer Vulkan trong pool |
| `BYBY_VULKAN_TENSOR_CORES` | `1` | `0` tắt `KHR_cooperative_matrix` (tensor core FP16/FP8) |
| `BYBY_VULKAN_SPLIT_K` | `auto` | số lát split-K của GEMM tensor core (`1` = tắt) |
| `BYBY_VULKAN_MAX_TG` | max của thiết bị (≤1024) | giới hạn kích thước workgroup Vulkan |
| `BYBY_VULKAN_JIT_DIR` | thư mục tạm | thư mục cache SPIR-V (trỏ vào nơi lưu lâu dài) |
| `BYBY_VULKAN_DISPATCH_CACHE` | `1` | `0` biên dịch lại shader mỗi dispatch (chẩn đoán) |
| `BYBY_VULKAN_STRICT` | `0` | `1` báo lỗi khi offset buffer vượt phạm vi thay vì kẹp lại |

Prefill:

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `BYBY_PREFILL_RESIDENT` | `1` | prefill thường trú trên GPU (mọi layer trên GPU, state chuyển GPU sang GPU) |
| `BYBY_PREFILL_PARALLEL` | `1` | `0` tắt prefill song song theo chuỗi (từng token một) |
| `BYBY_PREFILL_PAR_MIN_T` | `2` (resident), `32` | prompt ngắn nhất đi prefill song song |
| `BYBY_PREFILL_BATCH_SIZE` | `128` | số token prompt mỗi chunk prefill (`2..128`) |
| `BYBY_PREFILL_LAYERS_PER_COMMIT` | `8` Vulkan, `4` Metal | số layer mỗi command buffer |
| `BYBY_SSD` | `auto` | scan Mamba2 bằng pass SSD/FLA theo chunk: tensor core, không có thì tile FP32; `scalar` bỏ tensor core, `0` dùng kernel scan (Vulkan) |
| `BYBY_SSD_CHUNK` | `64` | độ dài chunk SSD (lũy thừa 2, 16..256) |
| `BYBY_SSD_MIN_T` | `0` | prompt ngắn hơn giá trị này dùng scan thay vì SSD |
| `BYBY_SSD_STATE_MB` | `1024` | giới hạn scratch state các chunk SSD; chunk tăng gấp đôi đến khi vừa |
| `BYBY_PREFILL_SCAN` | `auto` | nhánh scan khi tắt SSD: `auto` (đo rồi chọn), `serial`, `parallel`, `lanes`, `coalesced` |
| `BYBY_PREFILL_SCAN_LANES` | `1` | `0` bỏ lane scan dùng thanh ghi khỏi ứng viên của `auto` |
| `BYBY_PREFILL_SCAN_AUTOTUNE_MAX_MIB` | `512` | arena thử lớn nhất mà autotune scan cấp phát |
| `BYBY_MAMBA_SCAN_PARALLEL` | `1` Metal, `0` Vulkan | scan song song ở nhánh không thường trú |
| `BYBY_LP_SCAN_SERIAL` | tắt | `1` ép scan Linear++ tuần tự |
| `BYBY_PREFILL_LP_LANES` | `1` | `0` tắt lane scan Linear++ |
| `BYBY_PREFILL_GEMM` | `auto` | `auto`, `m8` (tile FP4 đóng gói), `mps` (FP32 giải nén + MPS, Apple Silicon) |
| `BYBY_PREFILL_MPS` | `1` | `0` không bao giờ xét MPS |
| `BYBY_PREFILL_FP4_KERNEL` | `auto` | `m4` ép tile FP4 4 hàng |
| `BYBY_PREFILL_2COL` | `1` | `0` chọn tile FP4 một cột |
| `BYBY_PREFILL_TAIL4` | `1` | `0` đệm các hàng cuối lên 8 thay vì tile đuôi 4 hàng |
| `BYBY_PREFILL_UNROLL` | `2` | `1` nạp một word trọng số mỗi vòng trong tile FP4 |
| `BYBY_FP4_PAD_M` | `1` | `0` tắt đệm số hàng lẻ lên tile FP4 |
| `BYBY_PREFILL_FP4_TILED`, `BYBY_PREFILL_FP32_TILED` | `1` | `0` bỏ GEMM tensor core dạng tile (được kiểm parity trước) |
| `BYBY_PREFILL_PREWARM_PACKED` | `0` | `1` biên dịch sẵn cả tile FP4 đóng gói khi dùng tensor core |
| `BYBY_PREFILL_SPARSE` | `1` | `0` tắt prefill sparse trong hybrid block |
| `BYBY_PREFILL_KEEP_SCRATCH` | `0` | `1` giữ arena prefill sau prefill (thử nghiệm throughput) |
| `BYBY_SCAN_NCHUNK` | `16` | số command buffer chia scan backward (tránh watchdog) |

Decode và tuning:

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `BYBY_GEMV_TG` | `auto` | độ rộng threadgroup GEMV (`auto` = đã tune, `max` hoặc một số) |
| `BYBY_GEMV_VARIANT` | `auto` | `0` 2 hàng, `1` nạp 32-bit, `2` 4 hàng mỗi threadgroup |
| `BYBY_GPU_AUTOTUNE` | `1` | `0` bỏ tune kernel FP4 (khởi động lạnh nhanh hơn) |
| `BYBY_NORM_PRESET` | theo checkpoint | preset gated-RMSNorm (mặc định `rms-fin-gn`) |
| `BYBY_NORM_AUTO` | `1` | `0` bỏ qua preset do norm sweep gợi ý |
| `BYBY_MAMBA_NORM_GROUPS` | `n_groups` của model | số nhóm gated-RMSNorm (`1` = kiểu cũ full width) |

Chẩn đoán (chậm hơn, không phải nhánh nhanh):

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `BYBY_PREFILL_PROFILE` | `1` | thời gian từng giai đoạn prefill |
| `BYBY_PREFILL_DIAG` | `0` | `1` commit sau mỗi giai đoạn prefill (thời gian GPU thật mỗi giai đoạn), `2`/`3` chi tiết hơn |
| `BYBY_DECODE_PROFILE` | `0` | thời gian decode mỗi token |
| `BYBY_DECODE_SPLIT` | `0` | chia mỗi token thành nhiều command buffer để đo từng phần |
| `BYBY_DEBUG_SAMPLING` | `0` | log trạng thái sampler; `BYBY_DEBUG_SAMPLING_ALL=1` mọi bước, `BYBY_DEBUG_SAMPLING_STEPS` (5) N bước đầu |
| `BYBY_DEBUG_TOP5` | `0` | log top-5 logit |
| `BYBY_TRACE_TOKENS` | `0` | trace N token sinh đầu tiên |
| `BYBY_TRACE_BLOCKS` | `0` | trace activation từng block |
| `BYBY_DUMP_LOGITS` | tắt | đường dẫn file để dump logit |
| `BYBY_G_DIAGNOSTICS` | `0` | thống kê các block G (gated) |
| `BYBY_OD_CHECK`, `BYBY_OD_VERBOSE` | `0` | kiểm lỗi và log của one-dispatch |
| `BYBY_LPCHECK` | `0` | so kernel bước Linear++ với công thức đóng |
| `BYBY_NORM_SWEEP` | `0` | chia đôi tìm preset norm (`BYBY_NORM_SWEEP_LIST`, `BYBY_NORM_SWEEP_TOKENS` = 12) |
| `BYBY_INFER_VERBOSE` | tắt | thêm log inference |
| `BYBY_LORA_VERBOSE` | `0` | log adapter thiếu trên GPU |
| `BYBY_JIT_DUMP_SOURCE` | `0` | in mã nguồn kernel sinh ra |
| `BYBY_VULKAN_JIT_VERBOSE` | `0` | log mỗi lần biên dịch shader Vulkan |
| `BYBY_VULKAN_SPLIT_K_VERBOSE` | `0` | log lựa chọn split-K |


### Chạy DeepSeek, Codestral hoặc Mamba-3 bằng formers.n (`formers-cli`)

formers.n (`../formers.n/`) là CLI kiểu llama.cpp viết bằng BybyLang trên các
block của nimformers. Chỉ cần trỏ vào thư mục model: nó nhận diện kiến trúc từ
`config.json` và header `.nimq`, rồi chạy đúng nhánh với một binary và một bộ flag:

| Nhận diện | Nhánh | Thư mục ví dụ |
| --- | --- | --- |
| Họ Llama (`LlamaForCausalLM`, DeepSeek Coder) | block transformer của `nim_inference` | `test/deepseek-inference/models` |
| Mamba-2 (Codestral Mamba) | nhánh base-Mamba của `infer_lora` | thư mục không có LoRA `.bin` |
| Mamba-2 + LoRA / Linear++ | nhánh checkpoint của `infer_lora` | `test/codestral/models` |
| Mamba-3 SISO 187M / 1.5B, một prompt | runner Mamba-3 dùng chung runtime GPU resident | `test/mamba3/models` |

#### Build

```sh
make formers-cli
```

Target này build compiler BybyLang trong `vendor/bybylang` khi cần, biên dịch AOT
`../formers.n/src/formers_cli.bybylang` sang Nim và ghi ra
`../formers.n/formers-cli`, đồng thời biên dịch lifter Nim thành
`../formers.n/firlift/firlift`. `make build-formers` là cùng target.
`make firlift` chỉ build lại lifter. Runner dùng backend Metal và Vulkan
của framework.

#### Chạy nhanh

Tải model trước (`make download-models`), rồi từ thư mục gốc:

```sh
# Codestral + QLoRA, chat nhiều lượt
../formers.n/formers-cli --models test/codestral/models -cnv -n 256

# DeepSeek Coder, một prompt
../formers.n/formers-cli --models test/deepseek-inference/models \
  -p "Write a Python function for Fibonacci." -n 128

# Chỉ in kết quả nhận diện, không nạp trọng số
../formers.n/formers-cli --models test/codestral/models --detect-only
```

Hoặc qua make (`make formers` tự build trước):

```sh
make formers                                              # chat với test/codestral/models
make formers FORMERS_MODELS=test/deepseek-inference/models
make formers ARGS='--models test/codestral/models -p "Write quicksort in Python." -n 200'
```

#### `--models` cần có gì

| File | Cách tìm | Ghi đè |
| --- | --- | --- |
| trọng số | `.nimq` duy nhất; nếu nhiều thì lấy file ghi trong metadata `nimqPath` của LoRA, không thì `model.nimq` | `-m FILE` |
| config | `config.json` trong thư mục hoặc thư mục con (Codestral để trong `hf/`) | `--config FILE` |
| tokenizer | thư mục có `tokenizer.json` hoặc `tokenizer.model` | `--tokenizer DIR` |
| LoRA (Mamba-2) | `.bin` duy nhất có header `NIMBIN1`/`NIMBIN4`; nhiều file là lỗi | `--lora FILE`, `--no-lora` |

`--detect-only` in các file, kiến trúc, nhánh chạy, kích thước model, và lý do nếu
model không được hỗ trợ (ví dụ Mamba-1 hoặc `model_type` lạ).

#### Một prompt và chat

- Không có `-cnv`: `-p TEXT` (hoặc `-f FILE`) được bọc trong chat template của model và
  sinh một lần; `--system TEXT` đặt system prompt, `--raw-prompt` gửi nguyên văn.
- `-cnv` (hoặc `-i`) mở chat với Llama/Mamba-2: ngữ cảnh (KV cache với Llama, recurrent state với Mamba-2)
  được giữ giữa các lượt, `-n` giới hạn mỗi câu trả lời, `-p` thành system prompt. Gõ
  `/exit` (hoặc `/quit`, `/bye`) để thoát, kết thúc dòng bằng `\` để viết tiếp dòng sau,
  Ctrl+C dừng câu trả lời, Ctrl+C ở dấu nhắc thì thoát.
- `-c N` đặt kích thước context cho chat Llama (mặc định 1024 token).
- Trong chat, mỗi câu trả lời kết thúc bằng tok/s của `prompt eval` và `eval`; một prompt
  Llama đơn kết thúc bằng khối `Speed stats` (prefill, decode, total).

Trước prompt đầu tiên, warmup biên dịch pipeline GPU và in `ready: warmup ...`;
`--no-warmup` bỏ qua, khi đó câu trả lời đầu chịu thời gian biên dịch. Với Mamba-2,
prompt ngắn hơn 129 token chạy bằng kernel decode đã warm; prompt dài hơn đưa các chunk
đủ 128 token (`BYBY_PREFILL_BATCH_SIZE`) qua prefill song song. Trên dGPU Vulkan có tensor
core (dòng thiết bị trong `--verbose` có `prefill=tensor-cores-only`), phần còn lại của
prompt cũng prefill theo chunk 16 token, các lượt chat sau cũng prefill (tiếp tục
recurrent state), và warmup biên dịch sẵn kernel 16 token; mọi GEMM prefill khi đó chạy
trên tensor core, không bao giờ trên kernel scalar. `BYBY_VULKAN_TENSOR_CORES=tune` cho
kernel scalar cạnh tranh lại, `0` tắt tensor core.

Prompt Llama/DeepSeek prefill mọi layer trên GPU trong một chuỗi dispatch (RMSNorm, QKV,
RoPE, ghi KV cache, **flash attention**, oProj, FFN) và chỉ đọc về hàng cuối. Flash
attention đưa các key trong cache qua bộ nhớ on-chip với softmax online và đọc thẳng KV
cache, nên các lượt chat sau cũng prefill thay vì decode từng token. Nó chạy trên tensor
core Vulkan khi GPU có (KHR_cooperative_matrix, với lazy rescale output của
FlashAttention-4), nếu không thì chạy kernel scalar FP32 trên Vulkan và Metal; `--verbose`
in `[prefill] flash attention (coop|scalar)`. Mỗi kernel được so với kết quả tham chiếu
lúc nạp model và bị bỏ qua nếu sai. `BYBY_FLASH_ATTENTION=scalar` bỏ kernel tensor core,
`BYBY_FLASH_PREFILL=0` quay về prefill cũ, `make flash-attention-test` kiểm tra kernel trên
Metal và Vulkan.

Trên Metal, GEMM prefill (M >= 8) chạy kernel Q4 dạng tile (tile output 64 x 128 mỗi
threadgroup, trọng số giải nén một lần cho 64 hàng, tile thanh ghi FP32 8 x 8), nhanh khoảng
5 lần kernel batched cũ trên Intel Iris; `BYBY_METAL_Q4_GEMM=0` quay về kernel cũ, `make
q4-gemm-test` kiểm tra và đo nó. Trên Mac Intel/AMD và Vulkan, việc prefill và decode được
chia thành command buffer khoảng `BYBY_PREFILL_CB_MS` (mặc định 300) theo tốc độ đo được,
để watchdog GPU của macOS không giết command buffer dài; Apple Silicon giữ nguyên command
buffer.

#### Merge LoRA

LoRA của Mamba-2 được merge vào trọng số FP4-KM nằm sẵn trên GPU lúc khởi động
(`infer_lora.mergeResidentLoraIfEnabled`, giống `make infer-lora`). Kernel decode khi đó
bỏ phần adapter A/B, và output khớp với checkpoint đã merge. Merge thêm một lượt xử lý
lúc khởi động.

- Merge là bắt buộc, không có chế độ adapter tách rời. Inference ép `BYBY_MODEL_MMAP=1`
  và `BYBY_ONE_DISPATCH=0`; ngân sách bộ nhớ thấp (`BYBY_MEMORY_LIMIT_MB`) chỉ in cảnh
  báo; merge lỗi hoặc còn adapter chưa merge thì dừng chạy.

#### Log

formers-cli mặc định im lặng. Log của loader, LoRA, JIT, Metal và tune kernel đi vào
`/dev/null`; chỉ hiện dòng loading, `ready`, text sinh ra, thống kê và lỗi.
`-v`/`--verbose` hiện mọi dòng log và cần bật để xem thống kê runtime Mamba-3. Đặt
`BYBY_METAL_JIT_LOG=0` để ẩn log Metal JIT khi verbose. Lỗi ở chế độ im lặng in thông báo
và gợi ý chạy lại với `--verbose`.

#### Flag chính

| Flag | Ý nghĩa | Mặc định |
| --- | --- | --- |
| `-n, --n-predict N` | số token sinh (mỗi câu trả lời khi chat) | 128 |
| `--temp T` | temperature, `0` = greedy | 0.7 |
| `--top-p P` | nucleus sampling, `1` = tắt | 0.9 |
| `--min-p P` | min-p, `0` = tắt | 0.05 |
| `--repeat-penalty R`, `--repeat-last-n N` | phạt lặp và cửa sổ của nó | 1.0 (tắt), 64 |
| `-s, --seed N` | seed sampling | ngẫu nhiên |
| `--backend NAME` | `auto`, `metal`, `vulkan`, `cuda` (= `vulkan`) | `auto` |
| `-ngl N` | số layer trên GPU; mọi layer chạy trên GPU, giá trị nhỏ hơn bị từ chối | tất cả |
| `--no-progress` | không hiện tok/s trên tiêu đề cửa sổ terminal | |

`formers-cli --help` liệt kê mọi flag. Mã thoát: 0 ok, 1 lỗi khi chạy, 2 sai option,
3 model không hỗ trợ.

#### Target make

| Target | Làm gì |
| --- | --- |
| `make formers-cli` / `make build-formers` | build `../formers.n/formers-cli` và `../formers.n/firlift/firlift` |
| `make firlift` | build `../formers.n/firlift/firlift` |
| `make formers` | build rồi chat với `FORMERS_MODELS` (mặc định `test/codestral/models`); `ARGS='...'` thay toàn bộ đối số |
| `make formers-test` | test nhận diện kiến trúc, không nạp model, không cần GPU |
| `make formers-smoke` | tạo một Llama ngẫu nhiên tí hon và chạy end to end trên GPU |
| `make formers-clean` | xoá build và binary của formers.n (`make clean` cũng xoá) |

Chi tiết hơn (cấu trúc mã nguồn, luật nhận diện, phần chưa làm):
[`../formers.n/README.md`](https://github.com/bobbyshop-vui/formers.n/blob/main/README.md).


### Train Spectron bằng `test/spectron/test_nimformer.nim`

Spectron hỗ trợ MoE với khoảng 30 triệu tham số mỗi expert và corpus 5,461 tỷ
token BPE, gồm Python nguyên văn, JSONL Python có cấu trúc và hội thoại distill
có lượt gọi tool. Chạy `make download` rồi `make prepare-spectron-scale-data`
để tải và đóng gói corpus. Notebook
[`spectron_moe_colab_t4.ipynb`](notebooks/spectron_moe_colab_t4.ipynb) train
trên Colab T4 bằng Tensor Core, upload checkpoint mỗi 20 bước.
[Hướng dẫn train Spectron MoE](docs/vi/spectron-guide.md#train-moe-với-corpus-đóng-gói-mở-rộng)

Trainer hỗ trợ corpus `uint16` gồm một tỷ token Python tự sinh và một tỷ
token tiếng Anh. Xem cách tạo corpus, khởi tạo từ trọng số đã công bố và
train tiếp với trạng thái Adam.
[Hướng dẫn train Spectron với corpus đóng gói](docs/vi/spectron-guide.md#train-với-bộ-dữ-liệu-đã-đóng-gói)

`make spectron-nexus training` biên dịch trainer và tự resume
`test/spectron/models/finetune.nimq`. Chế độ `--raw-demo` đọc
Dolly và sáu JSONL Python/Nim dưới `test/spectron/`, train hoặc nạp BPE byte-level,
train model và lưu checkpoint/tokenizer dưới `test/spectron/models/`.
Mỗi file code được quét, giữ tối đa 4.000 mẫu hợp lệ bằng reservoir
sampling để dùng cả sáu nguồn mà không load toàn bộ khoảng 1,3 GB vào RAM.
Phần train BPE lấy văn bản từ mỗi nguồn. Sửa `CFG_*` đầu source để đổi
đường dẫn, giới hạn mẫu, kích thước model, step, batch, sequence length
hoặc learning rate.


#### Tải dataset code Python và Nim

Năm shard Python nằm ở
[bobbydeveloper2014/python-code](https://huggingface.co/datasets/bobbydeveloper2014/python-code),
dataset Nim/Python ở
[bobbydeveloper2014/mega-nim-python-code](https://huggingface.co/datasets/bobbydeveloper2014/mega-nim-python-code).
Từ thư mục gốc, tải cả sáu file vào `test/spectron/`:

```sh
make download-datasets
```

Target tạo thư mục nếu cần và dùng `curl` retry/resume. Mỗi shard Python
khoảng 250 MB; trainer chỉ giữ mẫu nên không cần load toàn dataset vào RAM.

```sh
make spectron-nexus training
```

Chế độ demo train 6.000 bước với batch 32 và sequence length 128. Nếu
chưa có tokenizer, trainer ghi `test/spectron/models/spectron_bpe_tokenizer.json`.
Trainer lưu
`test/spectron/models/finetune.nimq` mỗi năm step và resume nếu checkpoint
đã có. File lưu trọng số và step. Moment Adam khởi tạo lại khi resume.
Lệnh Make mặc định dùng Metal trên macOS và Vulkan trên các hệ thống khác.

Để check, compile và chạy `test_nimformer` với Vulkan:

```sh
make spectron-nexus training backend=vulkan
```

Target dùng `-d:backend=vulkan`, rồi chạy trainer Spectron với dataset và cấu
hình train hiện tại. Cần Vulkan loader và driver (MoltenVK trên macOS).
Xem trước lệnh bằng `make -n spectron-nexus training backend=vulkan`.


### Chạy checkpoint Spectron đã train

`make spectron-nexus inference` biên dịch chương trình chat. Mặc định chat
dùng confidence-guided parallel block generation với checkpoint
`test/spectron/models/finetune.nimq` và tokenizer
`test/spectron/data/scale5b/tokenizer.json`.

```sh
make spectron-nexus inference ARGS='--max-tokens=512'
```

Nhập prompt ở `>>>` và dùng `exit` hoặc `quit` để thoát.
[Hướng dẫn inference Spectron](docs/vi/spectron-guide.md#build-chạy-và-chat-với-corpus-demo)
