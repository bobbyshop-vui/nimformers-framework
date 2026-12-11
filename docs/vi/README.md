
# Tài liệu Nimformer Framework

[English](../en/README.md) | [Tiếng Việt](README.md)

Thư mục chứa tài liệu sử dụng API công khai Nimformer. Chọn trang theo
module import; `nimformers.nim` là facade chung cho model cơ bản, tensor,
lượng tử hóa, backend, session và micro-VM.


## Bắt đầu sử dụng

- [Lệnh Make](make-commands.md): mọi target, build/run, vị trí binary,
  backend, đối số và asset.
- [Hướng dẫn Spectron](spectron-guide.md): `test_nimformer`, cấu hình,
  dữ liệu, tokenizer, checkpoint và loss.
- [Hướng dẫn Python](python-guide.md): cài source và ví dụ API đầy đủ.
- [Hướng dẫn BybyLang](bybylang-guide.md): compiler, DSL/AOT, session,
  micro-kernel và C ABI.
- [Bắt đầu sử dụng](getting-started.md): yêu cầu cài/build, import,
  chọn backend và chương trình nhỏ.
- [Package Nimble](nimble-package.md): cài thư viện Nim native, build shared runtime,
  gọi từ Nim hoặc BybyLang.
- [Python và C ABI](python-api.md): binding ctypes/NumPy, header C,
  lượng tử hóa, state dict NIMQ, micro-VM, tokenizer và sinh Llama.
- [Thực thi phân tán trên một máy](distributed.md): process group, chia shard,
  chạy micro-VM portable và batch prompt model độc lập.
- [API backend](backend-api.md): khởi tạo backend và phép GPU `be*`.
- [Backend CPU](cpu-backend.md): dispatch ISA SIMD (SSE4/AVX2/AVX-512/NEON),
  chính sách AVX offset, chia block matmul theo L3, session CPU và micro-VM.
- [API tensor](tensor-ops-api.md): view, shape, giảm chiều, so sánh, scan, dropout.
- [API model cơ bản](base-model-api.md): tensor, layer, transformer block,
  forward/backward và APF Adam.
- [Hook API Nim](forward-hooks.md): hook Tensor/model, sửa args/kết quả typed của API
  Nim/BybyLang, thay micro-kernel đã sinh, kèm plugin module và target test mẫu.
- [API model Jamba lai](jamba-model-api.md): model Mamba/attention hỗn hợp,
  batch forward, train và checkpoint.
- [API inference LLaMA](llama-inference-api.md): RoPE, RMSNorm, GQA,
  KV cache, load trọng số, sinh token và tokenizer HF.
- [API LoRA](lora-api.md): adapter, gắn/merge, chuẩn bị GPU và sinh token.
- [Fine-tune và resume LoRA](finetune-lora-api.md): batch stream,
  optimizer trên đĩa và phục hồi checkpoint.
- [API training](training-api.md): thành phần training, dataset,
  optimizer/checkpoint và entry point CLI.
- [Math SpectronNexus](math-spectronnexus.md): các tool toán rời rạc chính xác,
  khám phá dãy, lập kế hoạch tính số hạng xa, cấu hình MCP và giới hạn nghiên cứu.


## Định dạng dữ liệu và độ chính xác

- [CustomFloat và APF](customfloat-apf.md): mã hóa số thực tùy chỉnh,
  chọn độ chính xác thích nghi.
- [Lượng tử hóa và `.nimq`](quantization-nimq.md): các kind, encode/decode,
  state dict và xuất `.nimq`.
- [Checkpoint và binary](checkpoint-formats.md): `.bin`, `.qlora.bin`,
  `.nimq` và tiến độ từng layer có thể resume.
- [API tokenizer](tokenizer-api.md): load tokenizer HF, encode/decode, chat template.


## Lập trình GPU

- [API session GPU](gpu-session-api.md): encode nhiều phép/session,
  buffer resident và vòng đời.
- [API micro-VM/JIT](microkernel-api.md): instruction bytecode, lower,
  cache JIT và giới hạn kernel persistent.
- [Trace API](trace-api.md): `nf.trace` cho Python, Nim, BybyLang và C: ghi một lần chạy thành trace FIR rồi lift thành `model.fir`.
- [nfgraph2torch](nfgraph2torch.md): chuyển module torch thành FIR / `model.fir` (replay ATen cộng micro-kernel).
- [FIR (formers IR)](fir.md): file đồ thị phía model khai báo micro-kernel, kernel backend và kích thước; cờ `--fir` / `--fir-check` của formers.n.
- [FIR Codestral trên Vulkan](fir.md#codestral-trên-vulkan) hướng dẫn ghi trong RAM, dùng lại checkpoint và adapter gốc, và đối chiếu token ID với native.
- [Test tích hợp BybyLang](../../test/bybylang_test/README.md): import
  `nimformers_lib`, kiểm tra C ABI và native DSL `gpu ...`.
- [Tham khảo API test BybyLang](bybylang-tests.md): cách chạy và mở rộng
  hai test `.bybylang`, giải thích từng lệnh DSL và lời gọi C ABI.
- [API BybyLang GPU/DSL](bybylang-api.md): hàm backend, cú pháp DSL,
  session, import và micro-kernel native.
- [Tham khảo ngôn ngữ BybyLang](bybylang-language.md): bản tài liệu
  song ngữ cục bộ của README vendored, gồm cú pháp và mô phỏng phần cứng.
- [Codestral ít RAM](codestral-low-memory.md): mmap model/adapter,
  merge có giới hạn, workgroup và Vulkan Tensor Cores.
- [Autotune Q4 Vulkan](vulkan-q4-autotune.md): API tuning và biến điều khiển Q4 matmul.
- [Flag runtime](runtime-flags.md): mọi biến môi trường của đường Vulkan native,
  FIR graph và lift, kèm giá trị mặc định.


## Tra cứu theo module

- `nimformers.nim`: [bắt đầu](getting-started.md), [backend](backend-api.md),
  [tensor](tensor-ops-api.md), [model](base-model-api.md),
  [lượng tử hóa](quantization-nimq.md), [micro-VM](microkernel-api.md).
- `backend.nim`: [backend](backend-api.md), [session GPU](gpu-session-api.md),
  [backend CPU](cpu-backend.md).
- `tensor_ops.nim`: [API tensor](tensor-ops-api.md).
- `trace.nim`: [Trace API](trace-api.md).
- `../formers.n/`: [runner và API module](https://github.com/bobbyshop-vui/formers.n/blob/main/README.md),
  [định dạng FIR](../../models/FIR.md), [lifter cho trace core](../en/fir-script-lift.md).
- `nimformer.nim`: [API model cơ bản](base-model-api.md).
- `test/deepseek-inference/nim_inference.nim`:
  [inference LLaMA](llama-inference-api.md), [tokenizer](tokenizer-api.md).
- `test/codestral/jamba_hybrid.nim`: [Jamba lai](jamba-model-api.md).
- `quant.nim` / `customfloat.nim`: [lượng tử hóa](quantization-nimq.md),
  [CustomFloat/APF](customfloat-apf.md).
- `test/codestral/lora.nim` / `test/codestral/infer_lora.nim`: [LoRA](lora-api.md).
- `test/codestral/finetune_lora.nim`: [fine-tune và resume](finetune-lora-api.md).
- `test/spectron/test_nimformer.nim` / `test/spectron/test_inferencespectron.nim`:
  [API training](training-api.md).
- `test/bybylang_test/*.bybylang`:
  [tham khảo API test BybyLang](bybylang-tests.md).
- `test/codestral/rawbin.nim` / `test/codestral/qlorabin.nim` /
  `test/codestral/checkpoint.nim`: [định dạng checkpoint](checkpoint-formats.md).
- `vendor/bybylang/`: [DSL](bybylang-api.md), [ngôn ngữ](bybylang-language.md),
  [session](gpu-session-api.md), [micro-VM/JIT](microkernel-api.md).
- `nimformers_lib.nim` / `nimformers/` / `include/nimformers.h`: [Python và C ABI](python-api.md).
- `nimformers.distributed`: [thực thi phân tán trên một máy](distributed.md).

Chữ ký hàm trong docs thuộc module công khai và facade export. Kernel nội
bộ và helper chỉ dùng test/benchmark không phải API ứng dụng ổn định.
Khi API ghi experimental hoặc phụ thuộc backend, source là căn cứ cuối cùng.


## Duy trì hai ngôn ngữ

File `docs/en/name.md` là bản tiếng Anh; `docs/vi/name.md` là bản tiếng Việt đầy đủ.
Giữ đường dẫn tiếng Anh hiện tại để bảo toàn liên kết đã có. Mỗi trang có
liên kết chuyển ngôn ngữ; liên kết trong bản Việt dẫn tới bản Việt khi có.

Khi đổi API, lệnh hoặc ví dụ, cập nhật cả hai bản trong cùng thay đổi.
Giữ chữ ký hàm và code block giống nhau; dịch phần giải thích thay vì đổi
identifier/lệnh. Dùng anchor Markdown tự sinh theo heading của từng ngôn ngữ;
không thêm raw HTML anchor để mô phỏng heading của bản còn lại. README và API
tham chiếu cũng theo quy ước này.

`vendor/bybylang` là Git submodule. Bản song ngữ của tài liệu ngôn ngữ đặt
ở `docs/en/bybylang-language*.md` và `docs/vi/bybylang-language*.md` để được theo dõi trong repo framework; README
upstream trong submodule vẫn là tài liệu nguồn.
