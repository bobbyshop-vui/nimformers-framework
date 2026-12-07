# Thực thi song song trên nhiều thiết bị

[English](distributed.md) | [Tiếng Việt](distributed.vi.md)

Bộ điều phối native của BybyLang giao công việc cho các tiến trình con trên
cùng một máy. Nim và `.bybylang` gọi trực tiếp qua `nimformers`. Python gọi
cùng bộ điều phối qua shared library. Trên macOS và Linux, mỗi thiết bị đang
làm việc có một tiến trình riêng tại một thời điểm.
[LAN group](#chạy-trên-nhiều-máy-qua-mạng-lan) chạy các vòng đồng bộ với
worker trên các máy khác trong cùng mạng.

## Cấu trúc mã nguồn

- `parallel/` chứa API Nim để chia batch, chia VM và chạy worker.
- `vendor/bybylang/distributed.nim` chọn thiết bị và điều phối process.
- `vendor/bybylang/distributed_lan.nim` chứa LAN group; `distributed.nim` export lại module này.
- `bindings/nimformers_shared.nim` chứa binding Nim cho C ABI động.
- `nimformers/distributed.py` cung cấp API scheduler cho Python.
- `../formers.n/` chứa phần tích hợp vào `formers-cli`.

## Chọn thiết bị và tỷ lệ chia

Dùng `cpu`, `vulkan[:ordinal]` hoặc `metal[:ordinal]`. Tên GPU thiếu ordinal
sẽ chọn thiết bị 0 theo thứ tự của backend đó. Chọn một mục cho mỗi thiết bị
vật lý bạn muốn sử dụng.

```nim
import nimformers

let group = initProcessGroup(["cpu", "vulkan:0"], [1.0, 8.0])
echo group.partition(90)  # @[10, 80]
```

Script BybyLang import cùng module Nim.

```bybylang
import nim "nimformers"

group = nimformers.initProcessGroup(@["cpu", "vulkan:0"], @[1.0, 8.0])
print nimformers.partition(group, 90)
```

`runCommands` chia các lệnh độc lập thành các
lát liền nhau và trả stdout, stderr theo thứ tự. `runShards` tạo một lệnh
native cho mỗi lát có dữ liệu. Bộ điều phối gán thiết bị qua biến môi trường
trước khi tiến trình con khởi tạo backend.

Tỷ lệ cấu hình được giữ cố định. Mỗi lần gọi có thể đặt tỷ lệ riêng và đặt 0
để thiết bị đó chờ. Chế độ tự động khởi đầu với GPU:CPU là 8:1 rồi điều chỉnh
qua các lần chạy theo thời gian đo được cho từng workload trong group. Trọng
số CPU tối đa bằng một nửa trọng số GPU nhỏ nhất. `partition` xem trước số
item theo tỷ lệ chỉ định, đã cấu hình hoặc mặc định ban đầu. Với batch ngắn,
sau khi làm tròn có thể có thiết bị không nhận item.

## Chạy batch micro-kernel

```nim
import nimformers

let group = initProcessGroup(["cpu"])
var prog: VmProgram
prog.emitLoadF32(1, 0, 0)
prog.emitAdd(1, 1, 1)
prog.emitStoreF32(1, 0, 0)
prog.emitHalt()
let output = runVmParallel(group, prog.words, @[1'f32, 2, 3, 4],
                           itemSize = 1, threadsPerItem = 1, tgSize = 1)
echo output  # @[2.0, 4.0, 6.0, 8.0]
```

`make build-shared` hoặc `nimble buildShared` build `nimformers-worker`
và shared library. Đặt worker trên PATH, cạnh executable hoặc trong thư mục
hiện tại. Dùng `NIMFORMERS_WORKER` hoặc `workerPath` để chọn đường dẫn cụ thể.

VM nhận một buffer riêng trên từng thiết bị và chỉ số trong mỗi lát bắt đầu
từ 0. Hãy dùng các item hoặc threadgroup độc lập. Với `tgSize > 0`, số item
phải chia hết cho `tgSize / gcd(tgSize, threadsPerItem)` để giữ nguyên ranh
giới threadgroup. Với `tgSize = 0`, dùng chương trình không phụ thuộc vào
cách backend chọn threadgroup.

Python dùng `init_process_group(devices, ratios=None)` từ
`nimformers.distributed`. `group.vm_run(program, memory, threads_per_item=None,
tg_floats=0, tg_size=0, ratios=None)` chia theo trục đầu tiên và trả mảng mới
theo thứ tự ban đầu. Mặc định số thread mỗi item bằng số phần tử float32
trong item đó.

## Chạy batch prompt FIR độc lập

Nim và BybyLang gọi `runFormersBatch` với group, executable `formers-cli`,
tham số model của CLI và các prompt. `formers.Model.generate_batch(...,
group=group)` và `generate_ids_batch` trong Python gọi cùng API native.
[Python API của formers.n](https://github.com/bobbyshop-vui/formers.n/blob/main/README.md#python-api)

Trong Nim, `runFormersBatch` trả stdout của từng prompt theo thứ tự đầu vào.
`runFormersBatchDetailed` trả `ParallelResult` gồm cả `stdout` và `stderr`
theo cùng thứ tự, để CLI hoặc ứng dụng có thể hiện log/throughput của từng
worker khi cần.

Mỗi prompt chạy trọn vẹn trên một thiết bị, sau đó kết quả được trả theo thứ
tự đầu vào. Với graph FIR, truyền `--fir model.fir` cùng các tùy chọn config,
weights và tokenizer của model. Thiết bị nhận prompt cần đủ bộ nhớ chứa model
và hỗ trợ kernel của graph. Codestral FIR resident hiện cần Vulkan. Cơ chế
này phân phối các prompt hoặc dữ liệu VM độc lập trên cùng một máy.

### Chạy batch trực tiếp từ `formers-cli`

Lặp `-p` hoặc `-f` để đưa nhiều prompt vào scheduler native:

```sh
../formers.n/formers-cli --models test/mamba3/models \
  -m test/mamba3/models/mamba3_siso_187m.nimq \
  --config test/mamba3/models/mamba3-siso-187m/config.json \
  --tokenizer test/mamba3/models/mamba3-siso-187m --no-lora \
  --distributed cpu,metal:0 --distributed-ratios 1,1 \
  -p 'Write one sentence about the ocean.' \
  -p 'Explain why the sky appears blue.' \
  -n 24 --temp 0 --repeat-penalty 1.0 --no-progress
```

CLI in số prompt được gán cho mỗi worker và in kết quả theo thứ tự đầu vào.
Để đối chiếu token, chạy từng prompt trực tiếp với `--backend cpu` hoặc
`--backend metal` cùng model và tham số sinh giống hệt. Mỗi worker vẫn nạp
toàn model; API này phân phối batch prompt độc lập.

## Chạy trên nhiều máy qua mạng LAN

LAN group chạy các vòng đồng bộ trên nhiều máy trong cùng một mạng IP, như
Wi-Fi, Ethernet hoặc Thunderbolt Bridge giữa hai máy Mac. Coordinator lắng
nghe một cổng TCP. Mỗi worker kết nối vào với một phần việc của mình, chẳng
hạn số hàng batch. Trong mỗi vòng, coordinator gửi một payload cho từng
worker, tự làm phần của mình, rồi gom các câu trả lời.

```nim
import nimformers

let group = listenLan("29517", "sum-demo/1", localShare = 1)
let setup = proc(member: LanMember): string =
  var w: LanWriter
  w.put(2'f32)  # this worker's scale
  w.data
discard group.admitWorkers(setup, wait = 1)  # blocks until one worker has joined
for member in group.workers:
  var w: LanWriter
  w.putArray([1'f32, 2, 3])
  discard group.postWork(member.id, w.data)
var total = [6'f32]  # the coordinator's own share
for reply in group.gatherReplies():
  if reply.status == lanResult:
    var r = initLanReader(reply.payload)
    r.addArrayInto(total, scale = 1)
    r.finish()
echo total  # [18.0]
group.closeLan(finished = true)
```

Mỗi worker chạy `serveLan` với địa chỉ coordinator, địa chỉ này được
coordinator in ra khi bắt đầu lắng nghe:

```nim
import nimformers

var scale = 1'f32
let setup = proc(member: int; payload: string) =
  var r = initLanReader(payload)
  scale = r.take(float32)
  r.finish()
let work = proc(payload: string): string =
  var r = initLanReader(payload)
  var sum = 0'f32
  for value in r.takeArray(float32, limit = 1024): sum += value
  r.finish()
  var w: LanWriter
  w.putArray([sum * scale])
  w.data
serveLan("192.168.1.20:29517", "sum-demo/1", share = 1, setup, work)
```

- `listenLan(endpoint, app, localShare, timeoutMs, build, logger)` nhận
  `PORT`, `:PORT` hoặc `HOST:PORT`. Không có host thì mọi interface đều lắng
  nghe, và cổng 0 tự chọn một cổng trống. `lanAddress` trả `HOST:PORT` mà
  worker dùng. Worker phải chạy cùng `app`. Worker có chuỗi `build` khác vẫn
  được nhận, kèm một cảnh báo.
- `admitWorkers(setup, wait)` nhận các worker đang chờ vào và gửi cho mỗi
  worker payload mà `setup` trả về. Gọi giữa các vòng; với `wait > 0`, hàm chờ
  tới khi group có đủ số worker đó. `workers`, `shares` (phần của coordinator
  đứng đầu) và `totalShare` mô tả group.
- `postWork` gửi một payload cho một worker, `gatherReplies` trả một câu trả
  lời cho mỗi payload đã gửi theo thứ tự `workers`. Câu trả lời là
  `lanResult`, `lanRejected` khi handler của worker raise `LanTaskRejected`
  (worker vẫn ở lại), hoặc `lanLost` khi worker lỗi, rời đi hay không có tiến
  triển trong `timeoutMs` (worker bị bỏ và group chạy tiếp). `workerSeconds`
  là thời gian handler của worker, `seconds` là thời gian từ lúc gửi tới lúc
  nhận đủ câu trả lời.
- `dropWorker(member, reason, refuse)` bỏ một worker; worker bị từ chối sẽ
  thoát. `closeLan(finished = true)` kết thúc group và các worker thoát. Với
  `finished = false`, worker chờ và vào lại coordinator chạy lại trên cùng
  endpoint.
- `interleaveShares(shares)` trả chủ của từng hàng. Mỗi chủ nhận đúng phần của
  mình, rải đều qua các hàng, nên các hàng đầu cùng loại được chia theo tỷ lệ.
- `LanWriter` và `LanReader` mã hoá số little-endian (`put`, `take`), chuỗi
  và mảng (`putArray`, `takeArray`, `takeArrayInto`, `skipArray`).
  `addArrayInto` cộng một mảng float32 đã nhân hệ số, ví dụ để lấy trung bình
  gradient. `mark` và `rewind` đọc lại payload, còn `finish` raise nếu còn
  byte thừa. Payload thiếu hoặc sai định dạng raise `LanError`.
- `serveLan(endpoint, app, share, setup, work, backend, build, reconnectMs,
  logger)` kết nối tới `HOST` hoặc `HOST:PORT` và phục vụ tới khi coordinator
  xong. Khi coordinator chưa truy cập được hoặc đang chạy lại, worker thử lại
  sau mỗi `reconnectMs`. Hàm raise `LanRefused` khi bị từ chối.

Message đi qua TCP theo khung, không mã hoá và không xác thực, nên chỉ chạy
group trong mạng tin cậy. TCP keep-alive bỏ một máy không còn trả lời sau
khoảng 50 giây. Train packed của Spectron dùng LAN group để train một model
trên nhiều máy Mac; xem
[hướng dẫn Spectron](spectron-guide.vi.md#train-trên-nhiều-máy-qua-lan).

`vendor/bybylang/tests/t_distributed_lan.nim` kiểm tra một group qua loopback,
với worker là các tiến trình con:

```sh
nim c -r -d:release --hints:off -o:/tmp/t_distributed_lan vendor/bybylang/tests/t_distributed_lan.nim
```
