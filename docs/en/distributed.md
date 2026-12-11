# Device-parallel execution

[English](distributed.md) | [Tiếng Việt](../vi/distributed.md)

The BybyLang native scheduler assigns work to child processes on one host.
Nim and `.bybylang` programs can import it through `nimformers`. The Python
package calls the same scheduler through the shared library. The scheduler
can run one child per available device at a time on macOS and Linux.
[LAN groups](#work-across-machines-on-a-lan) run synchronous rounds with
workers on other machines of the same network.

## Source layout

- `parallel/` contains the Nim batch scheduler, VM sharding API, and worker.
- `vendor/bybylang/distributed.nim` contains device selection and process scheduling.
- `vendor/bybylang/distributed_lan.nim` contains LAN groups; `distributed.nim` exports them.
- `bindings/nimformers_shared.nim` contains the Nim dynamic C ABI binding.
- `nimformers/distributed.py` exposes the shared scheduler to Python.
- `../formers.n/` contains the `formers-cli` integration.

## Pick devices and split the work

Use `cpu`, `vulkan[:ordinal]`, or `metal[:ordinal]`. GPU names without an
ordinal select device 0. Ordinals are backend-specific. Use one entry for
each physical device you intend to use.

```nim
import nimformers

let group = initProcessGroup(["cpu", "vulkan:0"], [1.0, 8.0])
echo group.partition(90)  # @[10, 80]
```

In a BybyLang script, import the same Nim module.

```bybylang
import nim "nimformers"

group = nimformers.initProcessGroup(@["cpu", "vulkan:0"], @[1.0, 8.0])
print nimformers.partition(group, 90)
```

The native `runCommands` API assigns
independent commands to contiguous slices of the input and returns their
stdout and stderr in order. Use `runShards` to build one native command per
nonempty slice. The scheduler sets each child's device environment before
the child initializes its backend.

Configured ratios stay fixed. A call can override them and can set a ratio
to zero to leave a device idle. Automatic mode starts at 8:1 GPU to CPU and
adjusts subsequent calls using per-workload measurements on the group. It
caps the CPU weight at half the smallest GPU weight. `partition` previews
counts using explicit, configured or initial weights. Rounding can leave
some devices idle for short batches.

## Run a micro-kernel batch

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

`make build-shared` or `nimble buildShared` builds `nimformers-worker` and
the shared library. Put the worker on PATH, next to the executable or in
the current directory. Set `NIMFORMERS_WORKER` or pass `workerPath` to pick
a specific binary.

The VM sees a separate contiguous buffer on each device. Indices start at
zero within each slice, so use independent items or threadgroups. When
`tgSize > 0`, the number of items must be divisible by
`tgSize / gcd(tgSize, threadsPerItem)`. This preserves explicit threadgroup
boundaries. With `tgSize = 0`, choose programs that are independent of
the backend's threadgroup geometry.

Python exposes the same launch through `group.vm_run(program, memory,
threads_per_item=None, tg_floats=0, tg_size=0, ratios=None)`. The first
axis is the item axis. `threads_per_item` defaults to the number of float32
elements in one item. The method returns a new array in the original order.
Use `init_process_group(devices, ratios=None)` from `nimformers.distributed`.

## Run independent FIR prompts

For Nim or BybyLang, call `runFormersBatch` with a group, the `formers-cli`
executable, CLI model arguments, and prompts. Python's
`formers.Model.generate_batch(..., group=group)` and `generate_ids_batch`
use that same native entry point. See the [formers.n Python API](https://github.com/bobbyshop-vui/formers.n/blob/main/README.md#python-api).

In Nim, `runFormersBatch` returns each prompt's stdout in input order.
`runFormersBatchDetailed` returns `ParallelResult` values with both `stdout`
and `stderr`, also in input order, so a CLI or application can display
per-worker logs and throughput when needed.

The scheduler runs the full inference for each prompt on one device and
returns results in prompt order. Include `--fir model.fir` and the model's
config, weights, and tokenizer options for a FIR graph. Each participating
device needs memory for the model and must support its kernels. Codestral
resident FIR currently needs Vulkan. This path distributes independent
prompts and independent VM data across devices on one machine.

### Submit a batch with `formers-cli`

Repeat `-p` or `-f` to send multiple prompts through the native scheduler:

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

The CLI prints each worker's prompt count and returns outputs in input order.
For token comparison, run each prompt directly with `--backend cpu` or
`--backend metal`, using the same model and generation settings. Each worker
loads the complete model; this API distributes independent prompt batches.

## Work across machines on a LAN

A LAN group runs synchronous rounds on several machines of one IP network,
such as Wi-Fi, Ethernet or a Thunderbolt Bridge between two Macs. The
coordinator listens on a TCP port. Each worker joins it with a share of the
work, such as its batch rows. In each round the coordinator posts one payload
to every worker, does its own share, then gathers the replies.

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

Each worker runs `serveLan` with the coordinator's address, which the
coordinator prints when it starts listening:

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

- `listenLan(endpoint, app, localShare, timeoutMs, build, logger)` takes
  `PORT`, `:PORT` or `HOST:PORT`. Without a host every interface listens, and
  port 0 picks a free port. `lanAddress` returns the `HOST:PORT` workers use.
  Workers must run the same `app`. A worker whose `build` string differs joins
  with a warning.
- `admitWorkers(setup, wait)` admits the workers waiting to join and sends each
  the payload `setup` returns. Call it between rounds; with `wait > 0` it blocks
  until that many workers are in the group. `workers`, `shares` (the
  coordinator's share first) and `totalShare` describe the group.
- `postWork` sends one payload to a worker, and `gatherReplies` returns one
  reply per posted payload in `workers` order. A reply is `lanResult`,
  `lanRejected` when the worker's handler raised `LanTaskRejected` (the worker
  stays), or `lanLost` when the worker failed, left or made no progress for
  `timeoutMs` (it is dropped and the group continues). `workerSeconds` is the
  worker's handler time and `seconds` the time from the post to the reply.
- `dropWorker(member, reason, refuse)` removes a worker; a refused worker exits.
  `closeLan(finished = true)` ends the group and the workers exit. With
  `finished = false` they wait and join a coordinator that restarts on the
  same endpoint.
- `interleaveShares(shares)` returns the owner of each row. Every owner gets
  exactly its share, spread evenly through the rows, so leading rows of one
  kind split in proportion.
- `LanWriter` and `LanReader` encode little-endian numbers (`put`, `take`), text
  and arrays (`putArray`, `takeArray`, `takeArrayInto`, `skipArray`).
  `addArrayInto` adds a scaled float32 array, for example to average gradients.
  `mark` and `rewind` reread a payload, and `finish` raises if bytes are left.
  A short or malformed payload raises `LanError`.
- `serveLan(endpoint, app, share, setup, work, backend, build, reconnectMs,
  logger)` joins `HOST` or `HOST:PORT` and serves until the coordinator
  finishes. While the coordinator is unreachable or restarting, the worker
  tries again every `reconnectMs`. It raises `LanRefused` when the join is
  refused.

Messages are framed TCP without encryption or authentication, so run groups
on a trusted network. TCP keep-alive drops a machine that stops answering
after about 50 seconds. Spectron packed training uses a LAN group to train
one model on several Macs; see the
[Spectron guide](spectron-guide.md#train-on-several-machines-over-the-lan).

`vendor/bybylang/tests/t_distributed_lan.nim` checks a group on loopback with
child processes as workers:

```sh
nim c -r -d:release --hints:off -o:/tmp/t_distributed_lan vendor/bybylang/tests/t_distributed_lan.nim
```
