
# Train Spectron with `test_nimformer`

[English](spectron-guide.md) | [Tiếng Việt](../vi/spectron-guide.md)

`test/spectron/test_nimformer.nim` is both an importable model/training
module and a training program when compiled as the main module. It uses
embeddings, Spectron blocks combining Linear++ attention with Mamba2SSD,
a final LayerNorm, then a vocabulary projection. It has its own model and tokenizer.

## Train the MoE on the expanded packed corpus

`test/spectron/data/scale5b/` contains 4.5 billion English tokens and a base
500 million code tokens for CodeParrot, distillation, and syntax exercises.
The English sources are
[English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Most of
the code allocation is raw Python from permissively licensed repositories in
[CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean).
One million tokens cover exercises such as filling in missing parentheses.

The builder serializes every conversation in
`test/spectron/claude_distill_dataset.jsonl` as compact JSONL. The next-token
objective covers every message, including assistant `tool_calls`, function
names and argument strings, call IDs, tool results, and error flags. The
manifest reports how many conversations, calls, and results were included.

The packed corpus also includes the structured Python/code examples from
`nim_python_code_dataset_mega.jsonl` and `python_code_dataset_1.jsonl` through
`python_code_dataset_5.jsonl`. The builder serializes their topic or context,
language, note or explanation, and code into `python-code-jsonl.bin`, stored
alongside the existing shards. This adds their measured token count on top of
the original 5 billion tokens. The current shard contains 461,119,807 tokens,
for 5,461,119,807 total training tokens; the exact total is recorded in
`test/spectron/data/scale5b/manifest.json`. Run `make prepare-spectron-scale-data`
to add the shard to an existing corpus. The existing packed shards are reused.

The existing 756-ID BPE vocabulary uses 10 bits per ID in a little-endian
`uint8` stream. The original training shards occupy 6.25 GB; the Python JSONL
shard adds 576,399,759 bytes. There is an extra 1.25 MB for 500,000 validation
tokens per domain. The trainer maps the shards and samples them by token count
in the manifest.

The original packed corpus is published in
[bobbydeveloper2014/bybyai-spectron](https://huggingface.co/bobbydeveloper2014/bybyai-spectron/tree/main/data/scale5b)
under `data/scale5b/`. Install it into `test/spectron/data/scale5b/` from the
repository root with Python 3.11 or later and `curl`:

```sh
make download
```

`make download` runs `download-spectron-scale-data` and the other dataset
downloads. To fetch only the packed corpus, run
`make download-spectron-scale-data`. It downloads the selected Hub revision
(`main` by default), preserving the `data/scale5b/` directory under
`test/spectron/`, then checks that the manifest, Python JSONL token shard, and
its token receipt are present. This target does not independently verify each
shard's SHA-256. Use `make prepare-spectron-scale-data` to rebuild the packed
corpus from the local sources; existing shards are reused.

In the published distill shard, email addresses, user and host names, local
path identifiers, and credential patterns are masked. Every conversation,
tool call, and tool result is retained.

To rebuild from the sources, install PyArrow as well. Use `--distill=PATH` to
select a different conversation file, `--sources=DIR` to choose where
downloads are cached, and `--redact-distill` to apply the same masking as
the published shard.

```sh
python3 -m pip install pyarrow
make prepare-spectron-scale-data
```

The default MoE shares four Spectron blocks with a hidden size of 512 and
eight heads. A router selects one expert per token. Each expert contains four
feed-forward layers and **29,985,344 parameters**, in addition to shared
weights. An auxiliary loss balances routing and `expert_tokens` reports the
number of tokens routed to each expert.

```sh
make spectron-nexus training backend=metal ARGS='--from-scratch --checkpoint=test/spectron/models/moe/finetune.nimq --dataset=test/spectron/data/scale5b --moe-experts=2 --batch=16 --seq=128 --steps=6000'
```

This command creates a separate checkpoint at `test/spectron/models/moe/finetune.nimq`.
To resume it, keep `--checkpoint` and omit `--from-scratch`. Choose a batch
that fits in memory. Each step samples `batch × seq` prediction positions.

`--steps=6000` sets the final optimizer step. A resume from step 5,000 runs
1,000 updates. The trainer exits when the checkpoint is already at or above
the requested step. The log reports `step`, `epoch`, and cumulative tokens.
An epoch counts 5,461,119,807
successful prediction positions. The checkpoint stores the router, each
expert, and Adam moments with per-expert update counts. Run with
`--steps=0 --moe-experts=3` on the same checkpoint to grow it to three
experts and save immediately.

`--steps=0 --merge-experts=PATH` appends experts from a packed MoE checkpoint
with the same BPE, hidden size, expert width, and expert depth. It imports
the expert weights and initializes the new router rows. Use a donor trained
from the same backbone and continue training to adapt routing.

To turn a trained dense checkpoint into MoE without training, start a new
checkpoint from its weights with `--steps=0`. The MoE
`test/spectron/models/finetune.nimq` was made this way from the dense
step-2900 weights, which are kept as `hrm-eos/finetunedense.nimq`:

```sh
./test/spectron/test_nimformer --dataset=test/spectron/data/scale5b \
  --init-checkpoint=test/spectron/models/hrm-eos/finetunedense.nimq \
  --init-tokenizer=test/spectron/data/scale5b/tokenizer.json \
  --moe-experts=2 --lr=3.2e-4 --steps=0 \
  --checkpoint=test/spectron/models/finetune.nimq
```

Every block's trained feed-forward becomes `--moe-experts` experts that
start as copies of it (sparse upcycling), and each block gets a router that
sends each token to one expert. The selected expert's output is added with
weight 1, so the MoE model gives the outputs of the dense weights until
training makes the experts differ. Training updates each router through the
selected expert's gate and the same balance loss as the default MoE. The
checkpoint keeps the HRM layout and the EOS ID; the step count and Adam
state start again from zero. On resume, `--moe-experts` must match the
experts per block. For the step-2900 `hrm-eos` checkpoint, with 2 experts of
33,088 parameters in each of its 2 blocks, `block_decode` and chat produce
the same tokens from both files, and resuming the MoE file with `--steps=0`
writes the same bytes.

### Tensor Cores and checkpoint uploads

On NVIDIA GPUs, build with Vulkan and pass `--tensor-cores=require`. Linear
layer GEMMs in the forward and backward passes then run through
`VK_KHR_cooperative_matrix` with FP16 inputs and FP32 accumulation. Weights
and Adam state remain FP32. Before training, the trainer checks a 64×64 GEMM
against the exact result. It stops with an error when the driver offers no
cooperative matrices, rather than falling back to FP32. Each `[tensor-core]`
log line counts the GEMMs that ran on Tensor Cores and the small GEMMs that
used FP32.

```sh
make shaders
make build-spectron-trainer SPECTRON_TRAIN_BACKEND=vulkan
./test/spectron/test_nimformer --checkpoint=test/spectron/models/moe/finetune.nimq --dataset=test/spectron/data/scale5b --moe-experts=2 \
  --batch=64 --seq=128 --steps=6000 --tensor-cores=require
```

Hugging Face mode uploads every saved checkpoint with the `hf` CLI while
training continues. `--hf-repo=REPO --hf-path=PATH` names the model repo and
the path inside it. When a newer save arrives during an upload, it goes next
and older pending saves are skipped. Before exiting, the trainer waits for the
last upload. The write token is read from `--hf-token-file` (default
`~/.env_spectron_token_huggingface`). When the file is missing, the trainer
asks for the token with hidden input and saves it there with mode 600. The
token is passed only to the `hf upload` process.

```sh
pip install -U huggingface_hub
hf download bobbydeveloper2014/bybyai-spectron moe/finetune.nimq --local-dir test/spectron/models
./test/spectron/test_nimformer --checkpoint=test/spectron/models/moe/finetune.nimq --dataset=test/spectron/data/scale5b --moe-experts=2 \
  --batch=64 --steps=6000 --tensor-cores=require --checkpoint-every=20 \
  --hf-repo=bobbydeveloper2014/bybyai-spectron --hf-path=moe/finetune.nimq
```

`--checkpoint-hook=PATH` also runs an executable after every save with the
checkpoint path and step.

### Train on Colab T4

[`notebooks/spectron_moe_colab_t4.ipynb`](../../notebooks/spectron_moe_colab_t4.ipynb)
installs Nim and the NVIDIA Vulkan driver files, downloads the corpus and the
latest `moe/finetune.nimq`, and builds the Vulkan trainer. It then runs three
training steps at each batch size from 16 upward. It measures tok/s after the
first step and keeps the fastest batch that fits on the T4 and in Colab's
memory. Training uses `--tensor-cores=require` and the HRM core
(`HRM_CYCLES = 2`, `HRM_L_STEPS = 2`, `HRM_SEGMENTS = 2` in the settings
cell), and saves and uploads every 20 steps. The batch probe runs with the
same HRM settings. After a disconnect, run the notebook again to continue from the
last uploaded checkpoint and Adam state. The settings cell mounts Google
Drive and keeps the write token in `MyDrive/.env_spectron_token_huggingface`;
it asks for the token once when the file is missing. The training cell runs
the trainer in Hugging Face mode with that file as `--hf-token-file`.

### HRM core

The trainer can run the Spectron blocks as a Hierarchical Reasoning Model
([HRM, arXiv:2506.21734](https://arxiv.org/abs/2506.21734)). The first
`--hrm-l-layers` blocks form the fast low-level module L, and the remaining
blocks form the slow high-level module H. In each high-level cycle, L updates
its state `--hrm-l-steps` times from `zL + zH + x`, where `x` is the
normalized token embedding. H then updates once from `zH + zL`. A LayerNorm
follows each module, and the H state feeds the MoE and the LM head.

HRM is on by default for a new model, including one started with
`--init-checkpoint`. The HRM flags in this command only restate the defaults:

```sh
./test/spectron/test_nimformer --checkpoint=test/spectron/models/moe/finetune.nimq --dataset=test/spectron/data/scale5b --moe-experts=2 \
  --batch=64 --seq=128 --steps=6000 --tensor-cores=require \
  --hrm-cycles=2 --hrm-l-steps=2 --hrm-segments=2
```

- `--hrm-cycles` sets the high-level cycles per segment (default 2).
  `--hrm-cycles=0` starts a new model without HRM.
- `--hrm-l-steps` sets the low-level steps per cycle (default 2).
- `--hrm-l-layers` sets how many blocks belong to L (default half of the
  blocks). The rest belong to H.
- `--hrm-segments` sets the deep-supervision segments per optimizer step
  (default 2). Each segment starts from the previous segment's state and
  computes its own loss. The trainer averages the segment gradients into one
  Adam update.

Training uses the one-step gradient from the paper: only the last L update
and the last H update of each segment record activations for backward.
Each segment runs `cycles × (l_steps × l_layers + h_layers)` block passes,
which the `[hrm]` startup line prints. With 4 blocks and the defaults, that
is 12 block passes instead of 4.

A new HRM run scales the output projections of every block's attention,
Mamba and feed-forward branches by 0.1. Random full-size blocks make the
recurrence chaotic. Without the scaling, a 2-cycle, 2-step, 2-segment core
turned GPU rounding differences into logit differences larger than the
logits, so the same checkpoint gave a different validation loss in each
run. With the scaling, repeated forward passes agree to about 2e-4, and a
resumed run reproduces the saved validation loss.
`--init-checkpoint` weights are not scaled.

The checkpoint stores the HRM layout (`__hrm_layout`) and the three HRM norms
with their Adam state. On resume, the trainer reads the layout from the
checkpoint, so the HRM flags can be left out. `--hrm-cycles`,
`--hrm-l-steps` and `--hrm-segments` may change on resume, because they only
change compute. `--hrm-l-layers` must match the checkpoint. A checkpoint
saved without HRM cannot gain it on resume. It keeps training without HRM
and the log prints `[hrm] off`. To add HRM, start a new `--checkpoint` with
`--init-checkpoint`.

### Train an end-of-sequence token

By default, packed training resumes `test/spectron/models/finetune.nimq`
with its saved Adam state, using `test/spectron/data/scale5b`. It exits if the
checkpoint is missing. `make download-spectron-hrm-eos` restores the published
checkpoint to that path when needed. [Hugging Face checkpoint](https://huggingface.co/bobbydeveloper2014/bybyai-spectron/blob/main/finetune.nimq)

The packed trainer gets its EOS examples from `--dataset`. At startup it
samples the existing shards and looks for blank separators followed by
recognizable starts, such as a structured code example or a new story.
The packed format stores a flat token stream, so it can only infer the
original boundaries. The trainer inserts EOS in clean windows at those
positions for one quarter of each batch by default. Use `--eos-rows` and
`--eos-weight` to adjust the mix and target weight (default 8).

`--resume-from=PATH` restores weights, Adam and step count when the output
checkpoint is missing. Later runs resume from the output file. A checkpoint
without EOS gains an embedding and output row at ID 756 for the default BPE.
The `[eos-val]` log reports correct stops, early stops and average EOS
probability on inferred boundaries from the validation split. Chat stops
at EOS. The block decoder stops each row when it verifies EOS.

### Train on several machines over the LAN

Several Macs, or other machines with a GPU, on one network can train one
model together through a [LAN group](distributed.md#work-across-machines-on-a-lan).
The coordinator is the machine with the dataset and the checkpoint. Each step
it samples its own `--batch` rows plus every worker's rows, in the order one
machine would sample the combined batch. It sends each worker its rows, and
the weights when they changed, and each worker returns its gradients. The
coordinator weights each machine's gradients by its target count, which gives
the gradient of the whole batch, then clips it and applies one Adam update.
The checkpoint, evaluation and logs stay on the coordinator. Workers need
only the trainer built from the same revision of the repository; the
coordinator warns when a worker's build differs.

On the coordinator, here with 16 rows per step:

```sh
make spectron-nexus training backend=metal ARGS="--dataset=test/spectron/data/scale5b \
  --checkpoint=test/spectron/models/finetune.nimq --batch=16 --seq=64 \
  --steps=12000 --decay-steps=12000 --eval-every=200 --eval-batches=4 \
  --checkpoint-every=100 --log-every=20 --lan-listen=29517 --lan-workers=1"
```

It prints the address the workers use, for example
`[lan] Listening on 0.0.0.0:29517 for spectron-packed/1 workers; they join 192.168.1.7:29517`.
On a worker, here with 32 rows per step:

```sh
make spectron-nexus training backend=metal ARGS="--lan-join=192.168.1.7:29517 --batch=32"
```

Each step then trains 48 rows. A worker takes only `--lan-join`, `--batch`,
`--backend` and `--tensor-cores`; the coordinator sends the model and the
other settings. On macOS, allow incoming connections for `test_nimformer` on
the coordinator when the firewall asks.

A worker that mounts the coordinator's repository over the network can run
the coordinator's build instead of building its own. From the mounted
repository root:

```sh
./test/spectron/test_nimformer --lan-join=192.168.1.7:29517 --batch=32
```

The binary contains its Metal kernels, and a worker reads no dataset or
checkpoint, so it needs no other file. On a Mac with Apple silicon, Rosetta 2
runs a binary built on an Intel Mac. If the shell reports
`bad CPU type in executable`, install Rosetta once with
`softwareupdate --install-rosetta`. Both machines then run the same build, so
the coordinator prints no build warning.

Two Macs joined by a Thunderbolt 3 or 4 cable also form a network, the
Thunderbolt Bridge, which carries each step's weights and gradients faster
than Wi-Fi. A USB-C charging cable does not form it. Give each Mac a fixed
address on the bridge, here 10.0.0.1 on the coordinator:

```sh
sudo networksetup -setmanual "Thunderbolt Bridge" 10.0.0.1 255.255.255.0
```

and 10.0.0.2 on the worker:

```sh
sudo networksetup -setmanual "Thunderbolt Bridge" 10.0.0.2 255.255.255.0
```

System Settings → Network → Thunderbolt Bridge → Details → TCP/IP sets the
same addresses. With `--lan-listen=29517` the coordinator listens on every
interface, so its command stays the same. The worker joins the bridge address,
`--lan-join=10.0.0.1:29517`, instead of the address in the `[lan]` line.

From the step-10000 `hrm-eos` checkpoint, 16 + 32 rows over loopback and
`--batch=48` on one machine printed the same loss, gradient norm,
`expert_tokens`, and EOS and draft counts for two steps. Their weights then
differed by 1.3e-8 of their norm, while the two updates had changed them by
1.1e-4. Each machine computes the MoE balance loss on its own rows. The EOS
rows (`--eos-rows`, by default a quarter of the batch) count in the combined
batch and split in proportion to the batch sizes.

`--lan-workers=N` waits for N workers before the first step. Workers can also
join later; they are admitted at the start of a step. When a worker stops or
its connection breaks, the coordinator drops it, leaves its rows of that step
untrained and out of the token count, and continues. A worker reconnects by
itself, including after a coordinator that stopped early restarts on the same
port, and exits after the last step. `--lan-timeout=600` sets how many seconds
without progress make a worker lost.

A `[lan]` line follows each `[train]` line:

```text
[lan] step=10002 workers=1 batch=16+32 local_s=1.600 wait_s=0.713 worker1_s=2.313
```

`batch` lists the rows of the coordinator and of each worker. `local_s` is the
coordinator's mean compute time per step, `wait_s` the mean time it then waits
for the workers' gradients, and `workerK_s` the mean compute time of worker K.
When `wait_s` stays high, the workers take longer than the coordinator,
including the network transfer: give them fewer rows, or the coordinator more.

### Parallel block decoding

`test/spectron/block_decode.nim` decodes a block of K positions at once. Each
block starts from random draft tokens. One pass runs the model once over the
context window plus the K drafts and predicts every block position in
parallel. Then:

1. Verification. Let e be the first unverified position. Its prediction only
   reads verified tokens, so it is exact. While the draft at e already equals
   that prediction, the next prediction is exact too and e moves on. At the
   first mismatch the draft takes the exact prediction.
2. The positions after e follow `--policy`. `jacobi` replaces every
   unverified draft with its new prediction. `confidence` locks a draft once
   its prediction has softmax probability of at least `--tau` and is the same
   in two passes in a row. A locked draft changes only when the model predicts
   another token with probability of at least `--tau`.
3. The block is done when every position is verified.

`--tau` must be above 0.5 and at most 1, so at most one token can reach it.
`--policy` defaults to `confidence`. Pass `--policy=jacobi` or
`--policy=both` to compare the policies.

Each pass verifies at least one position, so a block takes at most K passes,
the same number of forward calls as greedy decoding. The output is the greedy
output: a high-confidence draft that is wrong is replaced when verification
reaches it, so confidence only changes the speed. Greedy decoding here uses
the same window for every position of a block: the last `context - K` tokens
before the block plus the block itself. The model is causal, so the tokens
after a position do not change its logits.

The Metal test at the end of this guide runs the same block update
(`applyPass`) on tables that stand in for every possible causal model: a
token and a confident flag for each block position and each sequence of
earlier block tokens. With n = (V^K − 1)/(V − 1) such sequences, there are
V^n · 2^n tables and V^K initial drafts. For vocabulary and block sizes
(V, K) = (2, 1), (2, 2), (3, 2) and (2, 3), the test tries every table with
every initial draft and both policies: 8, 256, 11,664 and 131,072 cases. For
(4, 4), (8, 6) and (16, 8), it tries 3,000 random tables each with a random
initial draft. The output always matches greedy decoding and never takes more
than K passes. Verification replaced every wrong locked draft it reached:
4,096 of them in the 131,072 cases. When each token is the previous token
plus 1 modulo 2, the worst initial draft needs exactly K passes for
K = 1..12, so a block can take the full K passes.

```sh
nim c -d:release --mm:arc --opt:speed -d:backend=metal \
  --path:. --path:test/codestral --path:test/deepseek-inference \
  --path:test/spectron --path:kernelfortest \
  -o:/tmp/block_decode test/spectron/block_decode.nim
/tmp/block_decode --checkpoint=test/spectron/models/finetune.nimq \
  --block=16 --tokens=64 --context=128 --tau=0.9 --trace-blocks=1
```

Dense, MoE and HRM checkpoints all load, for example
`test/spectron/models/moe/finetune.nimq`. Without `--prompt`, the program
decodes eight built-in English and code prompts in one batch. A batch needs
prompts of equal length, so each prompt keeps its last N tokens, where N is
the length of the shortest prompt, at most `context - K`.

The `[trace]` lines show each pass of the first prompt: verified tokens are
plain, locked drafts are in `{braces}`, and other drafts start with `?`. The
summary lines count forward calls, passes per prompt, accepted drafts (drafts
that were already right when verification reached them), and right and wrong
locks, and they check every output against greedy decoding. Each `[passes]`
line lists the passes that every block of one prompt took. The `[prompt]`
and `[sample]` lines print each prompt, cut as described above, and its
greedy continuation.

When several prompts share a batch, every pass waits for the slowest prompt,
so `forwards` drops below K per block only when every prompt in the batch
finishes the block early. `row_passes` counts the passes of each prompt
separately, and `tokens_per_row_pass` shows the gain for a prompt decoded on
its own.

#### Train for block decoding

A model trained only on clean text predicts badly when the drafts before a
position are wrong, so most blocks need close to K passes.
`--draft-block=K --draft-noise=ρ` trains the model for the decoding passes.
It is on by default with K = 16 and ρ = 0.5 when `--seq` is at least 16.
`--draft-block=0` turns it off. The window is cut into blocks of K inputs at a random offset. The first input
of each block plays the last verified token and stays clean. Each later input
plays a draft and is replaced by a different token with probability r, where
r ~ U(0, ρ) is drawn per block. The targets keep the true next tokens. On
average ρ/2 of the draft inputs are replaced. With `--seq=64`, K = 16 and
ρ = 0.5, every window has exactly 4 block starts, so the expected share of
replaced inputs is (1/4)·(60/64) = 15/64 = 23.44%. The `[draft]` log line
prints the measured share.

`--probe-text=PATH` cuts a text file into windows of `--context` tokens and
treats the last K tokens of each window as a block. For each noise level, 0.5
and 1, it predicts the block once with the true tokens as drafts and once with
each draft replaced by a different token with that probability. It prints the
share of predictions that stay the same and the top-1 accuracy of both passes.
Block position 0 reads no draft, so it is not counted. Because the text is the
same for every checkpoint, this compares models fairly.

Measured on an Intel Iris Plus 640 (Metal): the dense step-6030 checkpoint
`test/spectron/models/finetune.nimq` was fine-tuned for 200 steps on the
5-billion-token corpus (`--steps=200 --batch=16 --seq=64 --lr=1e-3
--warmup=10`), once with `--draft-block=16 --draft-noise=0.5` and once
with `--draft-block=0`. Validation reads clean text. Its perplexity after 200 steps is 68.05
with draft noise and 60.50 without. The probe used 64 windows per file with
`--context=64 --block=16`, so 960 block positions per file:

| Text | Checkpoint | Unchanged, 50% wrong drafts | Unchanged, all drafts wrong | Top-1 with true drafts |
|---|---|---|---|---|
| `readme.md` | step 6030 | 30.9% | 5.9% | 9.5% |
| `readme.md` | +200 steps, no draft noise | 35.5% | 4.9% | 9.7% |
| `readme.md` | +200 steps, draft noise | 44.3% | 15.3% | 8.9% |
| `prepare_scale_data.py` | step 6030 | 29.7% | 3.8% | 19.9% |
| `prepare_scale_data.py` | +200 steps, no draft noise | 38.8% | 5.8% | 20.0% |
| `prepare_scale_data.py` | +200 steps, draft noise | 53.4% | 26.6% | 19.1% |

Each checkpoint's rows came from:

```sh
/tmp/block_decode --checkpoint=PATH --context=64 --block=16 \
  --probe-text=readme.md --probe-text=test/spectron/prepare_scale_data.py
```

## Train on the packed dataset

The packed dataset contains **2 billion training tokens** split evenly between
synthetic Python and English prose. A separate validation set contains 500,000
tokens per domain. The Python generator covers 32 exercise families, from
loops and list operations to search, graphs, and dynamic programming. It
varies the inputs and emits solutions with executable assertions. Validation
uses different examples from the same exercise families. The English stream
combines 750 million tokens from [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)
with 250 million from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
The manifest records the source revisions and token counts.

Use the existing dataset in `test/spectron/data/packed/`, or build it again
with Python, PyArrow and `curl` installed:

```sh
python3 -m pip install pyarrow
make prepare-spectron-data
```

The builder uses the existing Spectron BPE tokenizer. Each binary stores
little-endian `uint16` token IDs. The six streams occupy 4,002,000,000 bytes
(about 3.73 GiB). The trainer maps the streams read-only and copies the
sampled windows into each batch. Downloaded Parquet sources are cached
separately under `test/spectron/data/sources/` when using the default build
paths.

Start on Metal from the existing Spectron weights:

```sh
make spectron-nexus training backend=metal ARGS='--dataset=test/spectron/data/packed --checkpoint=test/spectron/models/finetune_packed.nimq --init-checkpoint=test/spectron/models/finetune.nimq --steps=6000'
```

The new run saves to `test/spectron/models/finetune_packed.nimq`. To continue
from that file, keep `--checkpoint` and omit `--init-checkpoint`. The packed checkpoint stores the
completed step and Adam moments. The step seeds the batch sampler and drives
the learning-rate schedule across resumes. Supply `--checkpoint=PATH` for a
separate run. The tokenizer must match the one used to encode the dataset.
Set `backend=vulkan` on a Vulkan system.

The model reuses forward activations during backpropagation. The packed
trainer starts with linear learning-rate warmup, uses cosine decay and clips
the global gradient norm. A fresh run uses a peak learning rate of `0.0012`
and Adam with a second-moment decay of `0.98`. It keeps the training weights
in FP32. Set `--requantize-every=N`
to apply APF every N optimizer steps. Older packed checkpoints resume with
the Adam decay they were trained with.

The trainer checks logits, loss, gradients, weights, and Adam moments.
It discards a proposed update if one of these checks fails. For a numerical
failure during an update, it retries up to twice with a different batch and
halves the learning rate on each retry. Checkpoints store the peak rate and
the resulting multiplier. Pass `--lr=VALUE` to override the saved peak.
The training log shows the peak pre-clipping
gradient norm and the fraction of batches clipped.

The trainer mixes code and English equally. Over the first
4,000 steps the code mix moves from 65% basic, 25% intermediate and 10%
advanced to 35%, 35% and 30%. The trainer logs token throughput and validation
loss separately for code and English. At the default `--batch=16 --seq=128`,
6,000 steps consume 12,288,000 target positions.

The log reports the number of completed epochs and `epoch_tokens` toward the
next one. One epoch counts as many successful training target positions as
there are tokens in the training corpus. Randomly sampled windows can overlap
within an epoch. With 2 billion training tokens and the default batch and
sequence length, the first epoch completes at `[epoch] epoch=1 step=976563`.
The checkpoint stores the cumulative token count so it stays accurate when
batch or sequence length changes on resume. For older checkpoints, the trainer
estimates previous tokens from the current batch and sequence length and
prints `epoch_estimated=true`.

Run `./test/spectron/test_nimformer --help` for the packed options.

To chat with the packed checkpoint:

```sh
make spectron-nexus inference ARGS='--checkpoint=test/spectron/models/finetune_packed.nimq --tokenizer=test/spectron/data/packed/tokenizer.json'
```


## Build, run, and chat with the demo corpus

From the repository root:

```sh
make download-datasets
make build
./test/spectron/test_nimformer --raw-demo
```

The first command downloads six code JSONLs. If data already exists, start
with `make build`. That target builds the shared runtime and worker, then
checks/compiles the Spectron trainer; running the binary trains. Use
`make build-shared` to build only the shared runtime and worker.
Build and launch the trainer with a GPU backend:

```sh
make spectron-nexus training backend=metal ARGS=--raw-demo
make spectron-nexus training backend=vulkan ARGS=--raw-demo
```

`backend` defaults to Metal on macOS and Vulkan elsewhere. The demo trainer
trains an additional `CFG_N_STEPS` steps per launch, generates from
`CFG_GEN_PROMPT`, and exits.

Chat with a trained checkpoint:

```sh
make spectron-nexus inference ARGS='--max-tokens=512'
```

This compiles `test/spectron/test_inferencespectron.nim` into
`./test_inferencespectron`, loads checkpoint/tokenizer, and accepts prompts
at `>>>`. Enter `exit` or `quit` to stop. Chat keeps session history and
produces up to `--max-tokens=128` tokens per turn (a multiple of `--block`
for block generation). By default it loads
`test/spectron/models/finetune.nimq` with
`test/spectron/data/scale5b/tokenizer.json`. It answers with
confidence-guided parallel block generation (`--block=16 --context=128
--tau=0.9`), so each reply equals greedy decoding and ends at EOS when the
checkpoint has one. A `[block]` line after each reply prints its tokens and
passes. Inference reuses the same batch and context dimensions across passes,
padding causal windows on the right. The GPU forward keeps trunk weights
resident and returns only logits for the positions being checked. The
`[decode-plan]` line reports the batch, context, and prepared micro kernels.
For a checkpoint whose blocks have experts, a `[moe]` line per block
follows: `expert_tokens` counts the rows that the block's router sent to each
expert for the reply, over every forward pass and every HRM pass of the
block, and `chosen_p` is the mean router probability of the chosen experts.
`--temperature=0.7` samples one token per forward pass instead, from the last
`--context` tokens.
Pass these options in `ARGS`. The demo checkpoint needs
`ARGS='--checkpoint=test/spectron/models/finetune.nimq --tokenizer=test/spectron/models/spectron_bpe_tokenizer.json'`.

Compare the default block policy with greedy on a fixed prompt:

```sh
make spectron-nexus block-decode ARGS='--context=128 --block=16 --tokens=64 --prompt="def fibonacci(n):"'
```


## Trainer startup

1. Read the Dolly corpus if present.
2. Scan each code JSONL and keep up to 4,000 valid examples per file through
   reservoir sampling, rather than concatenate all shards in full.
3. Load the saved BPE or train from about 300,000 characters drawn from
   the sources, then save it.
4. Load an existing checkpoint or initialize a model.
5. Encode the corpus, sample random windows, and train next-token prediction with Adam.
6. Save periodically, save once at the end, and generate a sample.

During training, `RawTokenMemory` keeps the encoded corpus token IDs and records
each sampled input window with its step, batch row, corpus offset, and length.
The exact input IDs from each window feed both Linear++ attention and the
Mamba2 parallel scan. `rawTokenAt` and `rawTokensForWindow` can recover the
corresponding BPE IDs and raw byte pieces for inspection or replay; token text
is reconstructed on demand to avoid duplicating strings across the corpus.
This is an in-process training memory and is not added to the model checkpoint.


## Input data

Default `CFG_CORPUS_PATH`/`CFG_CODE_CORPUS_PATHS` paths:

- `test/spectron/databricks-dolly-15k.jsonl`.
- `test/spectron/nim_python_code_dataset_mega.jsonl`.
- `test/spectron/python_code_dataset_1.jsonl` through `python_code_dataset_5.jsonl`.

`make download-datasets` downloads the six code files; provide Dolly separately
at its configured path. The Dolly branch reads **raw file text**, including
JSONL syntax, rather than converting rows into instructions/responses like
the Codestral trainer. Point `CFG_CORPUS_PATH` at your own UTF-8 text file
if you want a plain text corpus.

Each code row is a JSON object. A valid example:

```json
{"topic":"add two numbers","language":"Python","code":"def add(a, b):\n    return a + b","note":"Return the sum."}
```

`context` can replace `topic`; `explanation` can replace `note`.
Topic/context, language, and code must be nonempty. The trainer constructs
`Write <language> code for: <topic>`, then the note and code. Invalid JSON
or rows missing required content are skipped.

Missing files produce `[corpus] Khong tim thay ...`; remaining sources are
still used. If every source is empty/missing, the trainer repeats
`Nimformer Spectron demo corpus.` as demo text. Check corpus logs to know
what data was used before evaluating model quality.


## Change configuration

Edit `CFG_*` near the top of `test/spectron/test_nimformer.nim`, then rebuild:

- `CFG_EMBED_DIM=64`, `CFG_N_HEADS=4`, `CFG_N_LAYERS=2`, `CFG_FF_MULT=4`:
  new-model dimensions; embedding dimension must be divisible by head count.
- `CFG_BATCH_SIZE=32`, `CFG_SEQ_LEN=128`: windows per batch and tokens per window.
- `CFG_N_STEPS=6000`: additional steps **per launch**.
- `CFG_LR=3e-4`: Adam learning rate.
- `CFG_REQUANTIZE_EVERY=50`: cast parameters to APF-selected CustomFloat
  every 50 optimizer steps; keep float32 between casts.
- `CFG_LOG_EVERY=100`: logging interval.
- `CFG_CHECKPOINT_EVERY=5`, `CFG_CHECKPOINT_PATH`: save interval and destination.
- `CFG_NUM_MERGES=500`, `CFG_BPE_TRAIN_CHARS=300000`: settings for a new BPE.
- `CFG_CODE_EXAMPLES_PER_FILE=4000`: retained examples per code file.
- `CFG_GEN_PROMPT`, `CFG_GEN_MAX_NEW_TOKENS=40`, `CFG_GEN_TEMPERATURE=0`:
  generation at the end of training; temperature 0 uses greedy decoding.

For a shorter demo trial, set steps to `100`, batch to `4`, sequence length
to `64`, then run `make spectron-nexus training backend=metal`. For packed
training, use the
`--steps`, `--batch`, and `--lr` options in `ARGS`.

A loaded checkpoint supplies its own architecture; changing model-size
constants does not resize an existing model.


## Checkpoints, tokenizers, and resume

Default files:

```text
test/spectron/models/finetune.nimq
test/spectron/models/spectron_bpe_tokenizer.json
```

The demo checkpoint stores raw fp32 parameters, architecture, and completed step
count. A checkpoint at 25,080 resumes at 25,081 and ends at 31,080 with the
default additional step count. Adam `m`, `v`, and optimizer step are not
saved: resume continues the weights with a fresh optimizer, rather than
exactly reproducing uninterrupted training. Batch RNG is also reset.

Old checkpoints without final LayerNorm retain their old inference behavior
when loaded. The training entry point enables LayerNorm on resume and logs
that change; subsequent saves include `finalNorm.gamma` and `finalNorm.beta`.

Keep a backup before continuing:

```sh
cp test/spectron/models/finetune.nimq test/spectron/models/finetune.backup.nimq
cp test/spectron/models/spectron_bpe_tokenizer.json test/spectron/models/tokenizer.backup.json
```

For a new model, set `CFG_CHECKPOINT_PATH` to a file that does not exist.
For a new tokenizer too, use a separate experiment directory: also update
`BPE_TOKENIZER_PATH` and the corresponding `createDir` in the module. Adjust
the chat program's `--checkpoint` and `--tokenizer` options to load that model.

Keep checkpoint and tokenizer paired. Changing merge count does not retrain
an existing tokenizer; `getOrTrainBPE` loads it. Another tokenizer can have
the same vocabulary size but different token IDs, invalidating the match
between checkpoint and data.


## Read loss

Illustrative log:

```text
step   100 | loss = 5.1200 | mean_loss(99) = 5.4800
```

`loss` is cross-entropy averaged over `batch * seq` tokens in the current
batch, measured before Adam updates. `mean_loss(n)` averages the `n` batches
since the previous log. The first log contains one batch, so the next window
may contain fewer than 100. Batches use different random windows, so individual
losses can rise and fall. Packed training additionally reports fixed-window
validation losses in lines beginning with `[val]`.

Uniform logits with vocabulary 756 give about `ln(756) = 6.628`; this is a
reference, not an upper bound. Confidently predicting the wrong token can
produce much larger loss. Final LayerNorm stabilizes hidden magnitudes
before the lm head, and APF must select an exponent range that contains
the tensor's actual values.


## Use from a Nim program

Save as `spectron_demo.nim` at the repository root:

```nim
import std/random
import backend, test_nimformer

proc main() =
  randomize(42)
  let ctx = newBackend("auto")
  defer: closeBackend(ctx)
  let tok = trainBPE("hello nim hello world ", 8)
  let tokens = encodeBPE(tok, "hello nim hello world ")
  let ids = @[tokens[0 ..< tokens.len - 1]]
  let targets = @[tokens[1 .. ^1]]
  var model = newNimformerModelSpectron(tok.vocabSize, 16, 2, 1, 2)
  var adam = newModelAdamState(model)
  for step in 1 .. 10:
    echo step, ": ", trainStep(model, adam, ids, targets, ctx)
  let prompt = encodeBPE(tok, "hello ")
  let generated = model.generate(prompt, 8, ctx, temperature = 0'f32)
  echo decodeBPEStr(tok, generated)

main()
```

Compile and run:

```sh
nim c -r -d:release --mm:arc --opt:speed \
  --path:. --path:test/codestral --path:test/deepseek-inference \
  --path:test/spectron --path:kernelfortest spectron_demo.nim
```

Importing does not start demo training because its entry point is guarded
by `when isMainModule`. Ten steps on a tiny corpus only demonstrate API
usage; generated text does not represent a model trained on enough data.
See the [Training API](training-api.md) for signatures.


## Check the loss fixes

The APF test does not need a GPU:

```sh
nim c -r -d:release --path:. -o:/tmp/test_customfloat_range test/test_customfloat_range.nim
```

The Metal Spectron test uses a small model and temporary checkpoints. It
checks loss, finite-difference gradients, old/new checkpoints, and 110 steps
crossing APF boundaries 50/100. For HRM it checks the one-step gradients
against finite differences, repeated forward passes of a 2-cycle, 2-step,
2-segment core, an HRM checkpoint round trip, and 110 training steps. It
also checks the block update on table predictors, and that block decoding
matches greedy decoding for the trained dense and HRM models with both
policies:

```sh
nim c -r -d:release --mm:arc --opt:speed \
  --path:. --path:test/codestral --path:test/deepseek-inference \
  --path:test/spectron --path:kernelfortest \
  -o:/tmp/test_training_stability test/spectron/test_training_stability.nim
```
