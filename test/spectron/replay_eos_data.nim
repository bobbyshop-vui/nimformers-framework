## Read-only forward replay of the first N packed-training batches.
##
## This intentionally has no optimizer, backward pass, checkpoint writer, or
## model mutation. It reproduces the packed trainer's deterministic first-try
## batch sampling, including clean EOS rows, and sends each batch through
## NimformerModelSpectron.forwardBatch.
import std/[math, monotimes, os, parseopt, random, strformat, strutils, times]
import backend
import packed_corpus
import test_nimformer

type
  ReplayOptions = object
    dataset, checkpoint, backendName: string
    steps, batch, context, eosRows, draftBlock, seed, logEvery: int
    draftNoise: float32

const
  DefaultDataset = "test/spectron/data/scale5b"
  DefaultCheckpoint = "test/spectron/models/hrm-eos/finetune.nimq"

proc optionsFromCli(): ReplayOptions =
  result = ReplayOptions(
    dataset: DefaultDataset,
    checkpoint: DefaultCheckpoint,
    backendName: backend.backend,
    steps: 2200,
    batch: 16,
    context: 64,
    eosRows: 4,
    draftBlock: 16,
    seed: 1234,
    logEvery: 100,
    draftNoise: 0.5'f32)
  for kind, key, value in getopt():
    if kind == cmdLongOption and key == "help":
      echo """
Usage: replay_eos_data [options]
  --dataset=DIR          Packed corpus (default test/spectron/data/scale5b)
  --checkpoint=PATH      EOS checkpoint, read-only (default test/spectron/models/hrm-eos/finetune.nimq)
  --backend=metal        Backend (default follows -d:backend)
  --steps=2200           Replay data-step indices 1..2200 (step 0 is the baseline)
  --batch=16 --seq=64    Rows and tokens per row
  --eos-rows=4           Clean EOS rows in every batch; must be at least 1
  --draft-block=16       Mirror training's input corruption; 0 disables it
  --draft-noise=0.5      Draft corruption rate ceiling
  --seed=1234 --log-every=100

This is read-only replay. It does not train or save/modify a checkpoint.
"""
      quit(0)
    if kind != cmdLongOption or value.len == 0:
      raise newException(ValueError, "Use --name=value. See --help.")
    case key
    of "dataset": result.dataset = value
    of "checkpoint": result.checkpoint = value
    of "backend": result.backendName = value
    of "steps": result.steps = parseInt(value)
    of "batch": result.batch = parseInt(value)
    of "seq": result.context = parseInt(value)
    of "eos-rows": result.eosRows = parseInt(value)
    of "draft-block": result.draftBlock = parseInt(value)
    of "draft-noise": result.draftNoise = float32(parseFloat(value))
    of "seed": result.seed = parseInt(value)
    of "log-every": result.logEvery = parseInt(value)
    else: raise newException(ValueError, "Unknown option --" & key)
  if result.steps <= 0 or result.batch <= 0 or result.context <= 0 or
      result.eosRows <= 0 or result.eosRows > result.batch or result.logEvery <= 0:
    raise newException(ValueError, "steps, batch, seq, log-every must be positive; EOS rows must be in 1..batch")
  if result.draftBlock < 0 or result.draftBlock == 1 or result.draftBlock > result.context:
    raise newException(ValueError, "draft-block must be 0 or in 2..seq")
  if result.draftNoise.classify in {fcNan, fcInf, fcNegInf} or
      result.draftNoise < 0 or result.draftNoise > 1:
    raise newException(ValueError, "draft-noise must be in [0, 1]")
  if int64(result.steps) > int64.high div int64(result.batch) div int64(result.context):
    raise newException(ValueError, "Replay token count overflows int64")

proc replay() =
  let options = optionsFromCli()
  if not fileExists(options.checkpoint):
    raise newException(IOError, "Checkpoint not found: " & options.checkpoint)
  let tokenizer = loadBPE(options.dataset / "tokenizer.json")
  let corpus = openCorpus(options.dataset, options.context, tokenizer.vocabSize)
  if corpus.legacy:
    raise newException(ValueError, "Replay expects the spectron-u8-v2 packed corpus")
  setForbidCpuFallback(true)
  let (model, checkpointStep) = loadCheckpoint(options.checkpoint)
  if not model.matchesBpe(corpus.vocab) or model.eosTokenId < 0:
    raise newException(ValueError, "Checkpoint must already contain the matching EOS token; replay will not alter it")
  model.validateHrm()
  let eosCorpus = corpus.discoverEos(options.context,
    proc(id: int): string = tokenizer.decodeBPEStr(@[id]))

  let ctx = newBackend(options.backendName)
  defer: closeBackend(ctx)
  let totalTokens = int64(options.steps) * int64(options.batch) * int64(options.context)
  let tokensPerEpoch = corpus.trainTokens[packedCode] + corpus.trainTokens[packedEnglish]
  echo &"[eos-replay] mode=forward-only checkpoint={options.checkpoint} " &
       &"checkpoint_step={checkpointStep} backend={ctx.kind}"
  echo &"[eos-replay] data_step_range=0..{options.steps} replay_steps={options.steps} " &
       &"batch_size={options.batch} seq={options.context} " &
       &"eos_rows={options.eosRows} estimated_tokens={totalTokens} " &
       &"draft_block={options.draftBlock} draft_noise={options.draftNoise:.2f}"
  echo "[eos-replay] optimizer=none backward=none checkpoint_write=disabled"
  echo &"[eos-replay] source=dataset code_boundaries={eosCorpus.train[packedCode].len} " &
       &"english_boundaries={eosCorpus.train[packedEnglish].len}"

  var ids = newSeq[seq[int]](options.batch)
  var targets = newSeq[seq[int]](options.batch)
  var seenEos, top1Eos = 0'i64
  var probabilitySum = 0.0
  let started = getMonoTime()
  for step in 1 .. options.steps:
    # Same deterministic per-step seed and first-try sampling schedule as the
    # packed trainer. There is intentionally no retry/update path here.
    var rng = initRand(int64(options.seed) xor (int64(step) shl 1))
    var expectedEos = 0
    for row in 0 ..< options.batch:
      if row < options.eosRows:
        let domain = PackedDomain((row + step) mod 2)
        expectedEos += corpus.eosWindow(eosCorpus.train, domain, options.context, rng, ids[row], targets[row])
      else:
        let stream = corpus.sampleShard(corpus.training, tokensPerEpoch, rng)
        corpus.readWindow(stream, options.context, rng, ids[row], targets[row])
        if options.draftBlock > 0:
          discard corruptDrafts(ids[row], options.draftBlock, options.draftNoise, corpus.vocab, rng)

    let logits = model.forwardBatch(ids, ctx)
    if logits.shape != @[options.batch, options.context, model.vocab]:
      raise newException(ValueError, "Unexpected forward output shape: " & $logits.shape)
    for value in logits.data:
      if value.classify in {fcNan, fcInf, fcNegInf}:
        raise newException(ValueError, &"Non-finite logit during read-only replay at batch {step}")

    var observedEos = 0
    for row, labels in targets:
      for position, target in labels:
        if target != model.eosTokenId: continue
        inc observedEos
        let offset = (row * options.context + position) * model.vocab
        var best = 0
        for token in 1 ..< model.vocab:
          if logits.data[offset + token] > logits.data[offset + best]: best = token
        if best == model.eosTokenId: inc top1Eos
        let peak = float64(logits.data[offset + best])
        var sum = 0.0
        for token in 0 ..< model.vocab:
          sum += exp(float64(logits.data[offset + token]) - peak)
        probabilitySum += exp(float64(logits.data[offset + model.eosTokenId]) - peak) / sum
    if observedEos != expectedEos:
      raise newException(ValueError, &"EOS target count mismatch at batch {step}: expected {expectedEos}, got {observedEos}")
    seenEos += int64(observedEos)

    if step mod options.logEvery == 0 or step == options.steps:
      let tokensSeen = int64(step) * int64(options.batch) * int64(options.context)
      let epoch = tokensSeen div tokensPerEpoch
      let eosTop1 = if seenEos == 0: 0.0 else: float64(top1Eos) / float64(seenEos)
      let eosProb = if seenEos == 0: 0.0 else: probabilitySum / float64(seenEos)
      let seconds = float64((getMonoTime() - started).inNanoseconds) / 1e9
      echo &"[eos-replay] epoch={epoch} data_step={step}/{options.steps} tokens_seen={tokensSeen} " &
           &"eos_targets={seenEos} eos_top1={eosTop1:.4f} eos_mean_p={eosProb:.6f} " &
           &"elapsed={seconds:.1f}s"
  if seenEos == 0:
    raise newException(ValueError, "Replay completed without any EOS targets")
  echo &"[eos-replay] complete data_steps=1..{options.steps} baseline=0 tokens={totalTokens} " &
       &"eos_targets={seenEos}; model/checkpoint unchanged"

when isMainModule:
  try:
    replay()
  except CatchableError as error:
    quit("[eos-replay] " & error.msg, 1)
