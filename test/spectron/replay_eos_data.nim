## Read-only forward replay of the first N packed-training batches.
##
## This intentionally has no optimizer, backward pass, checkpoint writer, or
## model mutation. It reproduces the packed trainer's deterministic first-try
## batch sampling, including clean EOS rows, and sends each batch through
## NimformerModelSpectron.forwardBatch.
import std/[json, md5, math, monotimes, os, parseopt, random, strformat, strutils, times]
import backend
import mapped_weights
import test_nimformer

type
  ReplayDomain = enum
    codeDomain, englishDomain

  ReplayShard = object
    name: string
    tokens: int
    bytes: MappedView[uint8]

  ReplayCorpus = object
    streams: seq[ReplayShard]
    training: seq[int]
    trainTokens: array[ReplayDomain, int64]
    bits, vocab: int
    tokenizerHash: string

  EosRecord = tuple[offset, tokens: int]
  EosDocuments = object
    bytes: MappedView[uint8]
    records: seq[EosRecord]
    bits, vocab: int

  EosCorpus = object
    train: array[ReplayDomain, EosDocuments]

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

proc domainFromJson(node: JsonNode): ReplayDomain =
  case node.getStr()
  of "code": codeDomain
  of "english": englishDomain
  else: raise newException(ValueError, "Unknown corpus domain")

proc validLeafName(name: string): bool =
  name.len > 0 and name.extractFilename() == name and name notin [".", ".."]

proc openPackedCorpus(path: string, context: int): ReplayCorpus =
  let manifestPath = path / "manifest.json"
  let manifest = parseFile(manifestPath)
  if manifest["format"].getStr() != "spectron-u8-v2":
    raise newException(ValueError, "Replay expects the spectron-u8-v2 packed corpus")
  result.bits = manifest["bits_per_token"].getInt()
  result.vocab = manifest["vocab_size"].getInt()
  let tokenizerPath = path / "tokenizer.json"
  result.tokenizerHash = getMD5(readFile(tokenizerPath))
  if result.bits notin 8 .. 16 or result.vocab notin 256 .. (1 shl result.bits) or
      result.tokenizerHash != manifest["tokenizer_md5"].getStr() or
      result.vocab != loadBPE(tokenizerPath).vocabSize:
    raise newException(ValueError, "Packed data tokenizer/format does not match its manifest")

  for entry in manifest["streams"]:
    let name = entry["file"].getStr()
    let split = entry["split"].getStr()
    let domain = domainFromJson(entry["domain"])
    let count = entry["tokens"].getBiggestInt()
    if not validLeafName(name) or split notin ["train", "validation"] or
        count <= context or count > int.high or count > (int64.high - 7) div result.bits:
      raise newException(ValueError, "Invalid packed corpus stream: " & name)
    if split != "train": continue
    let byteCount = (count * result.bits + 7) div 8
    let file = path / name
    if byteCount > int.high or getFileSize(file) != byteCount:
      raise newException(ValueError, "Packed stream size disagrees with manifest: " & file)
    result.training.add(result.streams.len)
    result.trainTokens[domain] += count
    result.streams.add(ReplayShard(name: name, tokens: int(count),
      bytes: mappedView[uint8](mapWeights(file), 0, int(byteCount))))

  if result.training.len == 0 or
      result.trainTokens[englishDomain] != manifest["english_tokens"].getBiggestInt() or
      result.trainTokens[codeDomain] != manifest["code_tokens"].getBiggestInt():
    raise newException(ValueError, "Packed training totals disagree with manifest")

proc openEosCorpus(path, tokenizerHash: string, vocab: int): EosCorpus =
  let manifest = parseFile(path / "manifest.json")
  let bits = manifest["bits_per_token"].getInt()
  if manifest["format"].getStr() != "spectron-eos-v1" or
      manifest["tokenizer_md5"].getStr() != tokenizerHash or bits notin 8 .. 16:
    raise newException(ValueError, "EOS data does not use the packed corpus tokenizer/format")
  for domain in ReplayDomain:
    let prefix = if domain == codeDomain: "code" else: "english"
    let name = prefix & "-train.bin"
    let file = path / name
    let size = getFileSize(file)
    if size < 5 or size > int.high:
      raise newException(ValueError, "Invalid EOS data file: " & file)
    var docs = EosDocuments(bits: bits, vocab: vocab,
      bytes: mappedView[uint8](mapWeights(file), 0, int(size)))
    let bytes = docs.bytes.dataPtr
    var offset = 0
    while offset < size:
      if size - offset < 4:
        raise newException(ValueError, "Truncated EOS record: " & file)
      let tokens = int(bytes[offset]) or (int(bytes[offset + 1]) shl 8) or
                   (int(bytes[offset + 2]) shl 16) or (int(bytes[offset + 3]) shl 24)
      offset += 4
      let payload = (int64(tokens) * bits + 7) div 8
      if tokens <= 0 or payload > size - offset:
        raise newException(ValueError, "Invalid EOS record length: " & file)
      docs.records.add((offset, tokens))
      offset += int(payload)
    if docs.records.len == 0 or docs.records.len != manifest["documents"][name].getInt():
      raise newException(ValueError, "EOS records disagree with manifest: " & file)
    result.train[domain] = move(docs)

proc sampleShard(corpus: ReplayCorpus, total: int64, rng: var Rand): int =
  var pick = rng.rand(0'i64 .. total - 1)
  for shard in corpus.training:
    if pick < corpus.streams[shard].tokens: return shard
    pick -= corpus.streams[shard].tokens
  raise newException(ValueError, "Invalid packed corpus sampling weights")

proc readWindow(corpus: ReplayCorpus, stream, context: int, rng: var Rand,
                ids, targets: var seq[int]) =
  let shard = corpus.streams[stream]
  let start = rng.rand(shard.tokens - context - 1)
  let source = shard.bytes.dataPtr
  let mask = (1'u32 shl corpus.bits) - 1
  var bit = int64(start) * corpus.bits
  ids.setLen(context)
  targets.setLen(context)
  var previous = 0
  for t in 0 .. context:
    let offset = int(bit shr 3)
    let shift = int(bit and 7)
    var raw = uint32(source[offset])
    if shift + corpus.bits > 8: raw = raw or (uint32(source[offset + 1]) shl 8)
    if shift + corpus.bits > 16: raw = raw or (uint32(source[offset + 2]) shl 16)
    let id = int((raw shr shift) and mask)
    bit += corpus.bits
    if id >= corpus.vocab:
      raise newException(ValueError, "Invalid packed BPE ID in " & shard.name)
    if t > 0:
      ids[t - 1] = previous
      targets[t - 1] = id
    previous = id

proc eosWindow(docs: EosDocuments, context: int, rng: var Rand,
               ids, targets: var seq[int]): int =
  var doc = docs.records[rng.rand(docs.records.high)]
  let tail = min(doc.tokens, rng.rand(max(1, context div 2) .. context))
  var index = doc.tokens - tail
  let bytes = docs.bytes.dataPtr
  let mask = (1'u32 shl docs.bits) - 1
  ids.setLen(context)
  targets.setLen(context)
  for i in 0 .. context:
    var id: int
    if index == doc.tokens:
      id = docs.vocab
      inc result
      doc = docs.records[rng.rand(docs.records.high)]
      index = 0
    else:
      let bit = int64(index) * docs.bits
      let offset = doc.offset + int(bit shr 3)
      let shift = int(bit and 7)
      var raw = uint32(bytes[offset])
      if shift + docs.bits > 8: raw = raw or (uint32(bytes[offset + 1]) shl 8)
      if shift + docs.bits > 16: raw = raw or (uint32(bytes[offset + 2]) shl 16)
      id = int((raw shr shift) and mask)
      if id >= docs.vocab:
        raise newException(ValueError, "Invalid BPE ID in EOS document")
      inc index
    if i < context: ids[i] = id
    if i > 0: targets[i - 1] = id

proc corruptDrafts(ids: var seq[int], blockSize: int, noise: float32,
                   vocab: int, rng: var Rand) =
  var start = rng.rand(blockSize - 1) - blockSize
  while start < ids.len:
    let rate = rng.rand(float64(noise))
    for i in max(start + 1, 0) ..< min(start + blockSize, ids.len):
      if rng.rand(1.0) < rate:
        ids[i] = (ids[i] + 1 + rng.rand(vocab - 2)) mod vocab
    start += blockSize

proc replay() =
  let options = optionsFromCli()
  if not fileExists(options.checkpoint):
    raise newException(IOError, "Checkpoint not found: " & options.checkpoint)
  let corpus = openPackedCorpus(options.dataset, options.context)
  let eosCorpus = openEosCorpus(options.dataset / "eos", corpus.tokenizerHash, corpus.vocab)
  setForbidCpuFallback(true)
  let (model, checkpointStep) = loadCheckpoint(options.checkpoint)
  if not model.matchesBpe(corpus.vocab) or model.eosTokenId < 0:
    raise newException(ValueError, "Checkpoint must already contain the matching EOS token; replay will not alter it")
  model.validateHrm()

  let ctx = newBackend(options.backendName)
  defer: closeBackend(ctx)
  let totalTokens = int64(options.steps) * int64(options.batch) * int64(options.context)
  let tokensPerEpoch = corpus.trainTokens[codeDomain] + corpus.trainTokens[englishDomain]
  echo &"[eos-replay] mode=forward-only checkpoint={options.checkpoint} " &
       &"checkpoint_step={checkpointStep} backend={ctx.kind}"
  echo &"[eos-replay] data_step_range=0..{options.steps} replay_steps={options.steps} " &
       &"batch_size={options.batch} seq={options.context} " &
       &"eos_rows={options.eosRows} estimated_tokens={totalTokens} " &
       &"draft_block={options.draftBlock} draft_noise={options.draftNoise:.2f}"
  echo "[eos-replay] optimizer=none backward=none checkpoint_write=disabled"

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
        let domain = ReplayDomain((row + step) mod 2)
        expectedEos += eosCorpus.train[domain].eosWindow(options.context, rng, ids[row], targets[row])
      else:
        let stream = corpus.sampleShard(tokensPerEpoch, rng)
        corpus.readWindow(stream, options.context, rng, ids[row], targets[row])
        if options.draftBlock > 0:
          corruptDrafts(ids[row], options.draftBlock, options.draftNoise, corpus.vocab, rng)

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
