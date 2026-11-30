## Read-only token windows shared by packed training and forward replay.
import std/[algorithm, json, md5, os, random, strutils]
import mapped_weights

const
  PackedFiles = ["code-basic.bin", "code-intermediate.bin", "code-advanced.bin",
                 "english.bin", "val-code.bin", "val-english.bin"]
  EosScanChunks = 128
  EosChunkTokens = 8192
  SeparatorBytes = {' ', '\t', '\r', '\n'}

type
  PackedDomain* = enum packedCode, packedEnglish
  PackedShard = object
    bytes: MappedView[uint8]
    name: string
    tokens: int

  PackedCorpus* = object
    streams: seq[PackedShard]
    trainByDomain: array[PackedDomain, seq[int]]
    training*: seq[int]
    validation*: array[PackedDomain, seq[int]]
    trainTokens*, validationTokens*: array[PackedDomain, int64]
    tokenizerHash*: string
    bits: int
    vocab*: int
    legacy*: bool

  EosBoundary = tuple[stream, ending, nextStart: int]
  EosCandidates* = array[PackedDomain, seq[EosBoundary]]
  EosCorpus* = object
    train*, validation*: EosCandidates

  BoundaryMatch = enum noBoundary, possibleBoundary, likelyBoundary
  DecodeToken = proc(id: int): string {.closure.}

proc addShard(corpus: var PackedCorpus, path, name: string, count: int64, context: int,
              domain: PackedDomain, validation: bool) =
  if count <= context or count > int.high or count > (int64.high - 7) div corpus.bits or
      name.len == 0 or name.extractFilename() != name or name in [".", ".."]:
    raise newException(ValueError, "Invalid packed shard: " & name)
  let byteCount = (count * corpus.bits + 7) div 8
  let file = path / name
  if byteCount > int.high or getFileSize(file) != byteCount:
    raise newException(ValueError, "Invalid packed shard size: " & file)
  let i = corpus.streams.len
  if validation:
    corpus.validation[domain].add(i)
    corpus.validationTokens[domain] += count
  else:
    corpus.training.add(i)
    corpus.trainByDomain[domain].add(i)
    corpus.trainTokens[domain] += count
  corpus.streams.add(PackedShard(
    name: name, tokens: int(count), bytes: mappedView[uint8](mapWeights(file), 0, int(byteCount))))

proc openCorpus*(path: string, context, vocab: int): PackedCorpus =
  let manifest = parseFile(path / "manifest.json")
  case manifest["format"].getStr()
  of "spectron-u16-v1":
    result.bits = 16
    result.legacy = true
  of "spectron-u8-v2":
    result.bits = manifest["bits_per_token"].getInt()
  else:
    raise newException(ValueError, "Unsupported packed dataset format")
  result.tokenizerHash = getMD5(readFile(path / "tokenizer.json"))
  result.vocab = vocab
  if result.tokenizerHash != manifest["tokenizer_md5"].getStr() or
      result.vocab != manifest["vocab_size"].getInt() or result.bits notin 8 .. 16 or
      result.vocab notin 256 .. (1 shl result.bits):
    raise newException(ValueError, "Dataset tokenizer does not match its manifest")
  if result.legacy:
    for i, name in PackedFiles:
      let domain = if i in [3, 5]: packedEnglish else: packedCode
      result.addShard(path, name, manifest["tokens"][name].getBiggestInt(), context, domain, i >= 4)
  else:
    for entry in manifest["streams"]:
      let domain = case entry["domain"].getStr()
        of "code": packedCode
        of "english": packedEnglish
        else: raise newException(ValueError, "Invalid corpus domain")
      let split = entry["split"].getStr()
      if split notin ["train", "validation"]:
        raise newException(ValueError, "Invalid corpus split")
      result.addShard(path, entry["file"].getStr(), entry["tokens"].getBiggestInt(),
                      context, domain, split == "validation")
    if result.trainTokens[packedEnglish] != manifest["english_tokens"].getBiggestInt() or
        result.trainTokens[packedCode] != manifest["code_tokens"].getBiggestInt():
      raise newException(ValueError, "Corpus split totals disagree with the manifest")
  for domain in PackedDomain:
    if result.trainTokens[domain] <= 0 or result.validationTokens[domain] <= 0:
      raise newException(ValueError, "Each domain needs training and validation tokens")

proc sampleShard*(corpus: PackedCorpus, choices: openArray[int], total: int64, rng: var Rand): int =
  var pick = rng.rand(0'i64 .. total - 1)
  for shard in choices:
    if pick < corpus.streams[shard].tokens: return shard
    pick -= corpus.streams[shard].tokens
  raise newException(ValueError, "Invalid corpus sampling weights")

proc packedToken(source: ptr UncheckedArray[uint8], index, bits: int): int {.inline.} =
  let bit = int64(index) * bits
  let offset = int(bit shr 3)
  let shift = int(bit and 7)
  var raw = uint32(source[offset])
  if shift + bits > 8: raw = raw or (uint32(source[offset + 1]) shl 8)
  if shift + bits > 16: raw = raw or (uint32(source[offset + 2]) shl 16)
  int((raw shr shift) and ((1'u32 shl bits) - 1))

proc readWindow*(corpus: PackedCorpus, stream, context: int, rng: var Rand,
                 ids, targets: var seq[int]) =
  let shard = corpus.streams[stream]
  let start = rng.rand(shard.tokens - context - 1)
  let source = shard.bytes.dataPtr
  ids.setLen(context)
  targets.setLen(context)
  var previous = 0
  for t in 0 .. context:
    let id = packedToken(source, start + t, corpus.bits)
    if id >= corpus.vocab:
      raise newException(ValueError, "Invalid token ID in " & shard.name)
    if t > 0:
      ids[t - 1] = previous
      targets[t - 1] = id
    previous = id

proc corruptDrafts*(ids: var seq[int], blockSize: int, noise: float32, vocab: int,
                    rng: var Rand): int =
  ## Keep each block's first input clean and replace later drafts at a random
  ## per-block rate. The targets stay the same.
  var start = rng.rand(blockSize - 1) - blockSize
  while start < ids.len:
    let rate = rng.rand(float64(noise))
    for i in max(start + 1, 0) ..< min(start + blockSize, ids.len):
      if rng.rand(1.0) < rate:
        ids[i] = (ids[i] + 1 + rng.rand(vocab - 2)) mod vocab
        inc result
    start += blockSize

proc matchBoundary(text: string, ending, nextStart: int, domain: PackedDomain,
                   legacy: bool): BoundaryMatch =
  if domain == packedCode:
    if text.continuesWith("Write python code for: ", nextStart) or
        text.continuesWith("Write nim code for: ", nextStart) or
        (legacy and (text.continuesWith("Task: ", nextStart) or
                     text.continuesWith("Problem: ", nextStart))):
      return likelyBoundary
    if text.continuesWith("#!/", nextStart) or
        text.continuesWith("# -*- coding:", nextStart) or
        text.continuesWith("# Copyright", nextStart):
      return possibleBoundary
  else:
    var last = ending - 1
    while last >= 0 and text[last] in {'"', '\'', ')', ']'}: dec last
    if last < 0 or text[last] notin {'.', '!', '?'}: return noBoundary
    if text.continuesWith("Once upon a time", nextStart) or
        text.continuesWith("There once was ", nextStart):
      return likelyBoundary
    if text[nextStart] in {'A'..'Z', '"'}: return possibleBoundary

proc scanBoundaries(corpus: PackedCorpus, shardIndex, first, count, context: int,
                    domain: PackedDomain, tokenText: openArray[string],
                    matches: var array[BoundaryMatch, seq[EosBoundary]]) =
  let shard = corpus.streams[shardIndex]
  let source = shard.bytes.dataPtr
  var text = newStringOfCap(count * 3)
  var starts = newSeq[int](count)
  for i in 0 ..< count:
    let id = packedToken(source, first + i, corpus.bits)
    if id >= tokenText.len or tokenText[id].len == 0:
      raise newException(ValueError, "Invalid token ID in " & shard.name)
    starts[i] = text.len
    text.add(tokenText[id])

  var pos = 0
  while pos < text.len:
    if text[pos] != '\n':
      inc pos
      continue
    var ending = pos
    while ending > 0 and text[ending - 1] in {' ', '\t', '\r'}: dec ending
    var newlines = 0
    while pos < text.len and text[pos] in SeparatorBytes:
      if text[pos] == '\n': inc newlines
      inc pos
    if newlines < 2 or ending == 0 or pos == text.len or text[pos - 1] != '\n':
      continue
    let kind = matchBoundary(text, ending, pos, domain, corpus.legacy)
    if kind == noBoundary: continue
    # A boundary must align with actual token offsets. Never split a BPE token
    # or use the arbitrary start/end of a scan chunk as an EOS label.
    let left = starts.lowerBound(ending)
    let right = starts.lowerBound(pos)
    if left >= starts.len or right >= starts.len or starts[left] != ending or starts[right] != pos:
      continue
    let previousEnd = first + left
    let nextStart = first + right
    if min(context, previousEnd) >= max(1, context - (shard.tokens - nextStart)):
      matches[kind].add((shardIndex, previousEnd, nextStart))

proc findBoundaries(corpus: PackedCorpus, shards: openArray[int], context: int,
                    domain: PackedDomain, tokenText: openArray[string]): seq[EosBoundary] =
  var matches: array[BoundaryMatch, seq[EosBoundary]]
  for stream in shards:
    let shard = corpus.streams[stream]
    if shard.name in ["distill-tool-calls.bin", "syntax.bin"]: continue
    # Bound startup work and spread the scan across the shard. Hold offsets
    # only: the sampler reads tokens from the existing mmap each time.
    let chunks = min(EosScanChunks, (shard.tokens - 1) div EosChunkTokens + 1)
    let partition = shard.tokens div chunks
    for i in 0 ..< chunks:
      let first = i * partition
      let available = if i == chunks - 1: shard.tokens - first else: partition
      corpus.scanBoundaries(stream, first, min(EosChunkTokens, available), context,
                            domain, tokenText, matches)
  if matches[likelyBoundary].len > 0: move(matches[likelyBoundary])
  else: move(matches[possibleBoundary])

proc discoverEos*(corpus: PackedCorpus, context: int, decode: DecodeToken): EosCorpus =
  ## The flat corpus has no document index. Infer endings from its packed
  ## separators and recognizable text starts, in memory, within each split.
  var tokenText = newSeq[string](corpus.vocab)
  for id in 0 ..< corpus.vocab: tokenText[id] = decode(id)
  for domain in PackedDomain:
    result.train[domain] = corpus.findBoundaries(corpus.trainByDomain[domain], context,
                                                  domain, tokenText)
    result.validation[domain] = corpus.findBoundaries(corpus.validation[domain], context,
                                                       domain, tokenText)
  if result.train[packedCode].len == 0 and result.train[packedEnglish].len == 0:
    raise newException(ValueError, "No EOS boundaries found in the packed training shards")

proc eosWindow*(corpus: PackedCorpus, candidates: EosCandidates, domain: PackedDomain,
                context: int, rng: var Rand, ids, targets: var seq[int]): int =
  let available =
    if candidates[domain].len > 0: domain
    elif domain == packedCode: packedEnglish
    else: packedCode
  let choices = candidates[available]
  let boundary = choices[rng.rand(choices.high)]
  let shard = corpus.streams[boundary.stream]
  let source = shard.bytes.dataPtr
  let most = min(context, boundary.ending)
  let least = max(min(most, max(1, context div 2)), context - (shard.tokens - boundary.nextStart))
  let tail = rng.rand(least .. most)
  ids.setLen(context)
  targets.setLen(context)
  for i in 0 .. context:
    var id = corpus.vocab
    if i != tail:
      let index = if i < tail: boundary.ending - tail + i else: boundary.nextStart + (i - tail - 1)
      id = packedToken(source, index, corpus.bits)
      if id >= corpus.vocab:
        raise newException(ValueError, "Invalid token ID in " & shard.name)
    if i < context: ids[i] = id
    if i > 0: targets[i - 1] = id
  result = 1
