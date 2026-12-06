## test_nimformer.nim
## Full version: LinearPlusAttention (Linear++) + Mamba-2 SSD + the Spectron block
## (2-branch gated fusion) + NimformerModelSpectron (embed -> N blocks -> lm
## head) with FULL forward/backward for every component, plus a
## train() loop (Adam) and generate() (greedy/temperature) to run real training and
## inference, nothing left "for later".
##
## Shared conventions (like nimformer.nim): activations are always [B,T,C] or
## treated as [B*T, C] through Linear/LayerNorm. Every heavy op (matmul, add,
## sigmoid...) goes through backend.nim (beMatmul/beAdd/beSigmoid...) so it runs
## on the chosen backend (cpu/metal/cuda/opencl/vulkan), NEVER silently falling back
## to plain Nim loops for large ops.
##
## GPU-ONLY: when ctx is a GPU (isGpuCtx: Metal/Vulkan) EVERY computation of
## Linear++, Mamba2SSD, the Spectron block, loss and Adam runs on the GPU; a GPU error
## RAISES (gpuFail), it is NEVER silently recomputed on the CPU. The cpu* functions
## below are only reference versions for the CPU backend and
## for comparison tests. What is left on the host is data arrangement (splitting/joining
## per-head slices, since Tensor.data lives on the host), numerical checks,
## gradient clipping and APF quantization (customfloat has no GPU kernel yet).

import std/[math, random, strformat, os, strutils, json, tables]
import customfloat
import backend
import quant
import nimformer
import mamba2_ssm_gpu   # kernel GPU Linear++ train (forward+backward), runMicroVm, CE/Adam GPU
from fp4_gemv_vm import buildLinearPlusStepProgram   # Linear++ 1-token GPU kernel (same kernel as infer)
import fp4_gemv_vm as lpvm                            # lpvm.lpLayout(C, H): layout [proj|y|z|S]
import session_vm  # micro-kernel bytecode emitters for the Mamba2 SSD scan
import gpu_layers  # encodeEluPlus1 / encodeEluPlus1Backward for GPU-only Linear++  # Tensor, Linear, LayerNorm, FeedForward, Embedding, addT,
                   # transpose, flatten2D, newTensor, randnTensor,
                   # ApfAdamState, apfAdamStep, newLinear, newLayerNorm,
                   # newFeedForward, newEmbedding

# ═══════════════════════════════════════════════════════════════
# CONFIG - EDIT HERE, NO NEED TO DIG INTO main BELOW
# ═══════════════════════════════════════════════════════════════
const
  CFG_EMBED_DIM* = 64
  CFG_N_HEADS* = 4
  CFG_N_LAYERS* = 2
  CFG_FF_MULT* = 4
  CFG_SEQ_LEN* = 128
  CFG_BATCH_SIZE* = 32
  CFG_NUM_MERGES* = 500        # final vocab = 256 + merges (stops early when no pairs are left)
  CFG_N_STEPS* = 6_000        # demo training steps
  CFG_LR* = 3e-4'f32           # peak learning rate (reached at the end of warmup)
  CFG_MIN_LR* = 3e-5'f32       # floor of the cosine decay
  CFG_WARMUP_STEPS* = 300      # linear warmup; also replayed after every resume (Adam restarts)
  CFG_LR_DECAY_STEPS* = 30_000 # global step where the cosine decay reaches CFG_MIN_LR
  CFG_RESUME_LR* = 1e-4'f32    # peak of the cosine restarted for a run resumed past CFG_LR_DECAY_STEPS
  CFG_RESUME_MIN_LR* = 1e-5'f32 # floor of that restarted cosine, reached at the end of the run
  CFG_REQUANTIZE_EVERY* = 50   # see the explanation in trainStep below
  CFG_LOG_EVERY* = 100         # log the loss every N steps
  CFG_BPE_TRAIN_CHARS* = 300_000  # number of leading corpus chars used to train BPE
  CFG_CORPUS_PATH* = "test/spectron/databricks-dolly-15k.jsonl"
  CFG_CODE_CORPUS_PATHS* = [
    "test/spectron/nim_python_code_dataset_mega.jsonl",
    "test/spectron/python_code_dataset_1.jsonl",
    "test/spectron/python_code_dataset_2.jsonl",
    "test/spectron/python_code_dataset_3.jsonl",
    "test/spectron/python_code_dataset_4.jsonl",
    "test/spectron/python_code_dataset_5.jsonl",
  ]
  CFG_CODE_EXAMPLES_PER_FILE* = 4_000 # reservoir sample across each full JSONL
  CFG_GEN_MAX_NEW_TOKENS* = 40
  CFG_GEN_TEMPERATURE* = 0'f32
  CFG_GEN_PROMPT* = "When did Virgin Australia start operating?"
  CFG_CHECKPOINT_PATH* = "test/spectron/models/finetune_demo.nimq"
  DefaultSpectronCheckpoint* = "test/spectron/models/finetune.nimq"
  CFG_CHECKPOINT_EVERY* = 5    # save a checkpoint every N training steps

# ═══════════════════════════════════════════════════════════════
# GPU-ONLY: a GPU error -> raise, NOT recomputed on the CPU (this used to be
# warnFallbackOnce then cpuMamba2Forward/cpuLinearPlusForward).
# ═══════════════════════════════════════════════════════════════
proc gpuFail(what: string; backend: GpuBackend) {.noreturn.} =
  let detail = sessionGetLastError(backend)
  raise newException(CatchableError,
    "[test_nimformer] GPU " & what & " failed on " & $backend &
    (if detail.len > 0: ": " & detail else: "") & " (GPU-only: no CPU fallback)")

# ═══════════════════════════════════════════════════════════════
# SPECTRON'S OWN BPE TOKENIZER (byte-level BPE, trained on this
# project's own corpus - does NOT reuse the 32256-vocab model's tokenizer.json
# in nim_inference.nim, those are 2 entirely different models).
#
# Standard GPT-2 style byte-level BPE algorithm:
#   - 256 base tokens = the 256 byte values (0..255), which can always represent ANY
#     byte string (there is never an "unknown token").
#   - Repeat numMerges times: count the frequency of every adjacent token pair in the whole
#     corpus, pick the most frequent pair, merge it into 1 new token
#     id = 256 + step, record the rule (a,b)->newId in EXACT creation order.
#   - Encoding new text: start from raw bytes and apply the merge rules
#     in the trained order (this is the key to BPE decoding being
#     deterministic).
#   - Decode: unfold newId -> (a,b) -> ... -> raw bytes.
# ═══════════════════════════════════════════════════════════════
type
  BPETokenizer* = object
    ## A REAL GPT-2/Llama-style subword tokenizer (byte-level BPE + pre-tokenizer
    ## by words/numbers/punctuation), no longer "1 byte = 1 token":
    ##   1) byte-to-unicode: maps the 256 byte values to 256 ALWAYS printable
    ##      Unicode characters (the original GPT-2 bytes_to_unicode() algorithm - see
    ##      newGpt2ByteEncoder below) -> vocab/merges are readable STRINGS,
    ##      exported to tokenizer.json in the same format as real HF/tokenizers.
    ##   2) pre-tokenize: split text into pieces (words with a leading space,
    ##      numbers, punctuation, whitespace) BEFORE BPE - like the GPT-2 regex
    ##      (\p{L}+, \p{N}+, punctuation, ...) - so tokens never "jump"
    ##      across word/number/punctuation boundaries like raw whole-file BPE.
    ##   3) Real BPE merges only INSIDE each pre-token piece.
    vocab*: Table[string, int]        # subword string -> id
    id2tok*: seq[string]              # id -> subword string
    merges*: seq[(string, string)]    # in exact training order (rank = index)
    mergeRank*: Table[(string, string), int]
    byteEncoder*: array[256, string]  # raw byte -> unicode char (bytes_to_unicode)
    byteDecoder*: Table[string, int]  # unicode char -> raw byte (reverse direction)

  RawTokenRecord* = object
    ## One recoverable byte-level BPE token from the original corpus stream.
    id*: int
    corpusIndex*: int
    text*: string

  RawTokenWindow* = object
    ## A sampled contiguous input window. Its tokens are the exact inputs sent
    ## through both Linear++ attention and the Mamba2 parallel scan.
    step*: int
    batchRow*: int
    corpusStart*: int
    tokenCount*: int

  RawTokenBatch* = object
    ## Training tensors plus the raw-corpus spans that produced each row.
    ids*: seq[seq[int]]
    targets*: seq[seq[int]]
    windows*: seq[RawTokenWindow]

  RawTokenMemory* = object
    ## The complete encoded corpus and a per-run ledger of windows sampled from
    ## it. Raw token text is reconstructed losslessly from each BPE id on demand.
    tokenIds: seq[int]
    tokenizer: BPETokenizer
    windows*: seq[RawTokenWindow]

proc newGpt2ByteEncoder(): array[256, string] =
  ## Exactly bytes_to_unicode() in OpenAI GPT-2's original encoder.py: every
  ## "printable" byte (33..126, 161..172, 174..255) maps to itself, the
  ## remaining bytes (control chars, whitespace, ...) are moved to the unicode range
  ## 256.. so the vocab NEVER contains invisible/ambiguous characters.
  var bs: seq[int] = @[]
  for b in ord('!') .. ord('~'): bs.add(b)
  for b in 0xA1 .. 0xAC: bs.add(b)
  for b in 0xAE .. 0xFF: bs.add(b)
  var cs = bs
  var n = 0
  for b in 0 .. 255:
    if b notin bs:
      bs.add(b)
      cs.add(256 + n)
      inc n
  proc encodeCodepoint(cp: int): string =
    if cp < 0x80:
      result = $char(cp)
    else:
      # cp is always < 0x800 (n is at most ~68) so 2-byte UTF-8 is enough.
      result = newString(2)
      result[0] = char(0xC0 or (cp shr 6))
      result[1] = char(0x80 or (cp and 0x3F))
  for i in 0 ..< bs.len:
    result[bs[i]] = encodeCodepoint(cs[i])

proc isAsciiLetter(c: char): bool = c in {'a'..'z', 'A'..'Z'}
proc isAsciiDigit(c: char): bool = c in {'0'..'9'}
proc isAsciiSpace(c: char): bool = c in {' ', '\t', '\n', '\r'}

iterator bpePieces*(s: string): tuple[start, stop: int] =
  ## Rough split in the spirit of the GPT-2 regex
  ## ( 's| 't| 're| 've| 'm| 'll| 'd| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+ )
  ## hand-written as an ASCII scanner (enough for the demo, no Unicode regex
  ## library needed - bytes >=128 are treated as a single "letter"/punctuation depending
  ## on context, still encoded/decoded CORRECTLY thanks to the byte-level fallback later).
  var i = 0
  let n = s.len
  const contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
  while i < n:
    var matched = false
    if s[i] == '\'':
      for c in contractions:
        if s.continuesWith(c, i):
          yield (i, i + c.len)
          i += c.len
          matched = true
          break
    if matched: continue

    var start = i
    var hasLeadingSpace = false
    if s[i] == ' ' and i + 1 < n and not isAsciiSpace(s[i + 1]):
      hasLeadingSpace = true
      inc i

    if i < n and isAsciiLetter(s[i]):
      if not hasLeadingSpace: start = i
      while i < n and isAsciiLetter(s[i]): inc i
      yield (start, i)
    elif i < n and isAsciiDigit(s[i]):
      if not hasLeadingSpace: start = i
      while i < n and isAsciiDigit(s[i]): inc i
      yield (start, i)
    elif i < n and isAsciiSpace(s[i]):
      start = i
      while i < n and isAsciiSpace(s[i]):
        if i + 1 < n and s[i] == ' ' and not isAsciiSpace(s[i + 1]) and i > start:
          break   # leave 1 space as the "leading space" of the next piece
        inc i
      yield (start, i)
    elif i < n:
      if not hasLeadingSpace: start = i
      # 1 non-ascii/punctuation byte = 1 piece (safe for multi-byte UTF-8 and punctuation)
      inc i
      yield (start, i)

proc gpt2PreTokenize(s: string): seq[string] =
  for (start, stop) in bpePieces(s):
    result.add(s[start ..< stop])

proc toByteEncodedChars(enc: array[256, string], s: string): seq[string] =
  ## Each raw BYTE of the string (not each Unicode character) -> 1 "base
  ## character" in the byte-encoder table - this is the "byte-level" of GPT-2/Llama:
  ## it can always represent ANY byte string, no unknown token.
  result = newSeq[string](s.len)
  for i in 0 ..< s.len:
    result[i] = enc[uint8(s[i]).int]

proc bpeMergeWord(tokens: seq[string], mergeRank: Table[(string, string), int]): seq[string] =
  ## Standard HF-style BPE: repeatedly find the adjacent pair with the LOWEST RANK (created
  ## earliest in training) inside 1 pre-token and merge it, until no pair
  ## is in the merge table.
  var word = tokens
  while word.len > 1:
    var bestRank = int.high
    var bestIdx = -1
    for i in 0 ..< word.len - 1:
      let pair = (word[i], word[i + 1])
      if pair in mergeRank:
        let r = mergeRank[pair]
        if r < bestRank:
          bestRank = r
          bestIdx = i
    if bestIdx < 0: break
    var newWord = newSeqOfCap[string](word.len - 1)
    var i = 0
    while i < word.len:
      if i == bestIdx:
        newWord.add(word[i] & word[i + 1])
        i += 2
      else:
        newWord.add(word[i])
        inc i
    word = newWord
  result = word

proc trainBPE*(corpusText: string, numMerges: int): BPETokenizer =
  result.byteEncoder = newGpt2ByteEncoder()
  result.byteDecoder = initTable[string, int]()
  for b in 0 .. 255: result.byteDecoder[result.byteEncoder[b]] = b

  # pre-tokenize once, keeping the seq[seq[string]] form (each pre-token is
  # a seq of byte-encoded chars) so adjacent pairs are counted ONLY within each
  # pre-token (never merging across word/number/punctuation boundaries).
  let pretoks = gpt2PreTokenize(corpusText)
  var words = newSeq[seq[string]](pretoks.len)
  for i, pt in pretoks:
    words[i] = toByteEncodedChars(result.byteEncoder, pt)

  var merges: seq[(string, string)] = @[]
  var mergeRank = initTable[(string, string), int]()

  for step in 0 ..< numMerges:
    var counts = initTable[(string, string), int]()
    for w in words:
      for i in 0 ..< w.len - 1:
        let p = (w[i], w[i + 1])
        counts[p] = counts.getOrDefault(p, 0) + 1
    if counts.len == 0: break
    var bestPair: (string, string) = ("", "")
    var bestCount = 0
    for p, c in counts:
      if c > bestCount:
        bestCount = c
        bestPair = p
    if bestCount < 2: break

    merges.add(bestPair)
    mergeRank[bestPair] = merges.len - 1
    let merged = bestPair[0] & bestPair[1]
    for wi in 0 ..< words.len:
      var w = words[wi]
      if w.len < 2: continue
      var newW = newSeqOfCap[string](w.len)
      var i = 0
      while i < w.len:
        if i < w.len - 1 and w[i] == bestPair[0] and w[i + 1] == bestPair[1]:
          newW.add(merged)
          i += 2
        else:
          newW.add(w[i])
          inc i
      words[wi] = newW

  result.merges = merges
  result.mergeRank = mergeRank

  # Build the vocab: the 256 base bytes first (in byte order 0..255), then
  # each merge (256+step) - exactly the GPT-2/Llama convention.
  result.id2tok = newSeq[string](256 + merges.len)
  result.vocab = initTable[string, int]()
  for b in 0 .. 255:
    result.id2tok[b] = result.byteEncoder[b]
    result.vocab[result.byteEncoder[b]] = b
  for step, (a, b) in merges:
    let tokStr = a & b
    let id = 256 + step
    result.id2tok[id] = tokStr
    result.vocab[tokStr] = id

proc vocabSize*(tok: BPETokenizer): int = tok.id2tok.len

proc encodeBpePiece*(tok: BPETokenizer, text: string): seq[int] =
  let baseChars = toByteEncodedChars(tok.byteEncoder, text)
  for piece in bpeMergeWord(baseChars, tok.mergeRank):
    if piece in tok.vocab:
      result.add(tok.vocab[piece])
    else:
      for base in baseChars:
        result.add(tok.vocab.getOrDefault(base, 0))

proc encodeBPE*(tok: BPETokenizer, s: string): seq[int] =
  for (start, stop) in bpePieces(s):
    result.add(tok.encodeBpePiece(s[start ..< stop]))

proc decodeBPEStr*(tok: BPETokenizer, ids: seq[int]): string =
  var unicodeStr = ""
  for id in ids:
    if id >= 0 and id < tok.id2tok.len:
      unicodeStr.add(tok.id2tok[id])
  # unicodeStr is now a string of byte-encoded chars (each char = 1-2 UTF-8 bytes
  # representing 1 original byte) - decode back to the original bytes and join into a string.
  var outBytes: seq[uint8] = @[]
  var i = 0
  while i < unicodeStr.len:
    let c0 = uint8(unicodeStr[i])
    var glyph: string
    if c0 < 0x80:
      glyph = $unicodeStr[i]
      inc i
    else:
      glyph = unicodeStr[i .. i + 1]
      i += 2
    if glyph in tok.byteDecoder:
      outBytes.add(uint8(tok.byteDecoder[glyph]))
  result = newString(outBytes.len)
  for k in 0 ..< outBytes.len: result[k] = char(outBytes[k])

proc decodeBPE*(tok: BPETokenizer, ids: seq[int]): seq[uint8] =
  let s = decodeBPEStr(tok, ids)
  result = newSeq[uint8](s.len)
  for i in 0 ..< s.len: result[i] = uint8(s[i])

proc newRawTokenMemory*(tok: BPETokenizer, tokenIds: sink seq[int]): RawTokenMemory =
  ## Keep the full tokenized corpus as the source for training windows. The
  ## tokenizer is retained so a stored id can be inspected as its raw byte
  ## piece without duplicating decoded strings for every corpus occurrence.
  result.tokenIds = tokenIds
  result.tokenizer = tok
  result.windows = @[]

proc tokenCount*(memory: RawTokenMemory): int = memory.tokenIds.len

proc rawTokenAt*(memory: RawTokenMemory, corpusIndex: int): RawTokenRecord =
  ## Recover one original BPE token and its corpus position. `text` contains
  ## the token's exact decoded bytes; an individual BPE piece can end midway
  ## through a multi-byte UTF-8 character, just as in the source stream.
  doAssert corpusIndex >= 0 and corpusIndex < memory.tokenIds.len,
    "raw token memory corpus index is out of range"
  let id = memory.tokenIds[corpusIndex]
  result = RawTokenRecord(id: id, corpusIndex: corpusIndex,
    text: decodeBPEStr(memory.tokenizer, @[id]))

proc rawTokensForWindow*(memory: RawTokenMemory,
                         window: RawTokenWindow): seq[RawTokenRecord] =
  ## Materialize the raw token records for a sampled attention/scan window.
  doAssert window.corpusStart >= 0 and window.tokenCount >= 0 and
    window.corpusStart + window.tokenCount <= memory.tokenIds.len,
    "raw token window is outside the corpus memory"
  result = newSeqOfCap[RawTokenRecord](window.tokenCount)
  for i in 0 ..< window.tokenCount:
    result.add(memory.rawTokenAt(window.corpusStart + i))

proc rawTextForWindow*(memory: RawTokenMemory,
                       window: RawTokenWindow): string =
  ## Reconstruct the complete UTF-8 byte sequence for one sampled window.
  doAssert window.corpusStart >= 0 and window.tokenCount >= 0 and
    window.corpusStart + window.tokenCount <= memory.tokenIds.len,
    "raw token window is outside the corpus memory"
  var ids = newSeq[int](window.tokenCount)
  for i in 0 ..< window.tokenCount:
    ids[i] = memory.tokenIds[window.corpusStart + i]
  result = decodeBPEStr(memory.tokenizer, ids)

proc sampleRawTokenBatch*(memory: var RawTokenMemory, B, T, step: int,
                          rng: var Rand): RawTokenBatch =
  ## Sample next-token windows through RawTokenMemory and record every input
  ## span. The resulting `ids` are consumed unchanged by Spectron's Linear++
  ## attention and Mamba2 parallel-scan branches.
  doAssert B > 0 and T > 0, "raw token batch dimensions must be positive"
  doAssert memory.tokenIds.len > T + 1,
    "raw token corpus is too short for the requested sequence length"
  result.ids = newSeq[seq[int]](B)
  result.targets = newSeq[seq[int]](B)
  result.windows = newSeqOfCap[RawTokenWindow](B)
  for b in 0 ..< B:
    let start = rng.rand(memory.tokenIds.len - T - 1)
    let window = RawTokenWindow(step: step, batchRow: b,
      corpusStart: start, tokenCount: T)
    memory.windows.add(window)
    result.windows.add(window)
    result.ids[b] = newSeq[int](T)
    result.targets[b] = newSeq[int](T)
    for t in 0 ..< T:
      result.ids[b][t] = memory.tokenIds[start + t]
      result.targets[b][t] = memory.tokenIds[start + t + 1]

proc saveBPE*(tok: BPETokenizer, path: string) =
  ## Saves EXACTLY the real HF/tokenizers tokenizer.json schema (BPE model):
  ## {"vocab_size", "vocab": {token_string: id}, "merges": ["a b", ...]}.
  ## export_to_nimq.py also exports this exact schema (see the change there) so
  ## the 2 sides are compatible and can load each other's files.
  var vocabJson = newJObject()
  for k, v in tok.vocab: vocabJson[k] = %v
  var mergesJson = newJArray()
  for (a, b) in tok.merges: mergesJson.add(%(a & " " & b))
  let j = %*{"vocab_size": tok.vocabSize, "vocab": vocabJson, "merges": mergesJson}
  writeFile(path, pretty(j))

proc loadBPE*(path: string): BPETokenizer =
  result.byteEncoder = newGpt2ByteEncoder()
  result.byteDecoder = initTable[string, int]()
  for b in 0 .. 255: result.byteDecoder[result.byteEncoder[b]] = b

  let j = parseJson(readFile(path))
  result.vocab = initTable[string, int]()
  var maxId = -1
  for k, v in j["vocab"].pairs:
    let id = v.getInt()
    result.vocab[k] = id
    if id > maxId: maxId = id
  result.id2tok = newSeq[string](maxId + 1)
  for k, id in result.vocab: result.id2tok[id] = k

  result.merges = @[]
  result.mergeRank = initTable[(string, string), int]()
  for m in j["merges"]:
    let parts = m.getStr().split(' ', 1)
    let pair = (parts[0], parts[1])
    result.merges.add(pair)
    result.mergeRank[pair] = result.merges.len - 1

const BPE_TOKENIZER_PATH = "test/spectron/models/spectron_bpe_tokenizer.json"

proc getOrTrainBPE*(corpusText: string, numMerges: int): BPETokenizer =
  ## If already trained (the file exists), reload it for speed/consistency
  ## across runs; otherwise train a new one on `corpusText` and save it to
  ## `spectron_bpe_tokenizer.json` (Spectron's own file, a real
  ## GPT-2/Llama-style BPE schema, NOT the old fake byte-identity table,
  ## and it does NOT touch the tokenizer.json of other models in the repo).
  if fileExists(BPE_TOKENIZER_PATH):
    result = loadBPE(BPE_TOKENIZER_PATH)
  else:
    result = trainBPE(corpusText, numMerges)
    saveBPE(result, BPE_TOKENIZER_PATH)


# ═══════════════════════════════════════════════════════════════
# LINEAR++ ATTENTION (causal linear attention, feature map elu(x)+1)
# ═══════════════════════════════════════════════════════════════
## Idea (Katharopoulos et al., "Transformers are RNNs"): instead of
## softmax(QK^T)V, use the feature map phi(x) = elu(x)+1 (always >0) and then:
##   S[i,j]   = phi(Q)_i . phi(K)_j          (j<=i, causal)
##   Num[i]   = sum_{j<=i} S[i,j] * V[j]
##   Den[i]   = sum_{j<=i} S[i,j]
##   Out[i]   = Num[i] / (Den[i] + eps)
## Written as a [T,T] "quadratic form" exactly like Mamba2SSD below (causal
## mask a=1, NO decay) - shares a code path and is verifiable,
## no separate kernel/scan needed. Forward+backward are both closed-form, no
## hidden parameters (fixed feature map, nothing learned besides the Q/K/V/out projections).

const LP_EPS = 1e-6'f32

proc eluPlus1(x: float32): float32 =
  if x > 0'f32: x + 1'f32
  else: exp(x)

proc eluPlus1Grad(x: float32): float32 =
  ## d/dx [elu(x)+1]: 1 if x>0, exp(x) if x<=0 (matches the forward above).
  if x > 0'f32: 1'f32
  else: exp(x)

proc applyFeatureMap(x: seq[float32]): seq[float32] =
  result = newSeq[float32](x.len)
  for i in 0 ..< x.len: result[i] = eluPlus1(x[i])

proc applyFeatureMapGpu(ctx: Backend; x: seq[float32]): seq[float32] =
  ## GPU JIT feature map for Linear++ training (no CPU loop).
  let n = x.len
  var hIn = sessionUpload(ctx.kind.toByby(), x)
  var hOut = sessionAllocScratch(ctx.kind.toByby(), n)
  encodeEluPlus1(ctx, hIn, hOut, n)
  result = sessionRead(ctx.kind.toByby(), hOut, n)
  sessionFree(ctx.kind.toByby(), hIn)
  sessionFree(ctx.kind.toByby(), hOut)

proc cpuLinearPlusForward*(qData, kData, vData: seq[float32], B, H, T, D: int):
    tuple[outData, qf, kf, den: seq[float32]] =
  ## CPU reference (used by existing callers without ctx).
  result.qf = applyFeatureMap(qData)
  result.kf = applyFeatureMap(kData)
  result.den = newSeq[float32](B * T * H)
  let C = H * D
  result.outData = newSeq[float32](B * T * C)
  template idx(b, t, h, d: int): int = b * T * C + t * C + h * D + d
  template dIdx(b, t, h: int): int = b * T * H + t * H + h
  for h in 0 ..< H:
    for b in 0 ..< B:
      for i in 0 ..< T:
        var den = 0'f32
        var num = newSeq[float32](D)
        for j in 0 .. i:
          var score = 0'f32
          for d in 0 ..< D:
            score += result.qf[idx(b, i, h, d)] * result.kf[idx(b, j, h, d)]
          den += score
          for d in 0 ..< D:
            num[d] += score * vData[idx(b, j, h, d)]
        result.den[dIdx(b, i, h)] = den
        let invDen = 1'f32 / (den + LP_EPS)
        for d in 0 ..< D:
          result.outData[idx(b, i, h, d)] = num[d] * invDen

proc cpuLinearPlusBackward*(qData, kData, vData, qf, kf, den, dOutData: seq[float32],
                            B, H, T, D: int): tuple[dQ, dK, dV: seq[float32]] =
  let C = H * D
  result.dQ = newSeq[float32](B * T * C)
  result.dK = newSeq[float32](B * T * C)
  result.dV = newSeq[float32](B * T * C)
  var dQf = newSeq[float32](B * T * C)
  var dKf = newSeq[float32](B * T * C)
  template idx(b, t, h, d: int): int = b * T * C + t * C + h * D + d
  template dIdx(b, t, h: int): int = b * T * H + t * H + h
  for h in 0 ..< H:
    for b in 0 ..< B:
      # Step 1: rebuild Num[i] (needed for dDen), then propagate the gradient over i,j.
      for i in 0 ..< T:
        let denI = den[dIdx(b, i, h)]
        let invDen = 1'f32 / (denI + LP_EPS)
        var numI = newSeq[float32](D)
        for j in 0 .. i:
          var score = 0'f32
          for d in 0 ..< D:
            score += qf[idx(b, i, h, d)] * kf[idx(b, j, h, d)]
          for d in 0 ..< D:
            numI[d] += score * vData[idx(b, j, h, d)]

        # dOut_i -> dNum_i, dDen_i
        var dDotNumDOut = 0'f32   # dOut_i . Num_i (used for dDen)
        for d in 0 ..< D:
          dDotNumDOut += dOutData[idx(b, i, h, d)] * numI[d]
        let dDen = -dDotNumDOut * invDen * invDen

        for j in 0 .. i:
          var score = 0'f32
          for d in 0 ..< D:
            score += qf[idx(b, i, h, d)] * kf[idx(b, j, h, d)]
          # dScore from the Num branch: dNum_i . V_j ; from the Den branch: dDen (same for every j<=i)
          var dScoreNum = 0'f32
          for d in 0 ..< D:
            dScoreNum += (dOutData[idx(b, i, h, d)] * invDen) * vData[idx(b, j, h, d)]
          let dScore = dScoreNum + dDen
          # dV_j += score * dNum_i
          for d in 0 ..< D:
            result.dV[idx(b, j, h, d)] += score * (dOutData[idx(b, i, h, d)] * invDen)
          # S[i,j] = qf_i . kf_j
          for d in 0 ..< D:
            dQf[idx(b, i, h, d)] += dScore * kf[idx(b, j, h, d)]
            dKf[idx(b, j, h, d)] += dScore * qf[idx(b, i, h, d)]

  # dQf/dKf -> dQ/dK through the derivative of the elu(x)+1 feature map
  for i in 0 ..< dQf.len:
    result.dQ[i] = dQf[i] * eluPlus1Grad(qData[i])
    result.dK[i] = dKf[i] * eluPlus1Grad(kData[i])

type
  LinearPlusAttention* = object
    nHeads*, headDim*, embedDim*: int
    qkvProj*: Linear   # x -> [Q|K|V], each part embedDim
    outProj*: Linear
    useSession*: bool  # kept for API compatibility; a GPU ctx ALWAYS runs on the GPU
                        # (no CPU path any more when useSession=false).

proc newLinearPlusAttention*(embedDim, nHeads: int, useSession: bool = true;
                            initializeWeights = true): LinearPlusAttention =
  assert embedDim mod nHeads == 0
  result.embedDim = embedDim
  result.nHeads = nHeads
  result.headDim = embedDim div nHeads
  result.qkvProj = newLinear(embedDim, 3 * embedDim, initializeWeights)
  result.outProj = newLinear(embedDim, embedDim, initializeWeights)
  result.useSession = useSession

# Incremental state for causal Linear++ attention.
# This is the exact associative form of:
#   S_t = sum_{j<=t} phi(K_j) outer V_j
#   z_t = sum_{j<=t} phi(K_j)
#   y_t = phi(Q_t) S_t / (phi(Q_t) dot z_t + eps)
# It is mathematically equivalent to the causal quadratic reference above,
# but O(H*D*D) work and O(H*D*D + H*D) state per token instead of O(T^2).
type
  LinearPlusAttentionState* = object
    ## S[h,dq,dv], row-major, then z[h,dq].
    kv*: seq[float32]
    z*: seq[float32]
    nHeads*: int
    headDim*: int

proc newLinearPlusAttentionState*(m: LinearPlusAttention): LinearPlusAttentionState =
  result.nHeads = m.nHeads
  result.headDim = m.headDim
  result.kv = newSeq[float32](m.nHeads * m.headDim * m.headDim)
  result.z = newSeq[float32](m.nHeads * m.headDim)

proc reset*(s: var LinearPlusAttentionState) =
  for i in 0 ..< s.kv.len: s.kv[i] = 0'f32
  for i in 0 ..< s.z.len: s.z[i] = 0'f32

proc forwardLinearPlusStep*(m: LinearPlusAttention,
                            x: Tensor,
                            state: var LinearPlusAttentionState,
                            ctx: Backend): Tensor =
  ## One-token causal Linear++ step. No T*T score/mask is constructed.
  ## x must be [1,1,C]. Q/K/V projection still uses the normal GPU-resident
  ## Linear path; only the small recurrent attention state is updated here.
  doAssert x.data.len == m.embedDim, "Linear++ step requires exactly one token"
  doAssert state.nHeads == m.nHeads and state.headDim == m.headDim,
    "Linear++ attention state does not match model"

  let proj = m.qkvProj.forward(x, ctx)
  let C = m.embedDim
  let D = m.headDim
  let H = m.nHeads

  var y = newTensor(@[1, 1, C])
  if isGpuCtx(ctx):
    # GPU: uses the infer Linear++ step kernel itself (buildLinearPlusStepProgram, 1 TG/head,
    # D lanes) on the buffer [proj | y | z | S]; state host <-> GPU each step.
    let lay = lpvm.lpLayout(C, H)
    var buf = newSeq[float32](lay.total)
    buf.blit(lay.offProj, proj.data, 0, 3 * C)
    buf.blit(lay.offZ, state.z, 0, H * D)
    buf.blit(lay.offS, state.kv, 0, H * D * D)
    if not runMicroVm(ctx, buildLinearPlusStepProgram(lay, LP_EPS), buf, H * D, 16,
                      "lp_step_host_" & $H & "_" & $C, tgSize = D):
      gpuFail("Linear++ step", ctx.kind.toByby())
    y.data = buf[lay.offY ..< lay.offY + C]
    state.z = buf[lay.offZ ..< lay.offZ + H * D]
    state.kv = buf[lay.offS ..< lay.offS + H * D * D]
    return m.outProj.forward(y, ctx)
  let qBase = 0
  let kBase = C
  let vBase = 2 * C
  # Reuse these buffers across heads: no per-head heap allocation in decode.
  var qf = newSeq[float32](C)
  var kf = newSeq[float32](C)

  for h in 0 ..< H:
    let qOff = h * D
    let kvBase = h * D * D
    let zBase = h * D

    # phi(Q), phi(K) = ELU(x)+1. Update the causal sufficient statistics
    # before reading them, so the current token can attend to itself.
    for d in 0 ..< D:
      qf[qOff + d] = eluPlus1(proj.data[qBase + qOff + d])
      kf[qOff + d] = eluPlus1(proj.data[kBase + qOff + d])
      state.z[zBase + d] += kf[qOff + d]

    # S += phi(K)^T outer V.
    for dq in 0 ..< D:
      let kval = kf[qOff + dq]
      let row = kvBase + dq * D
      for dv in 0 ..< D:
        state.kv[row + dv] += kval * proj.data[vBase + qOff + dv]

    # O = Q S / (Q z + eps).
    var den = 0'f32
    for dq in 0 ..< D:
      den += qf[qOff + dq] * state.z[zBase + dq]
    let invDen = 1'f32 / (den + LP_EPS)

    for dv in 0 ..< D:
      var num = 0'f32
      for dq in 0 ..< D:
        num += qf[qOff + dq] * state.kv[kvBase + dq * D + dv]
      y.data[qOff + dv] = num * invDen

  result = m.outProj.forward(y, ctx)

proc splitQKV*(proj: Tensor, B, T, C: int): tuple[q, k, v: seq[float32]] =
  result.q = newSeq[float32](B * T * C)
  result.k = newSeq[float32](B * T * C)
  result.v = newSeq[float32](B * T * C)
  for b in 0 ..< B:
    let baseIn = b * T * 3 * C
    let baseOut = b * T * C
    for t in 0 ..< T:
      for c in 0 ..< C:
        result.q[baseOut + t * C + c] = proj.data[baseIn + t * 3 * C + c]
        result.k[baseOut + t * C + c] = proj.data[baseIn + t * 3 * C + C + c]
        result.v[baseOut + t * C + c] = proj.data[baseIn + t * 3 * C + 2 * C + c]

proc forwardLinearPlus*(m: LinearPlusAttention, x: Tensor, ctx: Backend): Tensor =
  let B = x.shape[0]; let T = x.shape[1]; let C = x.shape[2]
  assert C == m.embedDim
  let proj = m.qkvProj.forward(x, ctx)
  var y = newTensor(@[B, T, C])
  if isGpuCtx(ctx):
    # GPU micro-kernel (train_gpu_vm): phi + causal Linear++ in 1 session.
    y.data = linearPlusForwardGpu(ctx, proj.data, B, T, m.nHeads, m.headDim)
  else:
    let (qData, kData, vData) = splitQKV(proj, B, T, C)
    let (outData, _, _, _) = cpuLinearPlusForward(qData, kData, vData, B, m.nHeads, T, m.headDim)
    y.data = outData
  result = m.outProj.forward(y, ctx)

proc forwardLinearPlusSession*(m: LinearPlusAttention, x: Tensor, ctx: Backend): Tensor =
  ## Linear++ forward for INFERENCE (jamba_hybrid/lora). GPU: the SAME micro-kernel
  ## as forwardLinearPlus (linearPlusForwardGpu: phi(x)=elu+1, causal scan,
  ## normalising division - all in 1 GPU session). This used to compute phi and
  ## the division on the CPU, split per-head slices, and fall back to cpuLinearPlusForward
  ## when the session failed; now a GPU error -> raise. Non-GPU backends: the reference version.
  let B = x.shape[0]; let T = x.shape[1]; let C = x.shape[2]
  assert C == m.embedDim
  let proj = m.qkvProj.forward(x, ctx)
  var y = newTensor(@[B, T, C])
  if isGpuCtx(ctx):
    y.data = linearPlusForwardGpu(ctx, proj.data, B, T, m.nHeads, m.headDim)
  else:
    let (qData, kData, vData) = splitQKV(proj, B, T, C)
    y.data = cpuLinearPlusForward(qData, kData, vData, B, m.nHeads, T, m.headDim).outData
  result = m.outProj.forward(y, ctx)

proc backwardLinearPlus*(m: LinearPlusAttention, x: Tensor, dOut: Tensor, ctx: Backend): tuple[
    dX, dQkvW, dQkvB, dOutW, dOutB: Tensor] =
  let B = x.shape[0]; let T = x.shape[1]; let C = x.shape[2]
  let proj = m.qkvProj.forward(x, ctx)
  var y = newTensor(@[B, T, C])
  var dProj = newTensor(proj.shape)
  var dOutP: tuple[dX, dW, dB: Tensor]
  if isGpuCtx(ctx):
    # GPU: rebuilt forward + 2-pass backward in 1 session. outProj.backward needs y
    # so the forward runs first (1 session), then the backward (1 session, rebuilding phi/y itself).
    y.data = linearPlusForwardGpu(ctx, proj.data, B, T, m.nHeads, m.headDim)
    dOutP = m.outProj.backward(y, dOut, ctx)
    dProj.data = linearPlusBackwardGpu(ctx, proj.data, dOutP.dX.data, B, T, m.nHeads, m.headDim)
  else:
    let (qData, kData, vData) = splitQKV(proj, B, T, C)
    let (outData, qf, kf, den) = cpuLinearPlusForward(qData, kData, vData, B, m.nHeads, T, m.headDim)
    y.data = outData
    dOutP = m.outProj.backward(y, dOut, ctx)
    let dY = dOutP.dX.data
    let (dQ, dK, dV) = cpuLinearPlusBackward(qData, kData, vData, qf, kf, den, dY,
                                              B, m.nHeads, T, m.headDim)
    for b in 0 ..< B:
      let baseIn = b * T * 3 * C
      let baseOut = b * T * C
      for t in 0 ..< T:
        for c in 0 ..< C:
          dProj.data[baseIn + t * 3 * C + c]         = dQ[baseOut + t * C + c]
          dProj.data[baseIn + t * 3 * C + C + c]     = dK[baseOut + t * C + c]
          dProj.data[baseIn + t * 3 * C + 2 * C + c] = dV[baseOut + t * C + c]

  let dQkvP = m.qkvProj.backward(x, dProj, ctx)
  result = (dQkvP.dX, dQkvP.dW, dQkvP.dB, dOutP.dW, dOutP.dB)

# ═══════════════════════════════════════════════════════════════
# LINEAR++ TRANSFORMER BLOCK (Pre-LN, same shape as TransformerBlock)
# ═══════════════════════════════════════════════════════════════
type
  TransformerBlockLinearPP* = object
    attn*: LinearPlusAttention
    ff*: FeedForward
    ln1*, ln2*: LayerNorm

proc newTransformerBlockLinearPP*(embedDim, nHeads, ffMult: int, useSession: bool = true): TransformerBlockLinearPP =
  result.attn = newLinearPlusAttention(embedDim, nHeads, useSession)
  result.ff = newFeedForward(embedDim, ffMult)
  result.ln1 = newLayerNorm(embedDim)
  result.ln2 = newLayerNorm(embedDim)

proc forward*(blk: TransformerBlockLinearPP, x: Tensor, ctx: Backend): Tensor =
  let x1 = blk.ln1.forward(x, ctx)
  let attnOut = forwardLinearPlus(blk.attn, x1, ctx)
  let x2 = addT(ctx, x, attnOut)
  let x3 = blk.ln2.forward(x2, ctx)
  let ffOut = blk.ff.forward(x3, ctx)
  result = addT(ctx, x2, ffOut)

proc backward*(blk: TransformerBlockLinearPP, x: Tensor, dOut: Tensor, ctx: Backend): tuple[
    dX, dAttnQkvW, dAttnQkvB, dAttnOutW, dAttnOutB,
    dFf1W, dFf1B, dFf2W, dFf2B,
    dLn1G, dLn1B, dLn2G, dLn2B: Tensor] =
  let x1 = blk.ln1.forward(x, ctx)
  let attnOut = forwardLinearPlus(blk.attn, x1, ctx)
  let x2 = addT(ctx, x, attnOut)
  let x3 = blk.ln2.forward(x2, ctx)

  let dFF = blk.ff.backward(x3, dOut, ctx)
  let dLN2 = blk.ln2.backward(x2, dFF.dX, ctx)
  let dX2Total = addT(ctx, dLN2.dX, dOut)     # residual x2 = x + attnOut

  let dAttn = backwardLinearPlus(blk.attn, x1, dX2Total, ctx)
  let dLN1 = blk.ln1.backward(x, dAttn.dX, ctx)
  let dX0 = addT(ctx, dLN1.dX, dX2Total)      # original residual

  result = (
    dX0,
    dAttn.dQkvW, dAttn.dQkvB, dAttn.dOutW, dAttn.dOutB,
    dFF.dFc1W, dFF.dFc1B, dFF.dFc2W, dFF.dFc2B,
    dLN1.dGamma, dLN1.dBeta, dLN2.dGamma, dLN2.dBeta
  )

# ═══════════════════════════════════════════════════════════════
# MAMBA-2 SSD - DÙNG SESSION MATMUL (KHÔNG SCAN, KHÔNG KERNEL MỚI)
# ═══════════════════════════════════════════════════════════════

proc buildDecayMask(T: int, a: float32): seq[float32] =
  ## L[i,j] = a^(i-j) if i>=j, else 0.
  result = newSeq[float32](T * T)
  for i in 0 ..< T:
    var v = 1'f32
    for j in countdown(i, 0):
      result[i * T + j] = v
      v *= a

proc cpuMamba2Forward*(xgData, bData, cData: seq[float32], B, H, T, D: int,
                       aVals: seq[float32]): seq[float32] =
  let C = H * D
  result = newSeq[float32](B * T * C)
  template idx(b, t, h, d: int): int = b * T * C + t * C + h * D + d
  for h in 0 ..< H:
    let mask = buildDecayMask(T, aVals[h])
    for b in 0 ..< B:
      for i in 0 ..< T:
        for j in 0 .. i:
          let w = mask[i * T + j]
          if w == 0'f32: continue
          var score = 0'f32
          for d in 0 ..< D:
            score += cData[idx(b, i, h, d)] * bData[idx(b, j, h, d)]
          score *= w
          for d in 0 ..< D:
            result[idx(b, i, h, d)] += score * xgData[idx(b, j, h, d)]

proc cpuMamba2Backward*(xgData, bData, cData, dOutData: seq[float32], B, H, T, D: int,
                        aVals: seq[float32]): tuple[dXg, dB, dC: seq[float32]] =
  let C = H * D
  result.dXg = newSeq[float32](B * T * C)
  result.dB = newSeq[float32](B * T * C)
  result.dC = newSeq[float32](B * T * C)
  template idx(b, t, h, d: int): int = b * T * C + t * C + h * D + d
  for h in 0 ..< H:
    let mask = buildDecayMask(T, aVals[h])
    for b in 0 ..< B:
      for i in 0 ..< T:
        for j in 0 .. i:
          let w = mask[i * T + j]
          if w == 0'f32: continue
          var cb = 0'f32
          for d in 0 ..< D:
            cb += cData[idx(b, i, h, d)] * bData[idx(b, j, h, d)]
          var dScore = 0'f32
          for d in 0 ..< D:
            dScore += dOutData[idx(b, i, h, d)] * xgData[idx(b, j, h, d)]
          dScore *= w
          for d in 0 ..< D:
            result.dXg[idx(b, j, h, d)] += (cb * w) * dOutData[idx(b, i, h, d)]
            result.dC[idx(b, i, h, d)] += dScore * bData[idx(b, j, h, d)]
            result.dB[idx(b, j, h, d)] += dScore * cData[idx(b, i, h, d)]

type
  Mamba2SSD* = object
    nHeads*, headDim*, embedDim*: int
    inProj*: Linear
    outProj*: Linear
    aVals*: seq[float32]
    useSession*: bool

proc newMamba2SSD*(embedDim, nHeads: int, useSession: bool = true): Mamba2SSD =
  assert embedDim mod nHeads == 0
  result.embedDim = embedDim
  result.nHeads = nHeads
  result.headDim = embedDim div nHeads
  result.inProj = newLinear(embedDim, 4 * embedDim)
  result.outProj = newLinear(embedDim, embedDim)
  result.aVals = newSeq[float32](nHeads)
  for h in 0 ..< nHeads:
    result.aVals[h] = 0.7'f32 + 0.28'f32 * (float32(h) / float32(max(nHeads - 1, 1)))
  result.useSession = useSession

proc splitXgBC(proj: Tensor, B, T, C: int): tuple[xg, b, c, gate: seq[float32]] =
  result.xg = newSeq[float32](B * T * C)
  result.b = newSeq[float32](B * T * C)
  result.c = newSeq[float32](B * T * C)
  result.gate = newSeq[float32](B * T * C)
  for bb in 0 ..< B:
    let baseIn = bb * T * 4 * C
    let baseOut = bb * T * C
    for t in 0 ..< T:
      for cc in 0 ..< C:
        result.xg[baseOut + t * C + cc]   = proj.data[baseIn + t * 4 * C + cc]
        result.b[baseOut + t * C + cc]    = proj.data[baseIn + t * 4 * C + C + cc]
        result.c[baseOut + t * C + cc]    = proj.data[baseIn + t * 4 * C + 2 * C + cc]
        result.gate[baseOut + t * C + cc] = proj.data[baseIn + t * 4 * C + 3 * C + cc]

# The SSD above, y_i = sum_{j<=i} a^(i-j) (C_i . B_j) xg_j, is a decayed linear
# recurrence, so the GPU runs it as a scan over t with a D x D state per (b, h):
#   S_t = a S_{t-1} + B_t (x) xg_t,          y_t  = C_t S_t
#   R_t = a R_{t+1} + C_t (x) dY_t,          dXg_t = B_t R_t,  dB_t = R_t xg_t
#   dC_t = S_t dY_t
# Every (b, h) runs in the same dispatch, so a call is one GPU session instead
# of one session per (b, h).
type
  SsdLay = object
    B, T, H, D, C, BT: int
    proj, a, y, dY, dXbc: int     ## proj = [BT, 4C] (xg | B | C | gate); dXbc = [BT, 3C]
    sF, sC, rB, rX: int           ## scan state, one D-vector per thread, starts at 0
    total: int

proc ssdLayout(B, T, H, D: int; backward: bool): SsdLay =
  var L = SsdLay(B: B, T: T, H: H, D: D, C: H * D, BT: B * T)
  var o = 0
  template take(f: untyped; n: int) =
    f = o; o += n
  let states = B * L.C * D
  take(L.proj, L.BT * 4 * L.C)
  take(L.a, H)
  if backward:
    take(L.dY, L.BT * L.C); take(L.dXbc, L.BT * 3 * L.C)
    take(L.sC, states); take(L.rB, states); take(L.rX, states)
  else:
    take(L.y, L.BT * L.C); take(L.sF, states)
  L.total = o
  result = L

proc ssdTag(L: SsdLay): string = $L.B & "_" & $L.T & "_" & $L.H & "_" & $L.D

proc vmNeg(s: int): uint32 = uint32(0) - uint32(s)

proc emitSsdDecode(p: var VmProgram; L: SsdLay) =
  ## R0 = tid = (b*H + h)*D + x  ->  U0 = tid, U1 = x, U2 = b, U3 = h.
  p.emitAddConst(1, 0, 0.5'f32); p.emitLoadConstF32(2, float32(L.D)); p.emitDiv(1, 1, 2)
  p.emitRToU(4, 1)                                  # U4 = bh
  p.emitUToR(5, 4)
  p.emitMulConst(3, 5, float32(L.D)); p.emitSub(3, 0, 3)
  p.emitRToU(1, 3)                                  # U1 = x
  p.emitAddConst(4, 5, 0.5'f32); p.emitLoadConstF32(2, float32(L.H)); p.emitDiv(4, 4, 2)
  p.emitRToU(2, 4)                                  # U2 = b
  p.emitUToR(6, 2); p.emitMulConst(6, 6, float32(L.H)); p.emitSub(6, 5, 6)
  p.emitRToU(3, 6)                                  # U3 = h
  p.emitRToU(0, 0)                                  # U0 = tid

proc buildSsdForwardProgram(L: SsdLay; applyGate = false): VmProgram =
  ## 1 thread / (b,h,e), forward scan over t keeping column S[:,e]; writes y_t[e].
  let C = L.C; let D = L.D
  var p: VmProgram
  p.emitSsdDecode(L)
  p.emitULoadF32(14, 3, uint32(L.a))                               # R14 = a_h
  p.emitLoadConstF32(7, float32(L.T)); p.emitLoadConstF32(10, float32(D))
  p.emitUMulK(9, 3, uint32(D))                                     # h*D
  p.emitUMulK(4, 2, uint32(L.T * 4 * C)); p.emitUAdd(4, 4, 9)      # U4 = proj row t, head h
  p.emitUAdd(5, 4, 1)                                              # U5 = xg[e]
  p.emitUMulK(6, 2, uint32(L.T * C)); p.emitUAdd(6, 6, 9); p.emitUAdd(6, 6, 1)   # U6 = y[e]
  p.emitUMulK(8, 0, uint32(D))                                     # U8 = state base
  sessionVmForGpu(p, 7):
    p.emitULoadF32(9, 5, uint32(L.proj))                           # xg[e]
    p.emitLoadConstF32(8, 0.0'f32)
    p.emitUAddK(10, 4, 0); p.emitUAddK(11, 8, 0)
    sessionVmForGpu(p, 10):
      p.emitULoadF32(11, 10, uint32(L.proj + C))                   # B[d]
      p.emitULoadF32(12, 11, uint32(L.sF))
      p.emitMul(12, 12, 14); p.emitFma(12, 11, 9, 12)
      p.emitUStoreF32(12, 11, uint32(L.sF))
      p.emitULoadF32(11, 10, uint32(L.proj + 2 * C))               # C[d]
      p.emitFma(8, 11, 12, 8)
      p.emitUAddK(10, 10, 1); p.emitUAddK(11, 11, 1)
    if applyGate:
      p.emitULoadF32(11, 5, uint32(L.proj + 3 * C))
      p.emitSigmoid(11, 11)
      p.emitMul(8, 8, 11)
    p.emitUStoreF32(8, 6, uint32(L.y))
    p.emitUAddK(4, 4, uint32(4 * C)); p.emitUAddK(5, 5, uint32(4 * C))
    p.emitUAddK(6, 6, uint32(C))
  p.emitHalt()
  result = p

proc buildSsdGradCProgram(L: SsdLay): VmProgram =
  ## 1 thread / (b,h,d), forward scan keeping row S[d,:]; writes dC_t[d] = S_t[d,:] . dY_t.
  let C = L.C; let D = L.D
  var p: VmProgram
  p.emitSsdDecode(L)
  p.emitULoadF32(14, 3, uint32(L.a))
  p.emitLoadConstF32(7, float32(L.T)); p.emitLoadConstF32(10, float32(D))
  p.emitUMulK(9, 3, uint32(D))
  p.emitUMulK(4, 2, uint32(L.T * 4 * C)); p.emitUAdd(4, 4, 9)      # U4 = proj row t, head h
  p.emitUAdd(13, 4, 1)                                             # U13 = proj elem d
  p.emitUMulK(6, 2, uint32(L.T * C)); p.emitUAdd(6, 6, 9)          # U6 = dY row
  p.emitUMulK(12, 2, uint32(L.T * 3 * C)); p.emitUAdd(12, 12, 9); p.emitUAdd(12, 12, 1)  # U12 = dXbc elem d
  p.emitUMulK(8, 0, uint32(D))
  sessionVmForGpu(p, 7):
    p.emitULoadF32(8, 13, uint32(L.proj + C))                      # B[d]
    p.emitLoadConstF32(13, 0.0'f32)
    p.emitUAddK(10, 4, 0); p.emitUAddK(11, 6, 0); p.emitUAddK(14, 8, 0)
    sessionVmForGpu(p, 10):
      p.emitULoadF32(11, 10, uint32(L.proj))                       # xg[e]
      p.emitULoadF32(12, 14, uint32(L.sC))
      p.emitMul(12, 12, 14); p.emitFma(12, 8, 11, 12)
      p.emitUStoreF32(12, 14, uint32(L.sC))
      p.emitULoadF32(11, 11, uint32(L.dY)); p.emitFma(13, 11, 12, 13)
      p.emitUAddK(10, 10, 1); p.emitUAddK(11, 11, 1); p.emitUAddK(14, 14, 1)
    p.emitUStoreF32(13, 12, uint32(L.dXbc + 2 * C))
    p.emitUAddK(4, 4, uint32(4 * C)); p.emitUAddK(13, 13, uint32(4 * C))
    p.emitUAddK(6, 6, uint32(C)); p.emitUAddK(12, 12, uint32(3 * C))
  p.emitHalt()
  result = p

proc buildSsdGradBProgram(L: SsdLay): VmProgram =
  ## 1 thread / (b,h,d), backward scan keeping row R[d,:]; writes dB_t[d] = R_t[d,:] . xg_t.
  let C = L.C; let D = L.D
  let last = L.T - 1
  var p: VmProgram
  p.emitSsdDecode(L)
  p.emitULoadF32(14, 3, uint32(L.a))
  p.emitLoadConstF32(7, float32(L.T)); p.emitLoadConstF32(10, float32(D))
  p.emitUMulK(9, 3, uint32(D))
  p.emitUMulK(4, 2, uint32(L.T * 4 * C)); p.emitUAdd(4, 4, 9)
  p.emitUAddK(4, 4, uint32(last * 4 * C))                         # U4 = proj row T-1, head h
  p.emitUAdd(13, 4, 1)                                             # U13 = proj elem d
  p.emitUMulK(6, 2, uint32(L.T * C)); p.emitUAdd(6, 6, 9)
  p.emitUAddK(6, 6, uint32(last * C))                             # U6 = dY row T-1
  p.emitUMulK(12, 2, uint32(L.T * 3 * C)); p.emitUAdd(12, 12, 9); p.emitUAdd(12, 12, 1)
  p.emitUAddK(12, 12, uint32(last * 3 * C))                       # U12 = dXbc elem d, row T-1
  p.emitUMulK(8, 0, uint32(D))
  sessionVmForGpu(p, 7):
    p.emitULoadF32(8, 13, uint32(L.proj + 2 * C))                  # C[d]
    p.emitLoadConstF32(13, 0.0'f32)
    p.emitUAddK(10, 4, 0); p.emitUAddK(11, 6, 0); p.emitUAddK(14, 8, 0)
    sessionVmForGpu(p, 10):
      p.emitULoadF32(11, 11, uint32(L.dY))                         # dY[e]
      p.emitULoadF32(12, 14, uint32(L.rB))
      p.emitMul(12, 12, 14); p.emitFma(12, 8, 11, 12)
      p.emitUStoreF32(12, 14, uint32(L.rB))
      p.emitULoadF32(11, 10, uint32(L.proj)); p.emitFma(13, 11, 12, 13)   # xg[e]
      p.emitUAddK(10, 10, 1); p.emitUAddK(11, 11, 1); p.emitUAddK(14, 14, 1)
    p.emitUStoreF32(13, 12, uint32(L.dXbc + C))
    p.emitUAddK(4, 4, vmNeg(4 * C)); p.emitUAddK(13, 13, vmNeg(4 * C))
    p.emitUAddK(6, 6, vmNeg(C)); p.emitUAddK(12, 12, vmNeg(3 * C))
  p.emitHalt()
  result = p

proc buildSsdGradXProgram(L: SsdLay): VmProgram =
  ## 1 thread / (b,h,e), backward scan keeping column R[:,e]; writes dXg_t[e] = B_t . R_t[:,e].
  let C = L.C; let D = L.D
  let last = L.T - 1
  var p: VmProgram
  p.emitSsdDecode(L)
  p.emitULoadF32(14, 3, uint32(L.a))
  p.emitLoadConstF32(7, float32(L.T)); p.emitLoadConstF32(10, float32(D))
  p.emitUMulK(9, 3, uint32(D))
  p.emitUMulK(4, 2, uint32(L.T * 4 * C)); p.emitUAdd(4, 4, 9)
  p.emitUAddK(4, 4, uint32(last * 4 * C))                         # U4 = proj row T-1, head h
  p.emitUMulK(6, 2, uint32(L.T * C)); p.emitUAdd(6, 6, 9); p.emitUAdd(6, 6, 1)
  p.emitUAddK(6, 6, uint32(last * C))                             # U6 = dY[e], row T-1
  p.emitUMulK(12, 2, uint32(L.T * 3 * C)); p.emitUAdd(12, 12, 9); p.emitUAdd(12, 12, 1)
  p.emitUAddK(12, 12, uint32(last * 3 * C))                       # U12 = dXbc elem e, row T-1
  p.emitUMulK(8, 0, uint32(D))
  sessionVmForGpu(p, 7):
    p.emitULoadF32(9, 6, uint32(L.dY))                             # dY[e]
    p.emitLoadConstF32(13, 0.0'f32)
    p.emitUAddK(10, 4, 0); p.emitUAddK(14, 8, 0)
    sessionVmForGpu(p, 10):
      p.emitULoadF32(11, 10, uint32(L.proj + 2 * C))               # C[d]
      p.emitULoadF32(12, 14, uint32(L.rX))
      p.emitMul(12, 12, 14); p.emitFma(12, 11, 9, 12)
      p.emitUStoreF32(12, 14, uint32(L.rX))
      p.emitULoadF32(11, 10, uint32(L.proj + C)); p.emitFma(13, 11, 12, 13)   # B[d]
      p.emitUAddK(10, 10, 1); p.emitUAddK(14, 14, 1)
    p.emitUStoreF32(13, 12, uint32(L.dXbc))
    p.emitUAddK(4, 4, vmNeg(4 * C)); p.emitUAddK(6, 6, vmNeg(C))
    p.emitUAddK(12, 12, vmNeg(3 * C))
  p.emitHalt()
  result = p

proc mamba2SsdScanGpu(ctx: Backend; proj: seq[float32]; aVals, dY: seq[float32];
                      B, T, H, D: int): seq[float32] =
  ## proj = inProj output [B*T, 4C]. Without dY returns y [B*T, C]; with dY
  ## returns [B*T, 3C] = dXg | dB | dC. One GPU session; a GPU error raises.
  ensureTgCap(ctx)
  let backward = dY.len > 0
  let L = ssdLayout(B, T, H, D, backward)
  checkVmScratchCapacity(ctx, L.total, "Mamba2 SSD scan")
  var buf = newSeq[float32](L.total)
  buf.blit(L.proj, proj, 0, L.BT * 4 * L.C)
  buf.blit(L.a, aVals, 0, H)
  let tag = ssdTag(L)
  let threads = B * L.C
  if backward:
    buf.blit(L.dY, dY, 0, L.BT * L.C)
    if not runMicroVmChain(ctx, [
        (buildSsdGradXProgram(L), threads, 4, 0, "@ssd_dx_" & tag),
        (buildSsdGradBProgram(L), threads, 4, 0, "@ssd_db_" & tag),
        (buildSsdGradCProgram(L), threads, 4, 0, "@ssd_dc_" & tag)], buf):
      gpuFail("Mamba2 SSD backward scan", ctx.kind.toByby())
    result = buf[L.dXbc ..< L.dXbc + L.BT * 3 * L.C]
  else:
    if not runMicroVmChain(ctx, [
        (buildSsdForwardProgram(L), threads, 4, 0, "@ssd_fwd_" & tag)], buf):
      gpuFail("Mamba2 SSD forward scan", ctx.kind.toByby())
    result = buf[L.y ..< L.y + L.BT * L.C]

proc gateSlice(proj: Tensor, B, T, C: int): seq[float32] =
  result = newSeq[float32](B * T * C)
  for row in 0 ..< B * T:
    for c in 0 ..< C:
      result[row * C + c] = proj.data[row * 4 * C + 3 * C + c]

proc forwardMamba2*(m: Mamba2SSD, x: Tensor, ctx: Backend): Tensor =
  let B = x.shape[0]; let T = x.shape[1]; let C = x.shape[2]
  assert C == m.embedDim
  let H = m.nHeads; let D = m.headDim

  let proj = m.inProj.forward(x, ctx)
  var gateData, yData: seq[float32]
  if isGpuCtx(ctx):
    gateData = gateSlice(proj, B, T, C)
    yData = mamba2SsdScanGpu(ctx, proj.data, m.aVals, @[], B, T, H, D)
  else:
    let (xgData, bData, cData, gate) = splitXgBC(proj, B, T, C)
    gateData = gate
    yData = cpuMamba2Forward(xgData, bData, cData, B, H, T, D, m.aVals)

  let gateAct = beSigmoid(ctx, gateData)
  let gated = beMul(ctx, yData, gateAct)

  var y = newTensor(@[B, T, C])
  y.data = gated
  result = m.outProj.forward(y, ctx)

proc backwardMamba2*(m: Mamba2SSD, x: Tensor, dOut: Tensor, ctx: Backend): tuple[
    dX, dInProjW, dInProjB, dOutProjW, dOutProjB: Tensor] =
  let B = x.shape[0]; let T = x.shape[1]; let C = x.shape[2]
  let H = m.nHeads; let D = m.headDim

  let proj = m.inProj.forward(x, ctx)
  let gpu = isGpuCtx(ctx)
  var xgData, bData, cData, gateData, yData: seq[float32]
  if gpu:
    gateData = gateSlice(proj, B, T, C)
    yData = mamba2SsdScanGpu(ctx, proj.data, m.aVals, @[], B, T, H, D)
  else:
    (xgData, bData, cData, gateData) = splitXgBC(proj, B, T, C)
    yData = cpuMamba2Forward(xgData, bData, cData, B, H, T, D, m.aVals)
  let gateAct = beSigmoid(ctx, gateData)
  let gated = beMul(ctx, yData, gateAct)
  var y = newTensor(@[B, T, C]); y.data = gated

  let dOutP = m.outProj.backward(y, dOut, ctx)
  let dGated = dOutP.dX.data

  # gated = y * sigmoid(g):  dY = dGated*s,  dg = dGated*y*s*(1-s)
  let dY = beMul(ctx, dGated, gateAct)
  let sPrime = beSub(ctx, gateAct, beMul(ctx, gateAct, gateAct))
  let dGateRaw = beMul(ctx, beMul(ctx, dGated, yData), sPrime)

  var dProj = newTensor(proj.shape)
  if gpu:
    let dXbc = mamba2SsdScanGpu(ctx, proj.data, m.aVals, dY, B, T, H, D)
    for row in 0 ..< B * T:
      for c in 0 ..< 3 * C:
        dProj.data[row * 4 * C + c] = dXbc[row * 3 * C + c]
      for c in 0 ..< C:
        dProj.data[row * 4 * C + 3 * C + c] = dGateRaw[row * C + c]
    let dInP = m.inProj.backward(x, dProj, ctx)
    return (dInP.dX, dInP.dW, dInP.dB, dOutP.dW, dOutP.dB)

  let (dXg, dB, dC) = cpuMamba2Backward(xgData, bData, cData, dY, B, H, T, D, m.aVals)
  for b in 0 ..< B:
    let baseIn = b * T * 4 * C
    let baseOut = b * T * C
    for t in 0 ..< T:
      for c in 0 ..< C:
        dProj.data[baseIn + t * 4 * C + c]        = dXg[baseOut + t * C + c]
        dProj.data[baseIn + t * 4 * C + C + c]    = dB[baseOut + t * C + c]
        dProj.data[baseIn + t * 4 * C + 2 * C + c] = dC[baseOut + t * C + c]
        dProj.data[baseIn + t * 4 * C + 3 * C + c] = dGateRaw[baseOut + t * C + c]

  let dInP = m.inProj.backward(x, dProj, ctx)
  result = (dInP.dX, dInP.dW, dInP.dB, dOutP.dW, dOutP.dB)

# ═══════════════════════════════════════════════════════════════
# SPECTRON BLOCK: LinearPlusAttention + Mamba2SSD, GATED FUSION
# ═══════════════════════════════════════════════════════════════

type SpectronNumericalError* = object of CatchableError

func finite32(value: float32): bool {.inline.} =
  (cast[uint32](value) and 0x7f800000'u32) != 0x7f800000'u32

include spectron_moe

type
  TransformerBlockSpectron* = object
    attn*: LinearPlusAttention
    mamba*: Mamba2SSD
    fuseGate*: Linear
    ff*: FeedForward
    ln1*, ln2*: LayerNorm
    # Upcycled feed-forward: the router picks `ff` (expert 0) or one of
    # `extraExperts` (experts 1..N-1) for each row. Both are empty in a dense block.
    router*: Linear
    extraExperts*: seq[FeedForward]

proc newTransformerBlockSpectron*(embedDim, nHeads, ffMult: int, useSession: bool): TransformerBlockSpectron =
  result.attn = newLinearPlusAttention(embedDim, nHeads, useSession)
  result.mamba = newMamba2SSD(embedDim, nHeads, useSession)
  result.fuseGate = newLinear(embedDim * 2, embedDim)
  result.ff = newFeedForward(embedDim, ffMult)
  result.ln1 = newLayerNorm(embedDim)
  result.ln2 = newLayerNorm(embedDim)

proc concatLastDim*(a, b: Tensor; ctx: Backend): Tensor =
  let B = a.shape[0]; let T = a.shape[1]; let C = a.shape[2]
  result = newTensor(@[B, T, 2 * C])
  if isGpuCtx(ctx):
    result.data = beConcatGpu(ctx, a.data & b.data, @[0'i32, int32(B * T * C)],
                              @[int32(C), int32(C)], @[0'i32, int32(C)], 2 * C, 1, B * T * 2 * C)
    return
  for i in 0 ..< B * T:
    for c in 0 ..< C:
      result.data[i * 2 * C + c] = a.data[i * C + c]
      result.data[i * 2 * C + C + c] = b.data[i * C + c]

proc splitLastDim*(x: Tensor, C: int; ctx: Backend): tuple[a, b: Tensor] =
  ## Inverse of concatLastDim: [B,T,2C] -> 2 x [B,T,C].
  let B = x.shape[0]; let T = x.shape[1]
  result.a = newTensor(@[B, T, C])
  result.b = newTensor(@[B, T, C])
  if isGpuCtx(ctx):
    result.a.data = beSplitSliceGpu(ctx, x.data, 2 * C, C, 0, 1, B * T * C)
    result.b.data = beSplitSliceGpu(ctx, x.data, 2 * C, C, C, 1, B * T * C)
    return
  for i in 0 ..< B * T:
    for c in 0 ..< C:
      result.a.data[i * C + c] = x.data[i * 2 * C + c]
      result.b.data[i * C + c] = x.data[i * 2 * C + C + c]

proc gateMix(ctx: Backend; gate: seq[float32]; a, b: Tensor): Tensor =
  ## gate*a + (1-gate)*b = b + gate*(a-b), GPU elementwise.
  result = newTensor(a.shape)
  result.data = beAdd(ctx, b.data, beMul(ctx, gate, beSub(ctx, a.data, b.data)))

type
  SpectronBlockForward = object
    x, x1, attnOut, mambaOut, fuseIn, gate, x2, x3: Tensor
    # Upcycled blocks: rows sent to each expert, router softmax per row, and the
    # selected expert's output per row.
    routes: seq[seq[int]]
    probabilities: seq[float32]
    ffOut: Tensor
  SpectronBlockGrads = tuple[
    dX: Tensor,
    dAttnQkvW, dAttnQkvB, dAttnOutW, dAttnOutB: Tensor,
    dMambaInW, dMambaInB, dMambaOutW, dMambaOutB: Tensor,
    dFuseW, dFuseB: Tensor,
    dFf1W, dFf1B, dFf2W, dFf2B: Tensor,
    dLn1G, dLn1B, dLn2G, dLn2B: Tensor]

proc blockForward(blk: TransformerBlockSpectron, x: Tensor, ctx: Backend): SpectronBlockForward =
  result.x = x
  result.x1 = blk.ln1.forward(x, ctx)
  result.attnOut = forwardLinearPlus(blk.attn, result.x1, ctx)
  result.mambaOut = forwardMamba2(blk.mamba, result.x1, ctx)
  result.fuseIn = concatLastDim(result.attnOut, result.mambaOut, ctx)
  result.gate = blk.fuseGate.forward(result.fuseIn, ctx)
  result.gate.data = beSigmoid(ctx, result.gate.data)
  let combined = gateMix(ctx, result.gate.data, result.attnOut, result.mambaOut)
  result.x2 = addT(ctx, x, combined)
  result.x3 = blk.ln2.forward(result.x2, ctx)

proc expertCount*(blk: TransformerBlockSpectron): int {.inline.} =
  ## Experts in the block's feed-forward, or 0 for a dense block.
  if blk.extraExperts.len > 0: blk.extraExperts.len + 1 else: 0

proc upcycleFeedForward*(blk: var TransformerBlockSpectron, count: int) =
  ## Sparse upcycling: the trained feed-forward becomes `count` experts that all
  ## start as exact copies of it, plus a new router. Each row passes through one
  ## expert with weight 1, so the block still computes what the dense block did.
  if count < 2 or blk.extraExperts.len > 0:
    raise newException(ValueError, "Upcycling needs at least 2 experts and a dense block")
  blk.router = newRouter(blk.ff.fc1.inF, count)
  blk.extraExperts = newSeq[FeedForward](count - 1)
  for expert in blk.extraExperts.mitems: expert = blk.ff

proc routeRows(blk: TransformerBlockSpectron, a: var SpectronBlockForward, ctx: Backend) =
  ## Top-1 routing of every feed-forward input row; the softmax is kept for backward.
  let (rows, _) = flatten2D(a.x3.shape)
  let n = blk.expertCount
  let scores = blk.router.forward(a.x3, ctx)
  a.probabilities = newSeq[float32](rows * n)
  a.routes = newSeq[seq[int]](n)
  for row in 0 ..< rows:
    let offset = row * n
    var winner = 0
    for i in 0 ..< n:
      let score = scores.data[offset + i]
      if not finite32(score):
        raise newException(SpectronNumericalError, "Non-finite Spectron block router logit")
      if score > scores.data[offset + winner]: winner = i
    let peak = float64(scores.data[offset + winner])
    var total = 0.0
    for i in 0 ..< n:
      let value = exp(float64(scores.data[offset + i]) - peak)
      a.probabilities[offset + i] = float32(value)
      total += value
    for i in 0 ..< n:
      a.probabilities[offset + i] *= float32(1.0 / total)
    a.routes[winner].add(row)

proc routedFeedForward(blk: TransformerBlockSpectron, a: var SpectronBlockForward,
                       ctx: Backend): Tensor =
  ## Adds the selected expert's output with weight 1. The router still learns from
  ## the softmax probability of its choice, as in Switch Transformer (straight-through).
  blk.routeRows(a, ctx)
  let dim = a.x3.shape[^1]
  result = newTensor(a.x3.shape)
  for e, rows in a.routes:
    if rows.len == 0: continue
    let input = gatherExpertRows(a.x3, rows, dim, ctx)
    let output = if e == 0: blk.ff.forward(input, ctx)
                 else: blk.extraExperts[e - 1].forward(input, ctx)
    for j, row in rows:
      copyMem(addr result.data[row * dim], unsafeAddr output.data[j * dim], dim * sizeof(float32))
  a.ffOut = result

proc blockOutput(blk: TransformerBlockSpectron, activations: var SpectronBlockForward,
                 ctx: Backend): Tensor =
  let ffOut = if blk.extraExperts.len > 0: blk.routedFeedForward(activations, ctx)
              else: blk.ff.forward(activations.x3, ctx)
  addT(ctx, activations.x2, ffOut)

proc forward*(blk: TransformerBlockSpectron, x: Tensor, ctx: Backend): Tensor =
  var activations = blk.blockForward(x, ctx)
  blk.blockOutput(activations, ctx)

type
  ExpertFeedForwardGrad = tuple[dFf1W, dFf1B, dFf2W, dFf2B: Tensor]
  BlockMoeGrad = object
    ## Router and experts 1..N-1 of one upcycled block; expert 0 uses the dense slots.
    routerW, routerB: Tensor
    experts: seq[ExpertFeedForwardGrad]
    routes: seq[int]
    balanceLoss: float64

proc routedFeedForwardBackward(blk: TransformerBlockSpectron, cache: SpectronBlockForward,
                               dOut: Tensor, ctx: Backend, grads: var BlockMoeGrad):
    tuple[dX, dFc1W, dFc1B, dFc2W, dFc2B: Tensor] =
  ## Returns the input gradient and expert 0's gradients. The router and the other
  ## experts go into `grads`; the router gradient follows backwardMixture.
  let (rows, dim) = flatten2D(cache.x3.shape)
  let n = blk.expertCount
  let balanceScale = MoeBalanceWeight * float64(n) / float64(rows)
  var fractions = newSeq[float64](n)
  grads.routes = newSeq[int](n)
  for i, group in cache.routes:
    grads.routes[i] = group.len
    fractions[i] = float64(group.len) / float64(rows)
  grads.experts = newSeq[ExpertFeedForwardGrad](n - 1)
  var dX = newTensor(cache.x3.shape)
  var dScores = newTensor(@[rows, n])
  for e in 0 ..< n:
    let group = cache.routes[e]
    var expertGrads: ExpertFeedForwardGrad
    if group.len == 0:
      expertGrads = (newTensor(blk.ff.fc1.weight.shape), newTensor(blk.ff.fc1.bias.shape),
                     newTensor(blk.ff.fc2.weight.shape), newTensor(blk.ff.fc2.bias.shape))
    else:
      let input = gatherExpertRows(cache.x3, group, dim, ctx)
      let dy = gatherExpertRows(dOut, group, dim, ctx)
      let d = if e == 0: blk.ff.backward(input, dy, ctx)
              else: blk.extraExperts[e - 1].backward(input, dy, ctx)
      expertGrads = (d.dFc1W, d.dFc1B, d.dFc2W, d.dFc2B)
      for j, row in group:
        copyMem(addr dX.data[row * dim], unsafeAddr d.dX.data[j * dim], dim * sizeof(float32))
        let offset = row * n
        let weight = float64(cache.probabilities[offset + e])
        var gateDerivative, expectedFraction = 0.0
        for c in 0 ..< dim:
          gateDerivative += float64(dOut.data[row * dim + c]) * float64(cache.ffOut.data[row * dim + c])
        for k in 0 ..< n:
          expectedFraction += fractions[k] * float64(cache.probabilities[offset + k])
        grads.balanceLoss += balanceScale * expectedFraction
        for k in 0 ..< n:
          let selected = if k == e: 1.0 else: 0.0
          dScores.data[offset + k] = float32(float64(cache.probabilities[offset + k]) * (
            gateDerivative * (selected - weight) + balanceScale * (fractions[k] - expectedFraction)))
    if e == 0:
      result.dFc1W = expertGrads.dFf1W
      result.dFc1B = expertGrads.dFf1B
      result.dFc2W = expertGrads.dFf2W
      result.dFc2B = expertGrads.dFf2B
    else:
      grads.experts[e - 1] = expertGrads
  let router = blk.router.backward(cache.x3, dScores, ctx)
  grads.routerW = router.dW
  grads.routerB = router.dB
  result.dX = addT(ctx, dX, router.dX)

proc blockBackward(blk: TransformerBlockSpectron, cache: SpectronBlockForward,
                   dOut: Tensor, ctx: Backend, moe: var BlockMoeGrad): SpectronBlockGrads =
  let C = cache.x.shape[2]
  let gate = cache.gate.data

  # ---- backward FF + LN2 ----
  let dFF = if blk.extraExperts.len > 0: blk.routedFeedForwardBackward(cache, dOut, ctx, moe)
            else: blk.ff.backward(cache.x3, dOut, ctx)
  let dLN2 = blk.ln2.backward(cache.x2, dFF.dX, ctx)
  let dX2 = addT(ctx, dLN2.dX, dOut)   # residual x2 = x + combined

  # ---- backward gated fusion (GPU elementwise) ----
  let dGate = beMul(ctx, dX2.data, beSub(ctx, cache.attnOut.data, cache.mambaOut.data))
  let dAttnOutPartial = beMul(ctx, dX2.data, gate)
  let dMambaOutPartial = beSub(ctx, dX2.data, dAttnOutPartial)          # dX2*(1-gate)

  var dGateLogit = newTensor(cache.gate.shape)
  dGateLogit.data = beMul(ctx, dGate, beSub(ctx, gate, beMul(ctx, gate, gate)))   # sigmoid'

  let dFuse = blk.fuseGate.backward(cache.fuseIn, dGateLogit, ctx)
  let (dAttnOutFuse, dMambaOutFuse) = splitLastDim(dFuse.dX, C, ctx)

  var dAttnOutTotal = newTensor(cache.attnOut.shape)
  var dMambaOutTotal = newTensor(cache.mambaOut.shape)
  dAttnOutTotal.data = beAdd(ctx, dAttnOutPartial, dAttnOutFuse.data)
  dMambaOutTotal.data = beAdd(ctx, dMambaOutPartial, dMambaOutFuse.data)

  # ---- backward of the 2 branches (Linear++ attn and Mamba2) ----
  let dAttn = backwardLinearPlus(blk.attn, cache.x1, dAttnOutTotal, ctx)
  let dMamba = backwardMamba2(blk.mamba, cache.x1, dMambaOutTotal, ctx)

  let dX1Total = addT(ctx, dAttn.dX, dMamba.dX)

  let dLN1 = blk.ln1.backward(cache.x, dX1Total, ctx)
  let dX0 = addT(ctx, dLN1.dX, dX2)    # original residual x2 = x + combined

  result = (
    dX0,
    dAttn.dQkvW, dAttn.dQkvB, dAttn.dOutW, dAttn.dOutB,
    dMamba.dInProjW, dMamba.dInProjB, dMamba.dOutProjW, dMamba.dOutProjB,
    dFuse.dW, dFuse.dB,
    dFF.dFc1W, dFF.dFc1B, dFF.dFc2W, dFF.dFc2B,
    dLN1.dGamma, dLN1.dBeta, dLN2.dGamma, dLN2.dBeta
  )

proc backward*(blk: TransformerBlockSpectron, x: Tensor, dOut: Tensor,
               ctx: Backend): SpectronBlockGrads =
  var activations = blk.blockForward(x, ctx)
  if blk.extraExperts.len > 0: discard blk.blockOutput(activations, ctx)  # routes the rows
  var moe: BlockMoeGrad
  blk.blockBackward(activations, dOut, ctx, moe)

# ═══════════════════════════════════════════════════════════════
# NIMFORMER MODEL VỚI SPECTRON BLOCKS (embed -> N blocks -> lm head)
# ═══════════════════════════════════════════════════════════════

type
  HrmConfig* = object
    ## Hierarchical Reasoning Model core (Wang et al., 2025, arXiv:2506.21734).
    ## blocks[0 ..< lLayers] form the fast low-level module L and the remaining
    ## blocks form the slow high-level module H. Each segment runs `cycles`
    ## high-level updates; each one follows `lSteps` low-level updates:
    ##   zL = L(zL + zH + embed(x))      (lSteps times)
    ##   zH = H(zH + zL)                 (once per cycle)
    ## Each module ends with its own LayerNorm, so zL and zH stay normalized
    ## across iterations like the post-norm states in the paper. The injected
    ## embeddings pass through a third LayerNorm so the token signal has the
    ## same scale as the states (the paper scales embeddings by sqrt(d)).
    ## Training uses the one-step gradient: only the last L and the last H
    ## update keep activations, and earlier states are treated as constants.
    ## `segments` repeats the whole computation from the previous segment's
    ## detached state (deep supervision). cycles == 0 disables HRM.
    lLayers*, cycles*, lSteps*, segments*: int

  BlockRouteTally* = object
    ## Expert choices of one upcycled block, counted over forward passes.
    tokens*: seq[int64]           # rows the router sent to each expert
    chosenProbability*: float64   # sum of the router probability of every choice

  NimformerModelSpectron* = object
    embed*: Embedding
    blocks*: seq[TransformerBlockSpectron]
    finalNorm*: LayerNorm
    useFinalNorm*: bool
    outProj*: Linear
    vocab*: int
    hasEos: bool
    mixture: SpectronMixture
    hrm*: HrmConfig
    hrmNormL*, hrmNormH*, hrmNormX*: LayerNorm
    routeTally*: ref seq[BlockRouteTally]  # per-block expert counts; nil does not count

  HrmCarry = object
    ## Recurrent HRM state between segments; empty tensors mean zero state.
    zH, zL: Tensor

proc hrmEnabled*(m: NimformerModelSpectron): bool {.inline.} = m.hrm.cycles > 0

proc blockExpertCount*(m: NimformerModelSpectron): int {.inline.} =
  ## Experts per block of an upcycled model, or 0.
  if m.blocks.len > 0: m.blocks[0].expertCount else: 0

proc expertCount*(m: NimformerModelSpectron): int {.inline.} =
  if m.mixture.experts.len > 0: m.mixture.experts.len else: m.blockExpertCount

proc upcycleExperts*(m: var NimformerModelSpectron, count: int) =
  ## Turns every block's trained feed-forward into `count` experts copied from it.
  for blk in m.blocks.mitems: blk.upcycleFeedForward(count)

proc startRouteTally*(m: var NimformerModelSpectron) =
  ## Counts, in every later forward pass, the rows each upcycled block's router
  ## sends to each expert and the router probability of each choice.
  m.routeTally = new(seq[BlockRouteTally])
  m.routeTally[].setLen(m.blocks.len)

proc tallyRoutes(m: NimformerModelSpectron, index: int, a: SpectronBlockForward) =
  if m.routeTally == nil or a.routes.len == 0: return
  template tally: untyped = m.routeTally[][index]
  let n = a.routes.len
  if tally.tokens.len != n: tally.tokens = newSeq[int64](n)
  for e, rows in a.routes:
    tally.tokens[e] += rows.len
    for row in rows: tally.chosenProbability += float64(a.probabilities[row * n + e])

proc eosTokenId*(m: NimformerModelSpectron): int {.inline.} =
  if m.hasEos: m.vocab - 1 else: -1

proc matchesBpe*(m: NimformerModelSpectron, vocab: int): bool {.inline.} =
  m.vocab == vocab + ord(m.hasEos)

proc validateHrm*(m: NimformerModelSpectron) =
  if not m.hrmEnabled: return
  let h = m.hrm
  if h.lLayers < 1 or h.lLayers >= m.blocks.len or h.lSteps < 1 or h.segments < 1:
    raise newException(ValueError,
      "HRM needs 1 <= l-layers < total layers, and at least one L step and one segment")

const HrmResidualInitScale* = 0.1'f32

proc initHrmResiduals*(m: var NimformerModelSpectron, scale = HrmResidualInitScale) =
  ## Shrinks every block's residual branch outputs for a freshly initialized HRM
  ## core. Unscaled random blocks make the recurrent L/H map chaotic: a 2-cycle,
  ## 2-step, 2-segment core amplified a 1e-4 weight change into logit changes
  ## larger than the logits themselves, so GPU rounding alone changed results.
  ## Near-identity blocks start the recurrence contracting; training grows them.
  for blk in m.blocks.mitems:
    for t in [addr blk.attn.outProj.weight, addr blk.attn.outProj.bias,
              addr blk.mamba.outProj.weight, addr blk.mamba.outProj.bias,
              addr blk.ff.fc2.weight, addr blk.ff.fc2.bias]:
      for w in t[].data.mitems: w *= scale

proc runHrmLevel(m: NimformerModelSpectron, first, last: int, input: Tensor, ctx: Backend,
                 cache: ptr seq[SpectronBlockForward]): Tensor =
  result = input
  for i in first ..< last:
    if cache == nil:
      var activations = m.blocks[i].blockForward(result, ctx)
      result = m.blocks[i].blockOutput(activations, ctx)
      m.tallyRoutes(i, activations)
    else:
      cache[][i] = m.blocks[i].blockForward(result, ctx)
      result = m.blocks[i].blockOutput(cache[][i], ctx)
      m.tallyRoutes(i, cache[][i])

proc hrmSegment(m: NimformerModelSpectron, embedded: Tensor, carry: var HrmCarry,
                ctx: Backend, cache: ptr seq[SpectronBlockForward] = nil,
                rawL, rawH: ptr Tensor = nil) =
  ## One HRM segment. With `cache`, the final L and H updates record their
  ## block activations and their outputs before the module norm (`rawL`,
  ## `rawH`) for the one-step gradient; all earlier updates run forward only.
  if carry.zH.data.len == 0:
    carry.zH = newTensor(embedded.shape)
    carry.zL = newTensor(embedded.shape)
  let nL = m.hrm.lLayers
  for cycle in 0 ..< m.hrm.cycles:
    let lastCycle = cycle == m.hrm.cycles - 1
    for step in 0 ..< m.hrm.lSteps:
      let tracked = if lastCycle and step == m.hrm.lSteps - 1: cache else: nil
      let injected = addT(ctx, addT(ctx, carry.zL, carry.zH), embedded)
      let lOut = m.runHrmLevel(0, nL, injected, ctx, tracked)
      if tracked != nil: rawL[] = lOut
      carry.zL = m.hrmNormL.forward(lOut, ctx)
    let tracked = if lastCycle: cache else: nil
    let hOut = m.runHrmLevel(nL, m.blocks.len, addT(ctx, carry.zH, carry.zL), ctx, tracked)
    if tracked != nil: rawH[] = hOut
    carry.zH = m.hrmNormH.forward(hOut, ctx)

proc newNimformerModelSpectron*(vocab, embedDim, nHeads, nLayers, ffMult: int,
                                 useSession: bool = true): NimformerModelSpectron =
  result.vocab = vocab
  result.embed = newEmbedding(vocab, embedDim)
  result.blocks = newSeq[TransformerBlockSpectron](nLayers)
  for i in 0 ..< nLayers:
    result.blocks[i] = newTransformerBlockSpectron(embedDim, nHeads, ffMult, useSession)
  result.finalNorm = newLayerNorm(embedDim)
  result.useFinalNorm = true
  result.outProj = newLinear(embedDim, vocab)
  result.hrmNormL = newLayerNorm(embedDim)
  result.hrmNormH = newLayerNorm(embedDim)
  result.hrmNormX = newLayerNorm(embedDim)

proc forwardBatch*(m: NimformerModelSpectron, idsBatch: seq[seq[int]], ctx: Backend): Tensor =
  var x = m.embed.lookupBatch(idsBatch, ctx)
  if m.hrmEnabled:
    var carry: HrmCarry
    let injected = m.hrmNormX.forward(x, ctx)
    for _ in 0 ..< m.hrm.segments:
      m.hrmSegment(injected, carry, ctx)
    x = carry.zH
  else:
    for i, blk in m.blocks:
      var activations = blk.blockForward(x, ctx)
      x = blk.blockOutput(activations, ctx)
      m.tallyRoutes(i, activations)
  if m.mixture.experts.len > 0:
    x = m.mixture.forwardMixture(x, ctx, false).output
  if m.useFinalNorm:
    x = m.finalNorm.forward(x, ctx)
  result = m.outProj.forward(x, ctx)

proc forward*(m: NimformerModelSpectron, ids: seq[int], ctx: Backend): Tensor =
  let logits = m.forwardBatch(@[ids], ctx)
  result = Tensor(data: logits.data, shape: logits.shape[1 .. ^1])

include spectron_inference

type
  SpectronGrads* = object
    ## Collects all model gradients in the exact order they will be updated -
    ## a "flat" array of (param Tensor, gradient Tensor) pairs so train()
    ## can loop over them and call apfAdamStep on each without knowing
    ## the inner structure of each block.
    dOutProjW*, dOutProjB*: Tensor
    dFinalNormG*, dFinalNormB*: Tensor
    dBlocks*: seq[tuple[
      dAttnQkvW, dAttnQkvB, dAttnOutW, dAttnOutB,
      dMambaInW, dMambaInB, dMambaOutW, dMambaOutB,
      dFuseW, dFuseB,
      dFf1W, dFf1B, dFf2W, dFf2B,
      dLn1G, dLn1B, dLn2G, dLn2B: Tensor]]
    dEmbed*: Tensor
    dHrmNormLG*, dHrmNormLB*, dHrmNormHG*, dHrmNormHB*, dHrmNormXG*, dHrmNormXB*: Tensor
    mixture: MixtureGrad
    dBlockMoe: seq[BlockMoeGrad]

type SpectronForward = object
  blocks: seq[SpectronBlockForward]
  hidden, headInput: Tensor
  hrmRawL, hrmRawH: Tensor   # final L/H outputs before their module norms
  hrmEmbed: Tensor           # embeddings before the injection norm
  mixture: MixtureForward

proc forwardForBackward(m: NimformerModelSpectron, idsBatch: seq[seq[int]],
                        ctx: Backend, carry: var HrmCarry): SpectronForward =
  ## With HRM, `carry` enters as the previous segment's state and leaves as
  ## this segment's state. Input injection is an addition, so in backward the
  ## gradient at the H input is the gradient of the final zL, and the gradient
  ## at the L input is the gradient of the embeddings (carried states are constants).
  var x = m.embed.lookupBatch(idsBatch, ctx)
  result.blocks = newSeq[SpectronBlockForward](m.blocks.len)
  if m.hrmEnabled:
    result.hrmEmbed = x
    m.hrmSegment(m.hrmNormX.forward(x, ctx), carry, ctx, addr result.blocks,
                 addr result.hrmRawL, addr result.hrmRawH)
    x = carry.zH
  else:
    for i, blk in m.blocks:
      result.blocks[i] = blk.blockForward(x, ctx)
      x = blk.blockOutput(result.blocks[i], ctx)
      m.tallyRoutes(i, result.blocks[i])
  if m.mixture.experts.len > 0:
    result.mixture = m.mixture.forwardMixture(x, ctx, true)
    x = result.mixture.output
  result.hidden = x
  result.headInput = if m.useFinalNorm: m.finalNorm.forward(x, ctx) else: x

proc forwardForBackward(m: NimformerModelSpectron, idsBatch: seq[seq[int]],
                        ctx: Backend): SpectronForward =
  var carry: HrmCarry
  m.forwardForBackward(idsBatch, ctx, carry)

proc backwardCached(m: NimformerModelSpectron, idsBatch: seq[seq[int]], dLoss: Tensor,
                    cache: SpectronForward, ctx: Backend): SpectronGrads =
  # The SSM branch is unnormalized; residual magnitudes must not set the
  # softmax temperature. Backpropagate through the same final norm as forward.
  let dOutProj = m.outProj.backward(cache.headInput, dLoss, ctx)
  result.dOutProjW = dOutProj.dW
  result.dOutProjB = dOutProj.dB
  var dOut = dOutProj.dX
  if m.useFinalNorm:
    let dNorm = m.finalNorm.backward(cache.hidden, dOut, ctx)
    dOut = dNorm.dX
    result.dFinalNormG = dNorm.dGamma
    result.dFinalNormB = dNorm.dBeta
  if m.mixture.experts.len > 0:
    result.mixture = m.mixture.backwardMixture(cache.mixture, dOut, ctx)
    dOut = result.mixture.dx

  result.dBlocks = newSeq[typeof(result.dBlocks[0])](m.blocks.len)
  if m.blockExpertCount > 0: result.dBlockMoe = newSeq[BlockMoeGrad](m.blocks.len)
  proc blocksBackward(m: NimformerModelSpectron, first, last: int, dOut: var Tensor,
                      grads: var SpectronGrads) =
    for i in countdown(last - 1, first):
      var dense: BlockMoeGrad
      let dBlk = if grads.dBlockMoe.len > 0:
                   m.blocks[i].blockBackward(cache.blocks[i], dOut, ctx, grads.dBlockMoe[i])
                 else: m.blocks[i].blockBackward(cache.blocks[i], dOut, ctx, dense)
      dOut = dBlk.dX
      grads.dBlocks[i] = (
        dBlk.dAttnQkvW, dBlk.dAttnQkvB, dBlk.dAttnOutW, dBlk.dAttnOutB,
        dBlk.dMambaInW, dBlk.dMambaInB, dBlk.dMambaOutW, dBlk.dMambaOutB,
        dBlk.dFuseW, dBlk.dFuseB,
        dBlk.dFf1W, dBlk.dFf1B, dBlk.dFf2W, dBlk.dFf2B,
        dBlk.dLn1G, dBlk.dLn1B, dBlk.dLn2G, dBlk.dLn2B
      )
  if m.hrmEnabled:
    let nL = m.hrm.lLayers
    let dNormH = m.hrmNormH.backward(cache.hrmRawH, dOut, ctx)
    result.dHrmNormHG = dNormH.dGamma
    result.dHrmNormHB = dNormH.dBeta
    dOut = dNormH.dX
    m.blocksBackward(nL, m.blocks.len, dOut, result)
    let dNormL = m.hrmNormL.backward(cache.hrmRawL, dOut, ctx)
    result.dHrmNormLG = dNormL.dGamma
    result.dHrmNormLB = dNormL.dBeta
    dOut = dNormL.dX
    m.blocksBackward(0, nL, dOut, result)
    let dNormX = m.hrmNormX.backward(cache.hrmEmbed, dOut, ctx)
    result.dHrmNormXG = dNormX.dGamma
    result.dHrmNormXB = dNormX.dBeta
    dOut = dNormX.dX
  else:
    m.blocksBackward(0, m.blocks.len, dOut, result)
  result.dEmbed = m.embed.backward(idsBatch, dOut, ctx)

proc backwardBatch*(m: NimformerModelSpectron, idsBatch: seq[seq[int]], dLoss: Tensor,
                    ctx: Backend): SpectronGrads =
  m.backwardCached(idsBatch, dLoss, m.forwardForBackward(idsBatch, ctx), ctx)

proc backward*(m: NimformerModelSpectron, ids: seq[int], dLoss: Tensor, ctx: Backend): SpectronGrads =
  let dLossBatch = Tensor(data: dLoss.data, shape: @[1] & dLoss.shape)
  result = m.backwardBatch(@[ids], dLossBatch, ctx)

# ═══════════════════════════════════════════════════════════════
# LOSS: softmax cross-entropy (batch), returns the mean loss + dLogits
# ═══════════════════════════════════════════════════════════════
proc checkedCrossEntropy(logits: Tensor, targets: seq[seq[int]], ctx: Backend):
    tuple[loss: float32, dLogits: Tensor, nValid: int] =
  ## logits: [B,T,V]. A negative target skips that row on either backend.
  let B = logits.shape[0]; let T = logits.shape[1]; let V = logits.shape[2]
  if targets.len != B:
    raise newException(ValueError, "Spectron targets do not match the batch size")
  let gpu = isGpuCtx(ctx)
  var tgt: seq[float32]
  if gpu: tgt = newSeq[float32](B * T)
  for b in 0 ..< B:
    if targets[b].len != T:
      raise newException(ValueError, "Spectron targets do not match the context length")
    for t in 0 ..< T:
      let target = targets[b][t]
      if target >= V:
        raise newException(ValueError, "Spectron target is outside the vocabulary")
      let row = b * T + t
      if gpu: tgt[row] = float32(max(target, -1))
      if target < 0: continue
      inc result.nValid
      # Validate on the host before calling the GPU. A fused GPU math operation
      # can otherwise mask an invalid input under fast-math.
      if gpu:
        for i in row * V ..< (row + 1) * V:
          if not finite32(logits.data[i]):
            raise newException(SpectronNumericalError, "Non-finite Spectron logits at row " & $row)
  if gpu and result.nValid > 0:
    let ce = softmaxCrossEntropyGpu(ctx, logits.data, tgt, B * T, V, result.nValid)
    result.loss = ce.loss
    result.dLogits = Tensor(data: ce.dLogits, shape: logits.shape)
  else:
    result.dLogits = newTensor(logits.shape)
    if result.nValid == 0: return
    var totalLoss = 0.0
    let invCount = 1.0 / float64(result.nValid)
    for b in 0 ..< B:
      for t in 0 ..< T:
        let target = targets[b][t]
        if target < 0: continue
        let row = b * T + t
        let base = row * V
        var peak = float64(logits.data[base])
        for i in base ..< base + V:
          let value = logits.data[i]
          if not finite32(value):
            raise newException(SpectronNumericalError, "Non-finite Spectron logits at row " & $row)
          peak = max(peak, float64(value))
        var expSum = 0.0
        for i in base ..< base + V:
          let e = exp(float64(logits.data[i]) - peak)
          expSum += e
          result.dLogits.data[i] = float32(e)
        totalLoss += ((peak - float64(logits.data[base + target])) + ln(expSum)) * invCount
        let weight = float32(invCount / expSum)
        for i in base ..< base + V:
          result.dLogits.data[i] *= weight
        result.dLogits.data[base + target] -= float32(invCount)
    result.loss = float32(totalLoss)
  if not finite32(result.loss):
    raise newException(SpectronNumericalError, "Non-finite Spectron cross-entropy loss")

proc softmaxCrossEntropy*(logits: Tensor, targets: seq[seq[int]], ctx: Backend):
    tuple[loss: float32, dLogits: Tensor] =
  let ce = checkedCrossEntropy(logits, targets, ctx)
  (ce.loss, ce.dLogits)

# ═══════════════════════════════════════════════════════════════
# ADAM STATE FOR THE WHOLE MODEL + 1 train() STEP
# ═══════════════════════════════════════════════════════════════
type
  BlockMoeAdam = object
    ## Adam state of one upcycled block's router and experts 1..N-1.
    routerW, routerB: ApfAdamState
    experts: seq[tuple[ff1W, ff1B, ff2W, ff2B: ApfAdamState]]

  ModelAdamState* = object
    outProjW*, outProjB*: ApfAdamState
    finalNormG*, finalNormB*: ApfAdamState
    blocks*: seq[tuple[
      attnQkvW, attnQkvB, attnOutW, attnOutB,
      mambaInW, mambaInB, mambaOutW, mambaOutB,
      fuseW, fuseB,
      ff1W, ff1B, ff2W, ff2B,
      ln1G, ln1B, ln2G, ln2B: ApfAdamState]]
    embed*: ApfAdamState
    hrmNormLG*, hrmNormLB*, hrmNormHG*, hrmNormHB*, hrmNormXG*, hrmNormXB*: ApfAdamState
    mixture: MixtureAdam
    blockMoe: seq[BlockMoeAdam]

proc newModelAdamState*(m: NimformerModelSpectron): ModelAdamState =
  result.outProjW = newApfAdamState(m.outProj.weight.data.len)
  result.outProjB = newApfAdamState(m.outProj.bias.data.len)
  result.finalNormG = newApfAdamState(m.finalNorm.gamma.data.len)
  result.finalNormB = newApfAdamState(m.finalNorm.beta.data.len)
  result.embed = newApfAdamState(m.embed.weight.data.len)
  result.hrmNormLG = newApfAdamState(m.hrmNormL.gamma.data.len)
  result.hrmNormLB = newApfAdamState(m.hrmNormL.beta.data.len)
  result.hrmNormHG = newApfAdamState(m.hrmNormH.gamma.data.len)
  result.hrmNormHB = newApfAdamState(m.hrmNormH.beta.data.len)
  result.hrmNormXG = newApfAdamState(m.hrmNormX.gamma.data.len)
  result.hrmNormXB = newApfAdamState(m.hrmNormX.beta.data.len)
  if m.mixture.experts.len > 0:
    result.mixture = newMixtureAdam(m.mixture)
  if m.blockExpertCount > 0:
    result.blockMoe = newSeq[BlockMoeAdam](m.blocks.len)
    for i, blk in m.blocks:
      result.blockMoe[i].routerW = newApfAdamState(blk.router.weight.data.len)
      result.blockMoe[i].routerB = newApfAdamState(blk.router.bias.data.len)
      for expert in blk.extraExperts:
        result.blockMoe[i].experts.add((newApfAdamState(expert.fc1.weight.data.len),
          newApfAdamState(expert.fc1.bias.data.len), newApfAdamState(expert.fc2.weight.data.len),
          newApfAdamState(expert.fc2.bias.data.len)))
  result.blocks = newSeq[typeof(result.blocks[0])](m.blocks.len)
  for i, blk in m.blocks:
    result.blocks[i] = (
      newApfAdamState(blk.attn.qkvProj.weight.data.len),
      newApfAdamState(blk.attn.qkvProj.bias.data.len),
      newApfAdamState(blk.attn.outProj.weight.data.len),
      newApfAdamState(blk.attn.outProj.bias.data.len),
      newApfAdamState(blk.mamba.inProj.weight.data.len),
      newApfAdamState(blk.mamba.inProj.bias.data.len),
      newApfAdamState(blk.mamba.outProj.weight.data.len),
      newApfAdamState(blk.mamba.outProj.bias.data.len),
      newApfAdamState(blk.fuseGate.weight.data.len),
      newApfAdamState(blk.fuseGate.bias.data.len),
      newApfAdamState(blk.ff.fc1.weight.data.len),
      newApfAdamState(blk.ff.fc1.bias.data.len),
      newApfAdamState(blk.ff.fc2.weight.data.len),
      newApfAdamState(blk.ff.fc2.bias.data.len),
      newApfAdamState(blk.ln1.gamma.data.len),
      newApfAdamState(blk.ln1.beta.data.len),
      newApfAdamState(blk.ln2.gamma.data.len),
      newApfAdamState(blk.ln2.beta.data.len)
    )

# ═══════════════════════════════════════════════════════════════
# CHECKPOINT (.nimq) - REUSES the existing NIMQ2 binary format in
# quant.nim (saveQuantStateDict/loadQuantStateDict - the same functions export_to_nimq.py
# uses to export model.nimq for large models). Each tensor is saved here as
# qkFp32Raw (NOT compressed) because the demo model is small, favouring exact numbers over
# disk space. The mmap-backed trainer also saves its Adam state.
# ═══════════════════════════════════════════════════════════════

const
  MoeLayoutKey = "__moe_layout"
  BlockMoeLayoutKey = "__block_moe_layout"   # [experts per block] of an upcycled model
  HrmLayoutKey = "__hrm_layout"   # [lLayers, cycles, lSteps, segments]
  EosTokenKey = "__eos_token"

proc modelToStateDict(m: NimformerModelSpectron): seq[(string, QuantTensor)] =
  result = @[]
  template add(name: string, t: Tensor) =
    result.add((name, quantizeTensor(t.data, t.shape, qkFp32Raw)))
  add("embed.weight", m.embed.weight)
  add("outProj.weight", m.outProj.weight)
  add("outProj.bias", m.outProj.bias)
  if m.hasEos:
    result.add((EosTokenKey, quantizeTensor(@[float32(m.eosTokenId)], @[1], qkFp32Raw)))
  if m.useFinalNorm:
    add("finalNorm.gamma", m.finalNorm.gamma)
    add("finalNorm.beta", m.finalNorm.beta)
  for i, blk in m.blocks:
    let p = &"block{i}."
    add(p & "attn.qkvProj.weight", blk.attn.qkvProj.weight)
    add(p & "attn.qkvProj.bias", blk.attn.qkvProj.bias)
    add(p & "attn.outProj.weight", blk.attn.outProj.weight)
    add(p & "attn.outProj.bias", blk.attn.outProj.bias)
    add(p & "mamba.inProj.weight", blk.mamba.inProj.weight)
    add(p & "mamba.inProj.bias", blk.mamba.inProj.bias)
    add(p & "mamba.outProj.weight", blk.mamba.outProj.weight)
    add(p & "mamba.outProj.bias", blk.mamba.outProj.bias)
    add(p & "fuseGate.weight", blk.fuseGate.weight)
    add(p & "fuseGate.bias", blk.fuseGate.bias)
    add(p & "ff.fc1.weight", blk.ff.fc1.weight)
    add(p & "ff.fc1.bias", blk.ff.fc1.bias)
    add(p & "ff.fc2.weight", blk.ff.fc2.weight)
    add(p & "ff.fc2.bias", blk.ff.fc2.bias)
    add(p & "ln1.gamma", blk.ln1.gamma)
    add(p & "ln1.beta", blk.ln1.beta)
    add(p & "ln2.gamma", blk.ln2.gamma)
    add(p & "ln2.beta", blk.ln2.beta)
  if m.blockExpertCount > 0:
    result.add((BlockMoeLayoutKey, quantizeTensor(@[float32(m.blockExpertCount)], @[1], qkFp32Raw)))
    for i, blk in m.blocks:
      let p = &"block{i}."
      add(p & "router.weight", blk.router.weight)
      add(p & "router.bias", blk.router.bias)
      for e, expert in blk.extraExperts:
        let q = p & &"ff{e + 1}."
        add(q & "fc1.weight", expert.fc1.weight)
        add(q & "fc1.bias", expert.fc1.bias)
        add(q & "fc2.weight", expert.fc2.weight)
        add(q & "fc2.bias", expert.fc2.bias)
  if m.hrmEnabled:
    let h = m.hrm
    let layout = [float32(h.lLayers), float32(h.cycles), float32(h.lSteps), float32(h.segments)]
    result.add((HrmLayoutKey, quantizeTensor(layout, @[layout.len], qkFp32Raw)))
    add("hrm.normL.gamma", m.hrmNormL.gamma)
    add("hrm.normL.beta", m.hrmNormL.beta)
    add("hrm.normH.gamma", m.hrmNormH.gamma)
    add("hrm.normH.beta", m.hrmNormH.beta)
    add("hrm.normX.gamma", m.hrmNormX.gamma)
    add("hrm.normX.beta", m.hrmNormX.beta)
  if m.mixture.experts.len > 0:
    let layout = [float32(m.mixture.experts.len), float32(m.mixture.width), float32(m.mixture.depth)]
    result.add((MoeLayoutKey, quantizeTensor(layout, @[layout.len], qkFp32Raw)))
    add("moe.norm.gamma", m.mixture.norm.gamma)
    add("moe.norm.beta", m.mixture.norm.beta)
    add("moe.router.weight", m.mixture.router.weight)
    add("moe.router.bias", m.mixture.router.bias)
    for i, expert in m.mixture.experts:
      for j in 0 ..< expert.layers.len:
        let key = expertLayerKey(i, j)
        template addLayer(name: string, value: Tensor) = add(key & name, value)
        visitExpertLayer(expert.layers[j], addLayer)

proc stateDictToModel(sd: seq[(string, QuantTensor)],
                       vocab, embedDim, nHeads, nLayers, ffMult: int): NimformerModelSpectron =
  result = newNimformerModelSpectron(vocab, embedDim, nHeads, nLayers, ffMult, useSession = true)
  var lookup = initTable[string, QuantTensor]()
  for (name, qt) in sd: lookup[name] = qt
  template restore(name: string, t: var Tensor) =
    if name in lookup:
      t.data = dequantizeTensor(lookup[name])
    else:
      stderr.writeLine("[WARNING] Checkpoint is missing tensor '" & name & "' - keeping its random initial value")
  restore("embed.weight", result.embed.weight)
  restore("outProj.weight", result.outProj.weight)
  restore("outProj.bias", result.outProj.bias)
  if EosTokenKey in lookup:
    let marker = dequantizeTensor(lookup[EosTokenKey])
    if marker.len != 1 or vocab < 2 or marker[0] != float32(vocab - 1):
      raise newException(ValueError, "Invalid Spectron EOS token in checkpoint")
    result.hasEos = true
  # Old checkpoints have no final norm. Preserve their inference exactly;
  # the training entry point explicitly enables it when resuming those files.
  let hasNormG = "finalNorm.gamma" in lookup
  let hasNormB = "finalNorm.beta" in lookup
  if hasNormG != hasNormB:
    raise newException(ValueError, "Checkpoint is missing a finalNorm tensor")
  result.useFinalNorm = hasNormG
  if result.useFinalNorm:
    restore("finalNorm.gamma", result.finalNorm.gamma)
    restore("finalNorm.beta", result.finalNorm.beta)
  for i in 0 ..< result.blocks.len:
    let p = &"block{i}."
    restore(p & "attn.qkvProj.weight", result.blocks[i].attn.qkvProj.weight)
    restore(p & "attn.qkvProj.bias", result.blocks[i].attn.qkvProj.bias)
    restore(p & "attn.outProj.weight", result.blocks[i].attn.outProj.weight)
    restore(p & "attn.outProj.bias", result.blocks[i].attn.outProj.bias)
    restore(p & "mamba.inProj.weight", result.blocks[i].mamba.inProj.weight)
    restore(p & "mamba.inProj.bias", result.blocks[i].mamba.inProj.bias)
    restore(p & "mamba.outProj.weight", result.blocks[i].mamba.outProj.weight)
    restore(p & "mamba.outProj.bias", result.blocks[i].mamba.outProj.bias)
    restore(p & "fuseGate.weight", result.blocks[i].fuseGate.weight)
    restore(p & "fuseGate.bias", result.blocks[i].fuseGate.bias)
    restore(p & "ff.fc1.weight", result.blocks[i].ff.fc1.weight)
    restore(p & "ff.fc1.bias", result.blocks[i].ff.fc1.bias)
    restore(p & "ff.fc2.weight", result.blocks[i].ff.fc2.weight)
    restore(p & "ff.fc2.bias", result.blocks[i].ff.fc2.bias)
    restore(p & "ln1.gamma", result.blocks[i].ln1.gamma)
    restore(p & "ln1.beta", result.blocks[i].ln1.beta)
    restore(p & "ln2.gamma", result.blocks[i].ln2.gamma)
    restore(p & "ln2.beta", result.blocks[i].ln2.beta)
  if BlockMoeLayoutKey in lookup:
    let layout = dequantizeTensor(lookup[BlockMoeLayoutKey])
    if layout.len != 1 or not finite32(layout[0]) or layout[0] < 2 or layout[0] > 65_536'f32 or
        floor(layout[0]) != layout[0]:
      raise newException(ValueError, "Invalid Spectron block expert count")
    let count = int(layout[0])
    proc restoreExpert(name: string, value: var Tensor) =
      if name notin lookup or lookup[name].shape != value.shape:
        raise newException(ValueError, "Missing or incorrectly shaped Spectron tensor " & name)
      let data = dequantizeTensor(lookup[name])
      let size = if value.shape.len == 1: value.shape[0] else: value.shape[0] * value.shape[1]
      if data.len != size:
        raise newException(ValueError, "Invalid Spectron tensor length for " & name)
      value.data = data
    for i in 0 ..< result.blocks.len:
      let p = &"block{i}."
      let hidden = result.blocks[i].ff.fc1.outF
      result.blocks[i].router = newLinear(embedDim, count, false)
      restoreExpert(p & "router.weight", result.blocks[i].router.weight)
      restoreExpert(p & "router.bias", result.blocks[i].router.bias)
      result.blocks[i].extraExperts = newSeq[FeedForward](count - 1)
      for e in 0 ..< count - 1:
        let q = p & &"ff{e + 1}."
        template expert: untyped = result.blocks[i].extraExperts[e]
        expert = FeedForward(fc1: newLinear(embedDim, hidden, false),
                             fc2: newLinear(hidden, embedDim, false))
        restoreExpert(q & "fc1.weight", expert.fc1.weight)
        restoreExpert(q & "fc1.bias", expert.fc1.bias)
        restoreExpert(q & "fc2.weight", expert.fc2.weight)
        restoreExpert(q & "fc2.bias", expert.fc2.bias)
  if HrmLayoutKey in lookup:
    let layout = dequantizeTensor(lookup[HrmLayoutKey])
    if layout.len != 4:
      raise newException(ValueError, "Invalid Spectron HRM layout")
    for value in layout:
      if not finite32(value) or value < 1 or value > 65_536'f32 or floor(value) != value:
        raise newException(ValueError, "Invalid Spectron HRM setting")
    result.hrm = HrmConfig(lLayers: int(layout[0]), cycles: int(layout[1]),
                           lSteps: int(layout[2]), segments: int(layout[3]))
    result.validateHrm()
    restore("hrm.normL.gamma", result.hrmNormL.gamma)
    restore("hrm.normL.beta", result.hrmNormL.beta)
    restore("hrm.normH.gamma", result.hrmNormH.gamma)
    restore("hrm.normH.beta", result.hrmNormH.beta)
    restore("hrm.normX.gamma", result.hrmNormX.gamma)
    restore("hrm.normX.beta", result.hrmNormX.beta)
  if MoeLayoutKey in lookup:
    let layout = dequantizeTensor(lookup[MoeLayoutKey])
    if layout.len != 3:
      raise newException(ValueError, "Invalid Spectron MoE layout")
    for size in layout:
      if not finite32(size) or size < 1 or size > 16_777_216'f32 or floor(size) != size:
        raise newException(ValueError, "Invalid Spectron MoE dimension")
    let (count, width, depth) = (int(layout[0]), int(layout[1]), int(layout[2]))
    if int64(count) * depth > sd.len div 6:
      raise newException(ValueError, "Missing Spectron expert tensors")
    result.mixture = newMixture(embedDim, count, width, depth, initializeWeights = false)
    proc restoreMoe(name: string, value: var Tensor) =
      if name notin lookup or lookup[name].shape != value.shape:
        raise newException(ValueError, "Missing or incorrectly shaped Spectron tensor " & name)
      let data = dequantizeTensor(lookup[name])
      let size = if value.shape.len == 1: value.shape[0] else: value.shape[0] * value.shape[1]
      if data.len != size:
        raise newException(ValueError, "Invalid Spectron tensor length for " & name)
      value.data = data
    restoreMoe("moe.norm.gamma", result.mixture.norm.gamma)
    restoreMoe("moe.norm.beta", result.mixture.norm.beta)
    restoreMoe("moe.router.weight", result.mixture.router.weight)
    restoreMoe("moe.router.bias", result.mixture.router.bias)
    for i, expert in result.mixture.experts:
      for j in 0 ..< expert.layers.len:
        let key = expertLayerKey(i, j)
        template restoreLayer(name: string, value: var Tensor) = restoreMoe(key & name, value)
        visitExpertLayer(expert.layers[j], restoreLayer)

const MetaStepKey = "__meta_step__"
  ## A "fake" tensor name (shape [1], kind qkFp32Raw) used to hide the trained step
  ## count in the state dict - NO need to change the NIMQ2 binary format, old
  ## files (without this key) still load normally (step defaults to 0).

proc checkpointArch(m: NimformerModelSpectron): array[5, int] =
  let ffMult = m.blocks[0].ff.fc1.outF div m.embed.dim
  [m.vocab, m.embed.dim, m.blocks[0].attn.nHeads, m.blocks.len, ffMult]

proc saveCheckpoint*(m: NimformerModelSpectron, path: string, step: int = 0) =
  ## arch = [vocab, embedDim, nHeads, nLayers, ffMult] - exactly the array[5,int]
  ## saveQuantStateDict expects (no separate format needed).
  ## `step` = the number of training steps completed UP TO this checkpoint, saved
  ## alongside so resume uses the right step instead of always going back to step 1.
  var sd = modelToStateDict(m)
  sd.add((MetaStepKey, quantizeTensor(@[float32(step)], @[1], qkFp32Raw)))
  saveQuantStateDict(path, m.checkpointArch(), sd)

proc loadCheckpoint*(path: string): tuple[model: NimformerModelSpectron, step: int] =
  let (arch, sd, _) = loadQuantStateDict(path, mapped = true)
  var step = 0
  var sdModel: seq[(string, QuantTensor)] = @[]
  for (name, qt) in sd:
    if name == MetaStepKey:
      let v = dequantizeTensor(qt)
      if v.len > 0: step = int(v[0])
    elif not name.startsWith("__packed."):
      sdModel.add((name, qt))
  result.model = stateDictToModel(sdModel, arch[0], arch[1], arch[2], arch[3], arch[4])
  result.step = step

proc checkAndClipGradients(grads: var SpectronGrads, limit: float32): float64 =
  template eachGradient(body: untyped) =
    for gradient {.inject.} in [addr grads.dEmbed, addr grads.dOutProjW, addr grads.dOutProjB,
                               addr grads.dFinalNormG, addr grads.dFinalNormB,
                               addr grads.dHrmNormLG, addr grads.dHrmNormLB,
                               addr grads.dHrmNormHG, addr grads.dHrmNormHB,
                               addr grads.dHrmNormXG, addr grads.dHrmNormXB,
                               addr grads.mixture.routerW, addr grads.mixture.routerB,
                               addr grads.mixture.normG, addr grads.mixture.normB]:
      body
    for blockGrad in grads.dBlocks.mitems:
      for value in fields(blockGrad):
        let gradient {.inject.} = addr value
        body
    for layers in grads.mixture.expertLayers.mitems:
      for layer in layers.mitems:
        for value in fields(layer):
          let gradient {.inject.} = addr value
          body
    for moe in grads.dBlockMoe.mitems:
      for gradient {.inject.} in [addr moe.routerW, addr moe.routerB]:
        body
      for expert in moe.experts.mitems:
        for value in fields(expert):
          let gradient {.inject.} = addr value
          body

  var squaredNorm = 0.0
  eachGradient:
    for value in gradient[].data:
      squaredNorm += float64(value) * float64(value)
  if squaredNorm.classify in {fcNan, fcInf, fcNegInf}:
    raise newException(SpectronNumericalError, "Non-finite Spectron gradient norm")
  result = sqrt(squaredNorm)
  if limit > 0 and result > float64(limit):
    let scale = float64(limit) / result
    eachGradient:
      for value in gradient[].data.mitems:
        value = float32(float64(value) * scale)

proc applyGradients(m: var NimformerModelSpectron, adam: var ModelAdamState,
                    grads: SpectronGrads, ctx: Backend, lr, beta2: float32, requantizeEvery: int) =
  # GPU: Adam is 1 micro-kernel / parameter (adamStepFusedGpu). Only the periodic APF
  # requantize step (every `requantizeEvery` steps) still runs on the host - customfloat has no
  # GPU kernel yet. Non-GPU backends: the original apfAdamStep.
  let gpu = isGpuCtx(ctx)
  proc apfAdamStep(param: var Tensor, grad: Tensor, state: var ApfAdamState) =
    if gpu:
      inc state.step
      adamStepFusedGpu(ctx, param.data, grad.data, state.m, state.v, state.step, lr, b2 = beta2)
    else:
      discard nimformer.apfAdamStep(param, grad, state, lr, b2 = beta2, requantizeEvery = int.high)
    for i in 0 ..< param.data.len:
      if not finite32(param.data[i]) or not finite32(state.m[i]) or
          not finite32(state.v[i]) or state.v[i] < 0:
        raise newException(SpectronNumericalError, "Non-finite weight or invalid Adam moment")
    if requantizeEvery > 0 and state.step mod requantizeEvery == 0:
      let cf = buildCustomDtypeForTensor(param.data, grad.data)
      let quantized = decodeArray(encodeArray(param.data, cf), cf)
      for value in quantized:
        if not finite32(value):
          raise newException(SpectronNumericalError, "Non-finite APF weight")
      param.data = quantized

  apfAdamStep(m.outProj.weight, grads.dOutProjW, adam.outProjW)
  apfAdamStep(m.outProj.bias, grads.dOutProjB, adam.outProjB)
  apfAdamStep(m.embed.weight, grads.dEmbed, adam.embed)
  if m.useFinalNorm:
    apfAdamStep(m.finalNorm.gamma, grads.dFinalNormG, adam.finalNormG)
    apfAdamStep(m.finalNorm.beta, grads.dFinalNormB, adam.finalNormB)
  if m.hrmEnabled:
    apfAdamStep(m.hrmNormL.gamma, grads.dHrmNormLG, adam.hrmNormLG)
    apfAdamStep(m.hrmNormL.beta, grads.dHrmNormLB, adam.hrmNormLB)
    apfAdamStep(m.hrmNormH.gamma, grads.dHrmNormHG, adam.hrmNormHG)
    apfAdamStep(m.hrmNormH.beta, grads.dHrmNormHB, adam.hrmNormHB)
    apfAdamStep(m.hrmNormX.gamma, grads.dHrmNormXG, adam.hrmNormXG)
    apfAdamStep(m.hrmNormX.beta, grads.dHrmNormXB, adam.hrmNormXB)
  if m.mixture.experts.len > 0:
    apfAdamStep(m.mixture.norm.gamma, grads.mixture.normG, adam.mixture.normG)
    apfAdamStep(m.mixture.norm.beta, grads.mixture.normB, adam.mixture.normB)
    apfAdamStep(m.mixture.router.weight, grads.mixture.routerW, adam.mixture.routerW)
    apfAdamStep(m.mixture.router.bias, grads.mixture.routerB, adam.mixture.routerB)
  for i in 0 ..< m.mixture.experts.len:
    if grads.mixture.expertLayers[i].len == 0: continue
    # The candidate shares inactive experts with the previous training state.
    # Stage only the experts participating in this step.
    let current = m.mixture.experts[i]
    var next: SpectronExpert
    new(next)
    next[] = current[]
    var moments: ExpertAdam
    if adam.mixture.experts[i] == nil:
      moments = newExpertAdam(current)
    else:
      new(moments)
      moments[] = adam.mixture.experts[i][]
    for j in 0 ..< next.layers.len:
      template layer: untyped = next.layers[j]
      template g: untyped = grads.mixture.expertLayers[i][j]
      template a: untyped = moments.layers[j]
      apfAdamStep(layer.ff.fc1.weight, g.upW, a.upW)
      apfAdamStep(layer.ff.fc1.bias, g.upB, a.upB)
      apfAdamStep(layer.ff.fc2.weight, g.downW, a.downW)
      apfAdamStep(layer.ff.fc2.bias, g.downB, a.downB)
      apfAdamStep(layer.norm.gamma, g.normG, a.normG)
      apfAdamStep(layer.norm.beta, g.normB, a.normB)
    m.mixture.experts[i] = next
    adam.mixture.experts[i] = moments

  for i in 0 ..< m.blocks.len:
    template g: untyped = grads.dBlocks[i]
    template a: untyped = adam.blocks[i]
    apfAdamStep(m.blocks[i].attn.qkvProj.weight, g.dAttnQkvW, a.attnQkvW)
    apfAdamStep(m.blocks[i].attn.qkvProj.bias, g.dAttnQkvB, a.attnQkvB)
    apfAdamStep(m.blocks[i].attn.outProj.weight, g.dAttnOutW, a.attnOutW)
    apfAdamStep(m.blocks[i].attn.outProj.bias, g.dAttnOutB, a.attnOutB)
    apfAdamStep(m.blocks[i].mamba.inProj.weight, g.dMambaInW, a.mambaInW)
    apfAdamStep(m.blocks[i].mamba.inProj.bias, g.dMambaInB, a.mambaInB)
    apfAdamStep(m.blocks[i].mamba.outProj.weight, g.dMambaOutW, a.mambaOutW)
    apfAdamStep(m.blocks[i].mamba.outProj.bias, g.dMambaOutB, a.mambaOutB)
    apfAdamStep(m.blocks[i].fuseGate.weight, g.dFuseW, a.fuseW)
    apfAdamStep(m.blocks[i].fuseGate.bias, g.dFuseB, a.fuseB)
    apfAdamStep(m.blocks[i].ff.fc1.weight, g.dFf1W, a.ff1W)
    apfAdamStep(m.blocks[i].ff.fc1.bias, g.dFf1B, a.ff1B)
    apfAdamStep(m.blocks[i].ff.fc2.weight, g.dFf2W, a.ff2W)
    apfAdamStep(m.blocks[i].ff.fc2.bias, g.dFf2B, a.ff2B)
    apfAdamStep(m.blocks[i].ln1.gamma, g.dLn1G, a.ln1G)
    apfAdamStep(m.blocks[i].ln1.beta, g.dLn1B, a.ln1B)
    apfAdamStep(m.blocks[i].ln2.gamma, g.dLn2G, a.ln2G)
    apfAdamStep(m.blocks[i].ln2.beta, g.dLn2B, a.ln2B)
  for i in 0 ..< grads.dBlockMoe.len:
    template g: untyped = grads.dBlockMoe[i]
    template a: untyped = adam.blockMoe[i]
    apfAdamStep(m.blocks[i].router.weight, g.routerW, a.routerW)
    apfAdamStep(m.blocks[i].router.bias, g.routerB, a.routerB)
    for e in 0 ..< m.blocks[i].extraExperts.len:
      template expert: untyped = m.blocks[i].extraExperts[e]
      apfAdamStep(expert.fc1.weight, g.experts[e].dFf1W, a.experts[e].ff1W)
      apfAdamStep(expert.fc1.bias, g.experts[e].dFf1B, a.experts[e].ff1B)
      apfAdamStep(expert.fc2.weight, g.experts[e].dFf2W, a.experts[e].ff2W)
      apfAdamStep(expert.fc2.bias, g.experts[e].dFf2B, a.experts[e].ff2B)

type SpectronTrainingStep = object
  loss: float32
  gradNorm, balanceLoss: float64
  routes: seq[int]

proc addInto(total: var Tensor, value: Tensor) =
  if total.data.len == 0:
    total = value
  elif value.data.len > 0:
    if total.data.len != value.data.len:
      raise newException(ValueError, "Mismatched gradient shapes across HRM segments")
    for i in 0 ..< total.data.len: total.data[i] += value.data[i]

proc addTupleInto[T: tuple](total: var T, value: T) =
  for totalName, totalField in fieldPairs(total):
    for valueName, valueField in fieldPairs(value):
      when totalName == valueName and totalField is Tensor:
        addInto(totalField, valueField)

proc accumulate(total: var SpectronGrads, grads: SpectronGrads) =
  ## Sum the gradients of one HRM segment into the step total.
  addInto(total.dOutProjW, grads.dOutProjW)
  addInto(total.dOutProjB, grads.dOutProjB)
  addInto(total.dFinalNormG, grads.dFinalNormG)
  addInto(total.dFinalNormB, grads.dFinalNormB)
  addInto(total.dEmbed, grads.dEmbed)
  addInto(total.dHrmNormLG, grads.dHrmNormLG)
  addInto(total.dHrmNormLB, grads.dHrmNormLB)
  addInto(total.dHrmNormHG, grads.dHrmNormHG)
  addInto(total.dHrmNormHB, grads.dHrmNormHB)
  addInto(total.dHrmNormXG, grads.dHrmNormXG)
  addInto(total.dHrmNormXB, grads.dHrmNormXB)
  if total.dBlocks.len == 0:
    total.dBlocks = grads.dBlocks
  else:
    for i in 0 ..< total.dBlocks.len: addTupleInto(total.dBlocks[i], grads.dBlocks[i])
  if total.dBlockMoe.len == 0:
    total.dBlockMoe = grads.dBlockMoe
  else:
    for i in 0 ..< total.dBlockMoe.len:
      template sum: untyped = total.dBlockMoe[i]
      template part: untyped = grads.dBlockMoe[i]
      addInto(sum.routerW, part.routerW)
      addInto(sum.routerB, part.routerB)
      for e in 0 ..< sum.experts.len: addTupleInto(sum.experts[e], part.experts[e])
      for e, count in part.routes: sum.routes[e] += count
      sum.balanceLoss += part.balanceLoss
  addInto(total.mixture.routerW, grads.mixture.routerW)
  addInto(total.mixture.routerB, grads.mixture.routerB)
  addInto(total.mixture.normG, grads.mixture.normG)
  addInto(total.mixture.normB, grads.mixture.normB)
  total.mixture.balanceLoss += grads.mixture.balanceLoss
  if total.mixture.routes.len == 0:
    total.mixture.routes = grads.mixture.routes
  else:
    for i, count in grads.mixture.routes: total.mixture.routes[i] += count
  if total.mixture.expertLayers.len == 0:
    total.mixture.expertLayers = grads.mixture.expertLayers
  else:
    for i, layers in grads.mixture.expertLayers:
      if layers.len == 0: continue
      if total.mixture.expertLayers[i].len == 0:
        total.mixture.expertLayers[i] = layers
      else:
        for j in 0 ..< layers.len: addTupleInto(total.mixture.expertLayers[i][j], layers[j])

type SpectronGradientStep = object
  ## Gradients of one batch before clipping and the optimizer update. `weight`
  ## is the batch's target count, with each EOS target counted `eosWeight`
  ## times. Steps computed on separate rows of a batch merge into the gradient
  ## of the whole batch as sum(weight_k * gradient_k) / sum(weight_k).
  grads: SpectronGrads
  loss: float32
  weight, balanceLoss: float64
  routes: seq[int]

proc computeGradients(m: NimformerModelSpectron, idsBatch, targetsBatch: seq[seq[int]],
                      ctx: Backend, eosWeight = 1'f32): SpectronGradientStep =
  ## Forward and backward only. A batch without targets returns weight 0.
  # HRM deep supervision: every segment is supervised from the previous
  # segment's detached state. Segment gradients are averaged into one update
  # so the optimizer step count stays equal to the training step.
  let segments = if m.hrmEnabled: m.hrm.segments else: 1
  let eos = m.eosTokenId
  var eosOffsets: seq[int]
  if eos >= 0 and eosWeight > 1:
    let context = idsBatch[0].len
    for row, targets in targetsBatch:
      for position, target in targets:
        if target == eos: eosOffsets.add((row * context + position) * m.vocab)
  var carry: HrmCarry
  template grads: untyped = result.grads
  var lossSum = 0.0
  for _ in 0 ..< segments:
    let cache = m.forwardForBackward(idsBatch, ctx, carry)
    let logits = m.outProj.forward(cache.headInput, ctx)
    var ce = checkedCrossEntropy(logits, targetsBatch, ctx)
    if ce.nValid == 0: return SpectronGradientStep()
    result.weight = float64(ce.nValid)
    if eosOffsets.len > 0:
      var eosLoss = 0.0
      for offset in eosOffsets:
        var peak = float64(logits.data[offset])
        for id in 1 ..< m.vocab: peak = max(peak, float64(logits.data[offset + id]))
        var total = 0.0
        for id in 0 ..< m.vocab: total += exp(float64(logits.data[offset + id]) - peak)
        eosLoss += peak - float64(logits.data[offset + eos]) + ln(total)
      let weightedCount = float64(ce.nValid) + (float64(eosWeight) - 1) * float64(eosOffsets.len)
      result.weight = weightedCount
      let scale = float32(float64(ce.nValid) / weightedCount)
      ce.loss = float32((float64(ce.loss) * float64(ce.nValid) + (float64(eosWeight) - 1) * eosLoss) / weightedCount)
      for value in ce.dLogits.data.mitems: value *= scale
      for offset in eosOffsets:
        for id in 0 ..< m.vocab: ce.dLogits.data[offset + id] *= eosWeight
    if segments > 1:
      let scale = 1'f32 / float32(segments)
      for value in ce.dLogits.data.mitems: value *= scale
    grads.accumulate(m.backwardCached(idsBatch, ce.dLogits, cache, ctx))
    lossSum += float64(ce.loss)
  grads.mixture.balanceLoss /= float64(segments)
  result.loss = float32(lossSum / float64(segments))
  result.balanceLoss = grads.mixture.balanceLoss
  result.routes = move(grads.mixture.routes)
  if result.routes.len == 0 and grads.dBlockMoe.len > 0:
    # Upcycled blocks: tokens per expert summed over blocks, balance loss averaged.
    result.routes = newSeq[int](m.blockExpertCount)
    for moe in grads.dBlockMoe:
      for e, count in moe.routes: result.routes[e] += count
      result.balanceLoss += moe.balanceLoss / float64(segments * grads.dBlockMoe.len)

proc applyTrainingStep(m: var NimformerModelSpectron, adam: var ModelAdamState,
                       step: var SpectronGradientStep, ctx: Backend,
                       lr, beta2, maxGradNorm: float32, requantizeEvery: int): SpectronTrainingStep =
  ## Clips the gradients and applies one Adam update. A batch of weight 0 does not
  ## update. A failed numeric check leaves the model and optimizer as they were.
  if step.weight <= 0: return
  result.loss = step.loss
  result.gradNorm = step.grads.checkAndClipGradients(maxGradNorm)
  result.balanceLoss = step.balanceLoss
  result.routes = step.routes

  # Keep the current state live until the proposed update passes the numeric checks.
  var nextModel = m
  var nextAdam = adam
  nextModel.applyGradients(nextAdam, step.grads, ctx, lr, beta2, requantizeEvery)
  m = move(nextModel)
  adam = move(nextAdam)

proc checkedTrainStep(m: var NimformerModelSpectron, adam: var ModelAdamState,
                      idsBatch, targetsBatch: seq[seq[int]], ctx: Backend,
                      lr, beta2, maxGradNorm: float32, requantizeEvery: int,
                      eosWeight = 1'f32): SpectronTrainingStep =
  var step = m.computeGradients(idsBatch, targetsBatch, ctx, eosWeight)
  m.applyTrainingStep(adam, step, ctx, lr, beta2, maxGradNorm, requantizeEvery)

proc trainStep*(m: var NimformerModelSpectron, adam: var ModelAdamState,
                idsBatch, targetsBatch: seq[seq[int]], ctx: Backend,
                lr: float32 = 3e-4'f32, requantizeEvery: int = 50,
                maxGradNorm: float32 = 0): float32 =
  ## Update only from finite loss and gradients. A failed Adam or APF update
  ## leaves the model and optimizer at the previous step.
  checkedTrainStep(m, adam, idsBatch, targetsBatch, ctx, lr, 0.999'f32,
                   maxGradNorm, requantizeEvery).loss

# ═══════════════════════════════════════════════════════════════
# INFERENCE: greedy / temperature sampling, autoregressive
# ═══════════════════════════════════════════════════════════════
proc sampleFromLogits(logits: seq[float32], temperature: float32, rng: var Rand): int =
  if temperature <= 0'f32:
    # greedy
    var best = 0
    var bestV = logits[0]
    for i in 1 ..< logits.len:
      if logits[i] > bestV:
        bestV = logits[i]; best = i
    return best
  var probs = newSeq[float32](logits.len)
  var maxL = logits[0]
  for v in logits:
    if v > maxL: maxL = v
  var sum = 0'f32
  for i in 0 ..< logits.len:
    probs[i] = exp((logits[i] - maxL) / temperature)
    sum += probs[i]
  let r = float32(rng.rand(1.0)) * sum
  var acc = 0'f32
  for i in 0 ..< probs.len:
    acc += probs[i]
    if acc >= r: return i
  return probs.len - 1

proc generate*(m: NimformerModelSpectron, promptIds: seq[int], maxNewTokens: int,
               ctx: Backend, temperature: float32 = 0'f32, seed: int64 = 1234): seq[int] =
  ## Simple autoregressive text generation (no KV cache: the whole sequence is
  ## re-run each step - enough for the demo/test; for long sequences a KV cache
  ## can be added later without changing the result).
  var rng = initRand(seed)
  result = promptIds
  for _ in 0 ..< maxNewTokens:
    let logits = m.forward(result, ctx)   # [T, vocab]
    let T = logits.shape[0]
    let V = logits.shape[1]
    let lastLogits = logits.data[(T - 1) * V ..< T * V]
    let nextId =
      if isGpuCtx(ctx) and temperature <= 0'f32:
        int(beArgmaxIndexGpu(ctx, lastLogits, 1, V, 1).idx[0])   # greedy on the GPU
      else: sampleFromLogits(lastLogits, temperature, rng)
    result.add(nextId)
    if nextId == m.eosTokenId: break

# ═══════════════════════════════════════════════════════════════
# Packed training CLI. Use --raw-demo to train on Dolly and code JSONLs.
# ═══════════════════════════════════════════════════════════════
when isMainModule:
  include packed_training
  if paramCount() != 1 or paramStr(1) != "--raw-demo":
    try:
      trainPacked()
    except CatchableError as error:
      quit("[packed] " & error.msg, 1)
    quit(0)

  randomize(1234)
  createDir("test/spectron/models")
  let ctx = newBackend()

  # ---- Load the raw text corpus from files in the repo, fallback when missing ----
  proc loadCorpusText(path: string): string =
    if fileExists(path):
      result = readFile(path)
    else:
      stderr.writeLine("[corpus] Not found: " & path)

  proc loadCodeCorpusText(path: string, maxExamples: int): string =
    if not fileExists(path):
      stderr.writeLine("[corpus] Not found: " & path)
      return
    var examples = newSeqOfCap[string](maxExamples)
    var seen = 0
    for line in lines(path):
      try:
        let row = parseJson(line)
        if row.kind != JObject: continue
        let topic =
          if row.hasKey("topic") and row["topic"].kind == JString: row["topic"].getStr()
          elif row.hasKey("context") and row["context"].kind == JString: row["context"].getStr()
          else: ""
        let language = if row.hasKey("language") and row["language"].kind == JString: row["language"].getStr() else: ""
        let code = if row.hasKey("code") and row["code"].kind == JString: row["code"].getStr() else: ""
        let note =
          if row.hasKey("note") and row["note"].kind == JString: row["note"].getStr()
          elif row.hasKey("explanation") and row["explanation"].kind == JString: row["explanation"].getStr()
          else: ""
        if topic.len == 0 or language.len == 0 or code.len == 0: continue
        let prompt = "Write " & language & " code for: " & topic & "\n" &
          (if note.len > 0: note & "\n" else: "") & code
        inc seen
        if examples.len < maxExamples:
          examples.add(prompt)
        else:
          let slot = rand(seen - 1)
          if slot < maxExamples: examples[slot] = prompt
      except JsonParsingError:
        continue
    for example in examples:
      if result.len > 0: result.add("\n\n")
      result.add(example)
    echo &"[corpus] Reservoir {examples.len} examples from {seen} valid rows: {path}"

  var corpusParts = @[loadCorpusText(CFG_CORPUS_PATH)]
  for path in CFG_CODE_CORPUS_PATHS:
    corpusParts.add(loadCodeCorpusText(path, CFG_CODE_EXAMPLES_PER_FILE))
  var rawCorpus = ""
  var bpeTrainSlice = ""
  let perSourceBpeChars = max(1, CFG_BPE_TRAIN_CHARS div corpusParts.len)
  for part in corpusParts:
    if part.len == 0: continue
    if rawCorpus.len > 0: rawCorpus.add('\n')
    rawCorpus.add(part)
    # Take a slice from each source so the tokenizer learns both dialogue and Python,
    # without the first Dolly file eating the whole BPE training budget.
    bpeTrainSlice.add(part[0 ..< min(part.len, perSourceBpeChars)])
    bpeTrainSlice.add('\n')
  if rawCorpus.len == 0:
    rawCorpus = "Nimformer Spectron demo corpus. ".repeat(200)
    bpeTrainSlice = rawCorpus[0 ..< min(rawCorpus.len, CFG_BPE_TRAIN_CHARS)]
  echo "== Training the BPE tokenizer (or reloading it if present) =="
  let tok = getOrTrainBPE(bpeTrainSlice, CFG_NUM_MERGES)
  let vocab = tok.vocabSize
  echo &"Tokenizer: vocab_size = {vocab} (256 base bytes + {tok.merges.len} merges)"

  var model: NimformerModelSpectron
  var startStep = 0   # steps trained up to the loaded checkpoint (0 when training from scratch)
  if fileExists(CFG_CHECKPOINT_PATH):
    echo &"== Found checkpoint {CFG_CHECKPOINT_PATH} -> reloading to resume training =="
    (model, startStep) = loadCheckpoint(CFG_CHECKPOINT_PATH)
    echo &"  -> resuming from step {startStep + 1} (checkpoint trained {startStep} steps)"
    if not model.useFinalNorm:
      model.useFinalNorm = true
      echo "  -> enabling the final LayerNorm before the lm head to stabilise the old checkpoint's logits"
  else:
    model = newNimformerModelSpectron(vocab, CFG_EMBED_DIM, CFG_N_HEADS, CFG_N_LAYERS,
                                        CFG_FF_MULT, useSession = true)
  var adam = newModelAdamState(model)
  if startStep > 0:
    echo "  [resume] Adam moments were not saved; the optimizer restarts from step 0"

  # Encode the whole corpus once with the trained BPE, shared by sampling.
  var corpusIds = encodeBPE(tok, rawCorpus)
  var rawTokenMemory = newRawTokenMemory(tok, move(corpusIds))
  doAssert rawTokenMemory.tokenCount > CFG_SEQ_LEN + 1,
    "The corpus is too short for the training demo"
  echo &"[raw-token-memory] indexed {rawTokenMemory.tokenCount} raw BPE tokens; " &
       "Linear++ and Mamba2 scan batches will retain their corpus windows"

  proc lrAt(step, startStep: int): float32 =
    ## Warmup + cosine schedule. The decay follows the global step, so a resumed run continues
    ## where the checkpoint stopped instead of jumping back to the peak. Adam moments are not
    ## saved, so every run (fresh or resumed) warms up again from its own first step - a full
    ## LR step on zeroed moments is what makes the loss spike right after a resume.
    ## A run resumed past CFG_LR_DECAY_STEPS would otherwise sit at CFG_MIN_LR forever, so it
    ## restarts a cosine over its own CFG_N_STEPS, from CFG_RESUME_LR down to CFG_RESUME_MIN_LR.
    var peak = float64(CFG_LR)
    var lrFloor = float64(CFG_MIN_LR)
    var progress = clamp(float64(step) / float64(max(1, CFG_LR_DECAY_STEPS)), 0.0, 1.0)
    if startStep >= CFG_LR_DECAY_STEPS:
      peak = float64(CFG_RESUME_LR)
      lrFloor = float64(CFG_RESUME_MIN_LR)
      progress = clamp(float64(step - startStep) / float64(max(1, CFG_N_STEPS)), 0.0, 1.0)
    let cosine = 0.5 * (1.0 + cos(PI * progress))
    let decayed = lrFloor + (peak - lrFloor) * cosine
    let local = step - startStep
    let warm = if CFG_WARMUP_STEPS > 0: min(1.0, float64(local) / float64(CFG_WARMUP_STEPS)) else: 1.0
    float32(decayed * warm)

  # Seeded by the resume point: a fixed seed made every resumed run train on the same batches.
  var rng = initRand(42 + startStep)
  echo &"== Starting demo training: {CFG_N_STEPS} steps (from step {startStep + 1}), batch={CFG_BATCH_SIZE}, seq={CFG_SEQ_LEN} =="
  # The loop runs the NEXT CFG_N_STEPS steps after startStep (not
  # always back to step 1) - resume uses the step count saved in the checkpoint.
  var lossSum = 0.0
  var lossCount = 0
  for step in (startStep + 1) .. (startStep + CFG_N_STEPS):
    let tokenBatch = rawTokenMemory.sampleRawTokenBatch(
      CFG_BATCH_SIZE, CFG_SEQ_LEN, step, rng)
    let lr = lrAt(step, startStep)
    let loss = trainStep(model, adam, tokenBatch.ids, tokenBatch.targets, ctx, lr = lr,
                          requantizeEvery = CFG_REQUANTIZE_EVERY)
    lossSum += float64(loss)
    inc lossCount
    if step mod CFG_LOG_EVERY == 0 or step == startStep + 1 or step == startStep + CFG_N_STEPS:
      let meanLoss = lossSum / float64(lossCount)
      echo &"step {step:>5} | lr = {lr:.2e} | loss = {loss:.4f} | mean_loss({lossCount}) = {meanLoss:.4f}"
      lossSum = 0.0
      lossCount = 0

    if step mod CFG_CHECKPOINT_EVERY == 0:
      saveCheckpoint(model, CFG_CHECKPOINT_PATH, step)
      if step mod CFG_LOG_EVERY == 0 or step == startStep + CFG_CHECKPOINT_EVERY:
        echo &"  [checkpoint] saved {CFG_CHECKPOINT_PATH} (step {step})"

  saveCheckpoint(model, CFG_CHECKPOINT_PATH, startStep + CFG_N_STEPS)
  echo &"== Saved the final checkpoint: {CFG_CHECKPOINT_PATH} =="
  echo "[raw-token-memory] captured ", rawTokenMemory.windows.len,
       " training windows (", rawTokenMemory.windows.len * CFG_SEQ_LEN,
       " Linear++/scan input-token uses)"

  echo "== Test generation (greedy) from a new sentence =="
  let promptIds = encodeBPE(tok, CFG_GEN_PROMPT)
  let outIds = model.generate(promptIds, maxNewTokens = CFG_GEN_MAX_NEW_TOKENS, ctx = ctx,
                               temperature = CFG_GEN_TEMPERATURE)
  echo "Output: ", decodeBPEStr(tok, outIds)

  closeBackend(ctx)
