## Fixed-shape Spectron forward in one GPU session. Training keeps the
## activation-caching forward and backward in test_nimformer.
import std/sets
import mamba2_full_vm as spectronVm
import vendor/bybylang/gpubackend as byby
import vendor/bybylang/backends/vulkan/vulkan_driver as spectronVk

type
  DecodeLinear = object
    weight, bias: SessionHandle
    input, output: int

  DecodeNorm = object
    gamma, beta, params: SessionHandle
    eps: float32

  DecodeExpertProjection = object
    weight: SessionHandle
    kernel: string
    output: int

  DecodeBlock = object
    ln1, ln2: DecodeNorm
    qkv, attnOut, ssdIn, ssdOut, fuse, up, down, router: DecodeLinear
    decay: SessionHandle
    expertUp, expertDown: DecodeExpertProjection
    routeKernel: string
    experts: int

  SpectronDecodePlan* = ref object
    ctx: Backend
    be: GpuBackend
    batch, context, dim, rows, maxPositions: int
    lp: spectronVm.LpLay
    ssd: SsdLay
    scans: seq[tuple[step: MvmStep, name: string]]
    ssdScan: MvmStep
    ssdName, normKernel: string
    kernels: Table[string, string]
    lpParallel: bool
    blocks: seq[DecodeBlock]
    head: DecodeLinear
    final, hrmX, hrmL, hrmH: DecodeNorm
    owned: seq[SessionHandle]
    embedding, zero, indexBuffer, x, normalized, zL, zH, inputNorm: SessionHandle
    proj, lpMem, ssdMem, scanOutput, attn, mamba, fused, gate: SessionHandle
    expanded, ffOut, scores, route, routeReadback: SessionHandle
    selected, headNorm, output, readback, tailNormParams: SessionHandle
    inputIndices: seq[float32]
    routedBlocks: seq[int]

# R0 is the global thread index. Keep the division half an index away from
# an integer boundary before converting its quotient to an integer.
proc decodeRow(p: var VmProgram, width: int) =
  p.emitRToU(0, 0)
  p.emitAddConst(1, 0, 0.5'f32)
  p.emitMulConst(1, 1, 1'f32 / float32(width))
  p.emitRToU(1, 1)
  p.emitUMulK(2, 1, uint32(width))
  p.emitUToR(2, 2)
  p.emitSub(2, 0, 2)
  p.emitRToU(2, 2)

proc decodeBiasProgram(): VmProgram =
  ## Constant buffer is [row width | bias].
  var p: VmProgram
  p.emitUConst(3, 0)
  p.emitULoadConstF(3, 3)
  p.emitRToU(0, 0)
  p.emitAddConst(1, 0, 0.5'f32)
  p.emitDiv(1, 1, 3)
  p.emitRToU(1, 1)
  p.emitUToR(1, 1)
  p.emitMul(2, 1, 3)
  p.emitSub(2, 0, 2)
  p.emitRToU(2, 2)
  p.emitULoadConstF(4, 2, 1)
  p.emitULoadF32(5, 0)
  p.emitAdd(5, 5, 4)
  p.emitUStoreF32(5, 0)
  p.emitHalt()
  p

proc decodeNormProgram(dim: int): VmProgram =
  ## One thread per row. The constant buffer holds [eps | gamma | beta].
  var p: VmProgram
  let invDim = 1'f32 / float32(dim)
  p.emitRToU(0, 0)
  p.emitUMulK(1, 0, uint32(dim))
  p.emitLoadConstF32(1, float32(dim))
  p.emitLoadConstF32(2, 0)
  p.emitUAddK(2, 1, 0)
  sessionVmForGpu(p, 1):
    p.emitULoadIn(3, 2)
    p.emitAdd(2, 2, 3)
    p.emitUAddK(2, 2, 1)
  p.emitMulConst(2, 2, invDim)
  p.emitLoadConstF32(4, 0)
  p.emitUAddK(2, 1, 0)
  sessionVmForGpu(p, 1):
    p.emitULoadIn(3, 2)
    p.emitSub(3, 3, 2)
    p.emitFma(4, 3, 3, 4)
    p.emitUAddK(2, 2, 1)
  p.emitUConst(3, 0)
  p.emitULoadConstF(5, 3)
  p.emitMulConst(4, 4, invDim)
  p.emitAdd(4, 4, 5)
  p.emitRsqrt(4, 4)
  p.emitUAddK(2, 1, 0)
  sessionVmForGpu(p, 1):
    p.emitULoadIn(3, 2)
    p.emitSub(3, 3, 2)
    p.emitMul(3, 3, 4)
    p.emitULoadConstF(5, 3, 1)
    p.emitULoadConstF(6, 3, uint32(dim + 1))
    p.emitFma(3, 3, 5, 6)
    p.emitUStoreF32(3, 2)
    p.emitUAddK(2, 2, 1)
    p.emitUAddK(3, 3, 1)
  p.emitHalt()
  p

proc decodeConcatProgram(dim: int): VmProgram =
  var p: VmProgram
  p.decodeRow(2 * dim)
  p.emitUMulK(3, 1, uint32(dim))
  p.emitUAdd(3, 3, 2)
  p.emitUToR(3, 2)
  p.emitLoadConstF32(4, float32(dim))
  p.emitCmpLt(5, 3, 4)
  sessionVmIfGpu(p, 5):
    p.emitULoadIn(6, 3)
    p.emitUStoreF32(6, 0)
  p.emitLoadConstF32(4, 1)
  p.emitSub(5, 4, 5)
  sessionVmIfGpu(p, 5):
    p.emitUAddK(3, 3, 0'u32 - uint32(dim))
    p.emitULoadConstF(6, 3)
    p.emitUStoreF32(6, 0)
  p.emitHalt()
  p

proc decodeFuseProgram(dim: int): VmProgram =
  ## x += mamba + sigmoid(gate) * (attention - mamba)
  var p: VmProgram
  p.decodeRow(dim)
  p.emitUMulK(3, 1, uint32(dim))
  p.emitUAdd(3, 3, 0)
  p.emitULoadConstF(3, 3)
  p.emitULoadConstF(4, 3, uint32(dim))
  p.emitULoadIn(5, 0)
  p.emitSigmoid(5, 5)
  p.emitSub(6, 3, 4)
  p.emitMul(6, 6, 5)
  p.emitAdd(6, 4, 6)
  p.emitULoadF32(7, 0)
  p.emitAdd(7, 7, 6)
  p.emitUStoreF32(7, 0)
  p.emitHalt()
  p

proc decodeRouterProgram(experts: int): VmProgram =
  ## One thread per position. Write the winning expert and its probability.
  var p: VmProgram
  p.emitRToU(0, 0)
  p.emitUMulK(1, 0, uint32(experts))
  p.emitULoadIn(2, 1)
  p.emitUConst(2, 0)
  p.emitUConst(3, 1)
  p.emitUAddK(4, 1, 1)
  p.emitLoadConstF32(5, float32(experts - 1))
  sessionVmForGpu(p, 5):
    p.emitULoadIn(3, 4)
    p.emitCmpLt(4, 2, 3)
    sessionVmIfGpu(p, 4):
      p.emitUAddK(2, 3, 0)
      p.emitAddConst(2, 3, 0)
    p.emitUAddK(3, 3, 1)
    p.emitUAddK(4, 4, 1)
  p.emitLoadConstF32(6, 0)
  p.emitLoadConstF32(5, float32(experts))
  sessionVmForGpu(p, 5):
    p.emitULoadIn(3, 1)
    p.emitSub(3, 3, 2)
    p.emitExp(3, 3)
    p.emitAdd(6, 6, 3)
    p.emitUAddK(1, 1, 1)
  p.emitLoadConstF32(7, 1)
  p.emitDiv(7, 7, 6)
  p.emitUMulK(7, 0, 2)
  p.emitUToR(8, 2)
  p.emitUStoreF32(8, 7)
  p.emitUStoreF32(7, 7, 1)
  p.emitHalt()
  p

proc decodeExpertProgram(input, output, routeOffset: int): VmProgram =
  ## Each output lane reads weights from the selected expert only. Weights
  ## are stored with neighbouring output channels adjacent, for coalesced
  ## reads. The bias is appended as one row per expert.
  var p: VmProgram
  p.decodeRow(output)
  p.emitUMulK(3, 1, 2)
  p.emitULoadF32(3, 3, uint32(routeOffset))
  p.emitRToU(4, 3)
  p.emitUMulK(4, 4, uint32((input + 1) * output))
  p.emitUAdd(4, 4, 2)
  p.emitUMulK(5, 1, uint32(input))
  p.emitLoadConstF32(4, 0)
  p.emitLoadConstF32(5, float32(input))
  sessionVmForGpu(p, 5):
    p.emitULoadIn(6, 5)
    p.emitULoadConstF(7, 4)
    p.emitFma(4, 6, 7, 4)
    p.emitUAddK(5, 5, 1)
    p.emitUAddK(4, 4, uint32(output))
  p.emitULoadConstF(7, 4)
  p.emitAdd(4, 4, 7)
  p.emitUStoreF32(4, 0)
  p.emitHalt()
  p

proc close*(p: SpectronDecodePlan) =
  if p != nil:
    for h in p.owned.mitems: sessionFree(p.be, h)
    p.owned.setLen(0)

proc own(p: SpectronDecodePlan, h: SessionHandle): SessionHandle =
  if (p.be == gbMetal and h.metalHandle == nil) or
      (p.be == gbVulkan and h.vulkanHandle.buf == nil):
    gpuFail("allocation for Spectron inference", p.be)
  p.owned.add(h)
  h

proc resident(p: SpectronDecodePlan, values: openArray[float32]): SessionHandle =
  p.own(sessionUploadPrivate(p.be, values))

proc scratch(p: SpectronDecodePlan, size: int): SessionHandle =
  checkVmScratchCapacity(p.ctx, size, "Spectron inference")
  p.own(sessionAllocScratch(p.be, size))

proc register(p: SpectronDecodePlan, tag: string, program: VmProgram): string =
  if tag notin p.kernels: p.kernels[tag] = vmKernelForBe(program, tag, p.be)
  p.kernels[tag]

func exactGroupSize(threads, limit: int): int =
  # Vulkan dispatches whole groups, and these programs have no tail guard.
  result = min(threads, limit)
  while threads mod result != 0: result = result div 2

proc prepare(p: SpectronDecodePlan, step: MvmStep): MvmStep =
  result = step
  if p.be == gbVulkan and result.tgSize == 0:
    result.tgSize = exactGroupSize(step.nThreads, min(256, spectronVm.gTgCap))

proc prepare(p: SpectronDecodePlan, layer: Linear): DecodeLinear =
  result = DecodeLinear(input: layer.inF, output: layer.outF,
                        weight: p.resident(layer.weight.floatValues))
  if layer.bias.data.len > 0:
    result.bias = p.resident(@[float32(layer.outF)] & layer.bias.data)

proc packNorm(layer: LayerNorm, dim: int): seq[float32] =
  result = newSeqOfCap[float32](1 + 2 * dim)
  result.add(layer.eps)
  result.add(layer.gamma.floatValues)
  result.add(layer.beta.floatValues)

proc prepare(p: SpectronDecodePlan, layer: LayerNorm): DecodeNorm =
  if p.normKernel.len > 0:
    DecodeNorm(params: p.resident(packNorm(layer, p.dim)))
  else:
    DecodeNorm(gamma: p.resident(layer.gamma.floatValues),
               beta: p.resident(layer.beta.floatValues), eps: layer.eps)

proc prepareExperts(p: SpectronDecodePlan, blk: TransformerBlockSpectron,
                    up: bool): DecodeExpertProjection =
  let first = if up: blk.ff.fc1 else: blk.ff.fc2
  let k = first.inF
  let n = first.outF
  var weights = newSeqOfCap[float32](blk.expertCount * (k + 1) * n)
  for expert in 0 ..< blk.expertCount:
    let ff = if expert == 0: blk.ff else: blk.extraExperts[expert - 1]
    let l = if up: ff.fc1 else: ff.fc2
    weights.add(transpose(l.weight).data)
    weights.add(l.bias.data)
  let offset = p.rows * n
  result.weight = p.resident(weights)
  result.kernel = p.register("spectron_expert_" & $k & "x" & $n & "_" & $offset,
                             decodeExpertProgram(k, n, offset))
  result.output = n

proc newSpectronDecodePlan*(m: NimformerModelSpectron, ctx: Backend,
                            batch, context, maxPositions: int): SpectronDecodePlan =
  if not isGpuCtx(ctx) or m.blocks.len == 0: return nil
  if batch < 1 or context < 1 or maxPositions notin 1 .. context:
    raise newException(ValueError, "Invalid Spectron decode dimensions")
  let dim = m.embed.dim
  var ffWidth = dim
  var maxWidth = 4 * dim
  for blk in m.blocks:
    ffWidth = max(ffWidth, blk.ff.fc1.outF)
    maxWidth = max(maxWidth, max(ffWidth, blk.expertCount))
  # Micro-VM row indices are exact float32 integers in this range.
  const maxVmElements = 1 shl 22
  if batch > maxVmElements div maxWidth div context or
      batch > maxVmElements div m.vocab div maxPositions or m.vocab > int32.high div dim:
    return nil
  let p = SpectronDecodePlan(ctx: ctx, be: ctx.kind.toByby(), batch: batch,
    context: context, dim: dim, rows: batch * context, maxPositions: maxPositions,
    kernels: initTable[string, string]())
  try:
    ensureTgCap(ctx)
    ensureDummy(p.be)
    let heads = m.blocks[0].attn.nHeads
    p.lp = spectronVm.lpLayout(batch, context, heads, dim div heads)
    p.ssd = ssdLayout(batch, context, heads, dim div heads, false)
    for step in linearPlusForwardSteps(p.lp):
      p.scans.add((p.prepare(step), mamba2_ssm_gpu.kernelNameFor(ctx, step.prog, step.tag)))
    p.lpParallel = p.scans[0].step.tag.startsWith("@lp_den_scan")
    p.ssdScan = p.prepare((buildSsdForwardProgram(p.ssd, applyGate = true),
      batch * dim, 4, 0, "@spectron_ssd_gate_" & ssdTag(p.ssd)))
    p.ssdName = mamba2_ssm_gpu.kernelNameFor(ctx, p.ssdScan.prog, p.ssdScan.tag)
    discard p.register("spectron_bias", decodeBiasProgram())
    discard p.register("spectron_concat_" & $dim, decodeConcatProgram(dim))
    discard p.register("spectron_fuse_" & $dim, decodeFuseProgram(dim))
    # MoltenVK on Intel can miscompute the subgroup-per-row LayerNorm.
    if p.be == gbVulkan and "VK_KHR_portability_subset" in spectronVk.vulkanDeviceCaps().extensions:
      p.normKernel = p.register("spectron_norm_" & $dim, decodeNormProgram(dim))

    var nExperts = 0
    for blk in m.blocks:
      var w = DecodeBlock(ln1: p.prepare(blk.ln1), ln2: p.prepare(blk.ln2),
        qkv: p.prepare(blk.attn.qkvProj), attnOut: p.prepare(blk.attn.outProj),
        ssdIn: p.prepare(blk.mamba.inProj), ssdOut: p.prepare(blk.mamba.outProj),
        decay: p.resident(blk.mamba.aVals), fuse: p.prepare(blk.fuseGate),
        experts: blk.expertCount)
      if w.experts > 0:
        nExperts = max(nExperts, w.experts)
        w.router = p.prepare(blk.router)
        w.routeKernel = p.register("spectron_route_" & $w.experts, decodeRouterProgram(w.experts))
        w.expertUp = p.prepareExperts(blk, true)
        w.expertDown = p.prepareExperts(blk, false)
      else:
        w.up = p.prepare(blk.ff.fc1)
        w.down = p.prepare(blk.ff.fc2)
      p.blocks.add(move(w))
    if m.hrmEnabled:
      p.hrmX = p.prepare(m.hrmNormX)
      p.hrmL = p.prepare(m.hrmNormL)
      p.hrmH = p.prepare(m.hrmNormH)
    if m.mixture.experts.len == 0:
      p.head = p.prepare(m.outProj)
      if m.useFinalNorm: p.final = p.prepare(m.finalNorm)

    let nc = p.rows * dim
    let headRows = batch * maxPositions
    p.embedding = p.resident(m.embed.weight.floatValues)
    p.inputIndices = newSeq[float32](nc)
    p.indexBuffer = p.own(sessionHostBuffer(p.be, nc))
    p.zero = p.resident(newSeq[float32](max(nc, batch * dim * (dim div heads + 1))))
    p.x = p.scratch(nc)
    p.normalized = p.scratch(nc)
    if m.hrmEnabled:
      p.zH = p.scratch(nc)
      p.zL = p.scratch(nc)
      p.inputNorm = p.scratch(nc)
    p.proj = p.scratch(4 * nc)
    p.lpMem = p.scratch(p.lp.total)
    p.ssdMem = p.scratch(p.ssd.total)
    p.scanOutput = p.scratch(nc)
    p.attn = p.scratch(nc)
    p.mamba = p.scratch(nc)
    p.fused = p.scratch(2 * nc)
    p.gate = p.scratch(nc)
    p.expanded = p.scratch(p.rows * ffWidth + 2 * p.rows)
    p.ffOut = p.scratch(nc + 2 * p.rows)
    if nExperts > 0:
      p.scores = p.scratch(p.rows * nExperts)
      p.route = p.scratch(2 * p.rows)
      if m.routeTally != nil:
        let h = m.hrm
        let passes = if m.hrmEnabled:
          h.segments * h.cycles * (h.lLayers * h.lSteps + m.blocks.len - h.lLayers)
        else: m.blocks.len
        p.routeReadback = p.own(sessionHostBuffer(p.be, passes * p.rows * 2, readback = true))
    p.selected = p.scratch(headRows * dim)
    if m.mixture.experts.len == 0:
      if m.useFinalNorm: p.headNorm = p.scratch(headRows * dim)
      p.output = p.scratch(headRows * m.vocab)
    elif p.normKernel.len > 0:
      p.headNorm = p.scratch(headRows * dim)
      p.tailNormParams = p.own(sessionHostBuffer(p.be, 1 + 2 * dim))
    p.readback = p.own(sessionHostBuffer(p.be,
      headRows * (if m.mixture.experts.len > 0: dim else: m.vocab), readback = true))
    prewarmVulkanJit(p.be)
    result = p
  except:
    p.close()
    raise

proc decodeKernelCount*(p: SpectronDecodePlan): int =
  if p == nil: 0 else: p.scans.len + 1 + p.kernels.len

proc require(p: SpectronDecodePlan, ok: bool, operation: string) =
  if not ok: gpuFail("Spectron inference " & operation, p.be)

template runDecodeSession(p: SpectronDecodePlan, body: untyped) =
  p.require(sessionBegin(p.be), "session begin")
  var opened = true
  try:
    body
    p.require(byby.sessionHostReadBarrier(p.be), "readback barrier")
    let completed = sessionEnd(p.be)
    opened = false
    if not completed:
      discard sessionRecoverQueue(p.be)
      gpuFail("Spectron inference session end", p.be)
  finally:
    if opened:
      discard sessionEnd(p.be)
      discard sessionRecoverQueue(p.be)

proc gpuCopy(p: SpectronDecodePlan, src: SessionHandle, dst: var SessionHandle,
             n: int, srcOffset = 0, dstOffset = 0) =
  p.require(sessionCopyInto(p.be, src, dst, srcOffset, dstOffset, n), "buffer copy")

proc gpuAdd(p: SpectronDecodePlan, a, b: SessionHandle, y: var SessionHandle) =
  p.require(sessionVecOp(p.be, "add", a, b, y, p.rows * p.dim), "residual add")

proc dispatch(p: SpectronDecodePlan, name: string, count: int, dst: SessionHandle,
              constants = SessionHandle(), input = SessionHandle()) =
  let dummy = gDummyFor(p.be)
  let constBuffer = if constants.kind == p.be: constants else: dummy
  let inputBuffer = if input.kind == p.be: input else: dummy
  let group = if p.be == gbVulkan: exactGroupSize(count, 64) else: min(count, 64)
  encodeVmKernel(name, count, group, 16, dst, 0, dummy, constBuffer, inputBuffer, 0)

proc gpuLinear(p: SpectronDecodePlan, w: DecodeLinear, x: SessionHandle,
               y: var SessionHandle, rows: int) =
  p.require(sessionMatmulNT(p.be, x, w.weight, y, rows, w.input, w.output), "matmul")
  if w.bias.kind == p.be:
    p.dispatch(p.kernels["spectron_bias"], rows * w.output, y, constants = w.bias)

proc gpuNorm(p: SpectronDecodePlan, w: DecodeNorm, x: SessionHandle,
             y: var SessionHandle, rows: int) =
  if p.normKernel.len > 0:
    p.dispatch(p.normKernel, rows, y, constants = w.params, input = x)
  else:
    p.require(sessionLayernormEnc(p.be, x, w.gamma, w.beta, y, rows, p.dim, w.eps), "layer norm")

proc gpuExpert(p: SpectronDecodePlan, w: DecodeExpertProjection, x: SessionHandle,
               y: var SessionHandle) =
  let count = p.rows * w.output
  p.gpuCopy(p.route, y, 2 * p.rows, dstOffset = count)
  p.dispatch(w.kernel, count, y, constants = w.weight, input = x)

proc gpuBlock(p: SpectronDecodePlan, index: int) =
  let w = p.blocks[index]
  let nc = p.rows * p.dim
  p.gpuNorm(w.ln1, p.x, p.normalized, p.rows)

  p.gpuLinear(w.qkv, p.normalized, p.proj, p.rows)
  p.gpuCopy(p.proj, p.lpMem, 3 * nc, dstOffset = p.lp.qkv)
  if p.lpParallel:
    p.gpuCopy(p.zero, p.lpMem, p.rows * p.lp.H, dstOffset = p.lp.dDen)
    p.gpuCopy(p.zero, p.lpMem, nc, dstOffset = p.lp.y)
  else:
    p.gpuCopy(p.zero, p.lpMem, p.batch * p.dim * (1 + p.lp.D), dstOffset = p.lp.zF)
  for (step, name) in p.scans:
    encodeMicroVm(p.ctx, step.prog, p.lpMem, step.nThreads, step.tgBytes,
                  step.tag, step.tgSize, name)
  p.gpuCopy(p.lpMem, p.scanOutput, nc, srcOffset = p.lp.y)
  p.gpuLinear(w.attnOut, p.scanOutput, p.attn, p.rows)

  p.gpuLinear(w.ssdIn, p.normalized, p.proj, p.rows)
  p.gpuCopy(p.proj, p.ssdMem, 4 * nc, dstOffset = p.ssd.proj)
  p.gpuCopy(w.decay, p.ssdMem, p.ssd.H, dstOffset = p.ssd.a)
  p.gpuCopy(p.zero, p.ssdMem, p.batch * p.dim * p.ssd.D, dstOffset = p.ssd.sF)
  let step = p.ssdScan
  encodeMicroVm(p.ctx, step.prog, p.ssdMem, step.nThreads, step.tgBytes,
                step.tag, step.tgSize, p.ssdName)
  p.gpuCopy(p.ssdMem, p.scanOutput, nc, srcOffset = p.ssd.y)
  p.gpuLinear(w.ssdOut, p.scanOutput, p.mamba, p.rows)

  p.dispatch(p.kernels["spectron_concat_" & $p.dim], 2 * nc,
             p.fused, constants = p.mamba, input = p.attn)
  p.gpuLinear(w.fuse, p.fused, p.gate, p.rows)
  p.dispatch(p.kernels["spectron_fuse_" & $p.dim], nc,
             p.x, constants = p.fused, input = p.gate)
  p.gpuNorm(w.ln2, p.x, p.normalized, p.rows)

  var hidden: int
  if w.experts > 0:
    p.gpuLinear(w.router, p.normalized, p.scores, p.rows)
    p.dispatch(w.routeKernel, p.rows, p.route, input = p.scores)
    if p.routeReadback.kind == p.be:
      p.gpuCopy(p.route, p.routeReadback, 2 * p.rows, dstOffset = p.routedBlocks.len * 2 * p.rows)
      p.routedBlocks.add(index)
    p.gpuExpert(w.expertUp, p.normalized, p.expanded)
    hidden = w.expertUp.output
  else:
    p.gpuLinear(w.up, p.normalized, p.expanded, p.rows)
    hidden = w.up.output
  p.require(byby.sessionApfluEnc(p.be, p.expanded, p.expanded, p.rows * hidden, 0.1'f32, 1'f32),
            "APFLU")
  if w.experts > 0: p.gpuExpert(w.expertDown, p.expanded, p.ffOut)
  else: p.gpuLinear(w.down, p.expanded, p.ffOut, p.rows)
  p.gpuAdd(p.x, p.ffOut, p.x)

proc gpuTrunk(p: SpectronDecodePlan, m: NimformerModelSpectron): SessionHandle =
  p.require(byby.sessionGatherEnc(p.be, p.embedding, p.indexBuffer, p.x, p.rows * p.dim),
            "embedding gather")
  if m.hrmEnabled:
    let size = p.rows * p.dim
    p.gpuCopy(p.zero, p.zL, size)
    p.gpuCopy(p.zero, p.zH, size)
    p.gpuNorm(p.hrmX, p.x, p.inputNorm, p.rows)
    let h = m.hrm
    for _ in 0 ..< h.segments:
      for _ in 0 ..< h.cycles:
        for _ in 0 ..< h.lSteps:
          p.gpuAdd(p.zL, p.zH, p.x)
          p.gpuAdd(p.x, p.inputNorm, p.x)
          for i in 0 ..< h.lLayers: p.gpuBlock(i)
          p.gpuNorm(p.hrmL, p.x, p.zL, p.rows)
        p.gpuAdd(p.zH, p.zL, p.x)
        for i in h.lLayers ..< m.blocks.len: p.gpuBlock(i)
        p.gpuNorm(p.hrmH, p.x, p.zH, p.rows)
    p.zH
  else:
    for i in 0 ..< m.blocks.len: p.gpuBlock(i)
    p.x

proc tailNorm(p: SpectronDecodePlan, layer: LayerNorm, x: Tensor): Tensor =
  let n = x.data.len
  p.require(byby.sessionHostWrite(p.be, p.tailNormParams, packNorm(layer, p.dim)), "norm parameters")
  p.require(byby.sessionHostWrite(p.be, p.indexBuffer, x.data), "norm input")
  p.runDecodeSession:
    p.dispatch(p.normKernel, n div p.dim, p.headNorm, constants = p.tailNormParams, input = p.indexBuffer)
    p.gpuCopy(p.headNorm, p.readback, n)
  let data = byby.sessionHostRead(p.be, p.readback, n)
  p.require(data.len == n, "norm readback")
  Tensor(shape: x.shape, data: data)

proc decodeLogits*(m: NimformerModelSpectron, windows: seq[seq[int]],
                   first, count: int, ctx: Backend, p: SpectronDecodePlan = nil): Tensor =
  ## Return only [batch,count,vocab]. Padding is to the right of each causal
  ## window. Unused batch rows and padding never enter the caller's result.
  if windows.len == 0 or first < 0 or count < 1 or first > windows[0].len - count:
    raise newException(ValueError, "Invalid Spectron decode window")
  let width = windows[0].len
  if p == nil:
    let full = m.forwardBatch(windows, ctx)
    result = newTensor(@[windows.len, count, m.vocab])
    for b in 0 ..< windows.len:
      let offset = (b * width + first) * m.vocab
      copyMem(addr result.data[b * count * m.vocab],
              unsafeAddr full.data[offset], count * m.vocab * sizeof(float32))
    return
  if p.owned.len == 0 or windows.len > p.batch or width > p.context or count > p.maxPositions:
    raise newException(ValueError, "Spectron decode plan cannot hold this window")
  for b in 0 ..< p.batch:
    if b < windows.len and windows[b].len != width:
      raise newException(ValueError, "Spectron batch windows must have one width")
    for t in 0 ..< p.context:
      let token = if b < windows.len and t < width: windows[b][t] else: 0
      if token notin 0 ..< m.vocab: raise newException(ValueError, "Invalid Spectron token ID")
      let dst = (b * p.context + t) * p.dim
      let src = token * p.dim
      for i in 0 ..< p.dim: p.inputIndices[dst + i] = cast[float32](int32(src + i))
  p.require(byby.sessionHostWrite(p.be, p.indexBuffer, p.inputIndices), "index upload")
  p.routedBlocks.setLen(0)
  let rows = windows.len * count
  let terminalMoe = m.mixture.experts.len > 0
  let readCount = rows * (if terminalMoe: p.dim else: m.vocab)
  p.runDecodeSession:
    let trunk = p.gpuTrunk(m)
    for b in 0 ..< windows.len:
      p.gpuCopy(trunk, p.selected, count * p.dim,
                srcOffset = (b * p.context + first) * p.dim, dstOffset = b * count * p.dim)
    if terminalMoe:
      p.gpuCopy(p.selected, p.readback, readCount)
    else:
      # Keep the same GEMM path when comparing one greedy position with a block.
      let headRows = p.batch * p.maxPositions
      if rows < headRows:
        p.gpuCopy(p.zero, p.selected, (headRows - rows) * p.dim, dstOffset = rows * p.dim)
      var headInput = p.selected
      if m.useFinalNorm:
        p.gpuNorm(p.final, p.selected, p.headNorm, headRows)
        headInput = p.headNorm
      p.gpuLinear(p.head, headInput, p.output, headRows)
      p.gpuCopy(p.output, p.readback, readCount)
  let data = byby.sessionHostRead(p.be, p.readback, readCount)
  p.require(data.len == readCount, "logit readback")
  if p.routedBlocks.len > 0:
    let routes = byby.sessionHostRead(p.be, p.routeReadback, p.routedBlocks.len * p.rows * 2)
    p.require(routes.len == p.routedBlocks.len * p.rows * 2, "routing readback")
    for pass, index in p.routedBlocks:
      template tally: untyped = m.routeTally[][index]
      let experts = p.blocks[index].experts
      if tally.tokens.len != experts: tally.tokens = newSeq[int64](experts)
      for b in 0 ..< windows.len:
        for t in 0 ..< width:
          let offset = 2 * (pass * p.rows + b * p.context + t)
          if not finite32(routes[offset + 1]):
            raise newException(SpectronNumericalError, "Non-finite Spectron router probability")
          inc tally.tokens[int(routes[offset])]
          tally.chosenProbability += float64(routes[offset + 1])
  if terminalMoe:
    # This MoE is position-wise, so it only needs the selected trunk rows.
    let norm: MixtureNorm =
      if p.normKernel.len > 0:
        proc (layer: LayerNorm, x: Tensor): Tensor = p.tailNorm(layer, x)
      else: nil
    var x = m.mixture.forwardMixture(Tensor(shape: @[windows.len, count, p.dim], data: data),
                                    ctx, false, norm).output
    if m.useFinalNorm:
      x = if norm == nil: m.finalNorm.forward(x, ctx) else: norm(m.finalNorm, x)
    result = m.outProj.forward(x, ctx)
  else:
    result = Tensor(shape: @[windows.len, count, m.vocab], data: data)
  for value in result.data:
    if not finite32(value):
      raise newException(SpectronNumericalError, "Non-finite Spectron decode logit")
