## Data-parallel packed training over a LAN, built on the LAN groups of the
## distributed library (vendor/bybylang/distributed_lan.nim). Included by
## packed_training.nim.
##
## The coordinator (--lan-listen) samples each step's batch for its own rows and
## for every worker's (--lan-join, with its own --batch). Rows are interleaved
## in proportion to the batch sizes, so the EOS rows split the same way. Each
## worker receives its rows, plus the weights when they changed since its last
## step, and returns its gradients. The coordinator weights each machine's
## gradients by its target count, which gives the gradient of the whole batch,
## then clips and applies Adam once. Workers hold no optimizer state and need
## no dataset or checkpoint. The MoE balance loss is computed on each machine's
## own rows.

import vendor/bybylang/distributed

proc gitRevision(dir: string): string {.compileTime.} =
  let raw = staticExec("git -C " & quoteShell(dir) & " rev-parse --short=12 HEAD").strip()
  if raw.len >= 7 and raw.allCharsInSet(HexDigits): raw else: "unknown"

const
  SpectronLanApp = "spectron-packed/1"
  SpectronLanRoot = currentSourcePath().parentDir.parentDir.parentDir
  SpectronLanBuild = gitRevision(SpectronLanRoot) & "+bybylang-" &
                     gitRevision(SpectronLanRoot / "vendor" / "bybylang")

type
  SpectronLanSlot = object
    param, grad: ptr Tensor

  SpectronLanPart = object
    ## A worker's decoded gradients, before they are merged.
    owner, member: int
    loss: float32
    weight, balance: float64
    routes: seq[int]
    experts: seq[bool]
    reader: LanReader

  SpectronLan = ref object
    group: LanGroup
    synced: Table[int, int64]  # member id -> weight version the worker holds
    version: int64             # counts applied updates
    context, logEvery: int
    eosWeight: float32
    steps: int                 # steps with workers in the log window
    localSeconds, waitSeconds: float64
    workerSeconds: Table[int, float64]
    workerRounds: Table[int, int]

proc spectronSlots(m: var NimformerModelSpectron; g: ptr SpectronGrads = nil;
                   experts: openArray[bool] = []; allocate = false): seq[SpectronLanSlot] =
  ## Every parameter with its gradient in `g`, in applyGradients order. Only
  ## the top-level experts marked in `experts` are listed (all when it is
  ## empty). With `allocate`, missing gradients become zero tensors.
  if g != nil and allocate:
    # Size the containers before taking addresses inside them.
    if g.dBlocks.len == 0: g.dBlocks.setLen(m.blocks.len)
    if m.blockExpertCount > 0:
      if g.dBlockMoe.len == 0: g.dBlockMoe.setLen(m.blocks.len)
      for i in 0 ..< m.blocks.len:
        if g.dBlockMoe[i].experts.len == 0:
          g.dBlockMoe[i].experts.setLen(m.blocks[i].extraExperts.len)
    if m.mixture.experts.len > 0:
      if g.mixture.expertLayers.len == 0: g.mixture.expertLayers.setLen(m.mixture.experts.len)
      for i, expert in m.mixture.experts:
        if (experts.len == 0 or experts[i]) and g.mixture.expertLayers[i].len == 0:
          g.mixture.expertLayers[i].setLen(expert.layers.len)
  template slot(parameter, gradient: untyped) =
    let gradientAddress: ptr Tensor = if g == nil: nil else: addr gradient
    result.add(SpectronLanSlot(param: addr parameter, grad: gradientAddress))
  slot(m.outProj.weight, g.dOutProjW)
  slot(m.outProj.bias, g.dOutProjB)
  slot(m.embed.weight, g.dEmbed)
  if m.useFinalNorm:
    slot(m.finalNorm.gamma, g.dFinalNormG)
    slot(m.finalNorm.beta, g.dFinalNormB)
  if m.hrmEnabled:
    slot(m.hrmNormL.gamma, g.dHrmNormLG)
    slot(m.hrmNormL.beta, g.dHrmNormLB)
    slot(m.hrmNormH.gamma, g.dHrmNormHG)
    slot(m.hrmNormH.beta, g.dHrmNormHB)
    slot(m.hrmNormX.gamma, g.dHrmNormXG)
    slot(m.hrmNormX.beta, g.dHrmNormXB)
  if m.mixture.experts.len > 0:
    slot(m.mixture.norm.gamma, g.mixture.normG)
    slot(m.mixture.norm.beta, g.mixture.normB)
    slot(m.mixture.router.weight, g.mixture.routerW)
    slot(m.mixture.router.bias, g.mixture.routerB)
    for i in 0 ..< m.mixture.experts.len:
      if experts.len > 0 and not experts[i]: continue
      for j in 0 ..< m.mixture.experts[i].layers.len:
        template layer: untyped = m.mixture.experts[i].layers[j]
        template d: untyped = g.mixture.expertLayers[i][j]
        slot(layer.ff.fc1.weight, d.upW)
        slot(layer.ff.fc1.bias, d.upB)
        slot(layer.ff.fc2.weight, d.downW)
        slot(layer.ff.fc2.bias, d.downB)
        slot(layer.norm.gamma, d.normG)
        slot(layer.norm.beta, d.normB)
  for i in 0 ..< m.blocks.len:
    template b: untyped = m.blocks[i]
    template d: untyped = g.dBlocks[i]
    slot(b.attn.qkvProj.weight, d.dAttnQkvW)
    slot(b.attn.qkvProj.bias, d.dAttnQkvB)
    slot(b.attn.outProj.weight, d.dAttnOutW)
    slot(b.attn.outProj.bias, d.dAttnOutB)
    slot(b.mamba.inProj.weight, d.dMambaInW)
    slot(b.mamba.inProj.bias, d.dMambaInB)
    slot(b.mamba.outProj.weight, d.dMambaOutW)
    slot(b.mamba.outProj.bias, d.dMambaOutB)
    slot(b.fuseGate.weight, d.dFuseW)
    slot(b.fuseGate.bias, d.dFuseB)
    slot(b.ff.fc1.weight, d.dFf1W)
    slot(b.ff.fc1.bias, d.dFf1B)
    slot(b.ff.fc2.weight, d.dFf2W)
    slot(b.ff.fc2.bias, d.dFf2B)
    slot(b.ln1.gamma, d.dLn1G)
    slot(b.ln1.beta, d.dLn1B)
    slot(b.ln2.gamma, d.dLn2G)
    slot(b.ln2.beta, d.dLn2B)
  if m.blockExpertCount > 0:
    for i in 0 ..< m.blocks.len:
      template b: untyped = m.blocks[i]
      template d: untyped = g.dBlockMoe[i]
      slot(b.router.weight, d.routerW)
      slot(b.router.bias, d.routerB)
      for e in 0 ..< b.extraExperts.len:
        slot(b.extraExperts[e].fc1.weight, d.experts[e].dFf1W)
        slot(b.extraExperts[e].fc1.bias, d.experts[e].dFf1B)
        slot(b.extraExperts[e].fc2.weight, d.experts[e].dFf2W)
        slot(b.extraExperts[e].fc2.bias, d.experts[e].dFf2B)
  if allocate and g != nil:
    for item in result:
      if item.grad[].data.len == 0: item.grad[] = newTensor(item.param[].shape)

proc parameterHash(slots: openArray[SpectronLanSlot]): uint64 =
  ## FNV-1a over the slot sizes and parameter words, in slot order.
  result = 14695981039346656037'u64
  for item in slots:
    result = (result xor uint64(item.param[].data.len)) * 1099511628211'u64
    for value in item.param[].data:
      result = (result xor uint64(cast[uint32](value))) * 1099511628211'u64

proc expertPresence(m: NimformerModelSpectron; step: SpectronGradientStep): seq[bool] =
  ## Top-level experts that received rows in this step.
  result = newSeq[bool](m.mixture.experts.len)
  if step.weight <= 0: return
  for i in 0 ..< result.len:
    result[i] = i < step.grads.mixture.expertLayers.len and step.grads.mixture.expertLayers[i].len > 0

proc parameterPayload(m: var NimformerModelSpectron): string =
  var w: LanWriter
  for item in m.spectronSlots(): w.putArray(item.param[].data)
  w.data

proc setupPayload(lan: SpectronLan; m: var NimformerModelSpectron): string =
  ## Training settings and a snapshot of the model for a joining worker.
  var w: LanWriter
  w.put(int64(lan.context))
  w.put(lan.eosWeight)
  w.put(int64(lan.logEvery))
  w.put(lan.version)
  for size in m.checkpointArch(): w.put(int64(size))
  let sd = m.modelToStateDict()
  w.put(uint32(sd.len))
  for (name, tensor) in sd:
    w.putText(name)
    w.put(uint32(tensor.shape.len))
    for extent in tensor.shape: w.put(int64(extent))
    w.putArray(dequantizeTensor(tensor))
  w.put(parameterHash(m.spectronSlots()))
  w.data

proc takeSnapshot(r: var LanReader): NimformerModelSpectron =
  var arch: array[5, int]
  for size in arch.mitems:
    let value = r.take(int64)
    if value < 1 or value > 1 shl 24:
      raise newException(ValueError, "Invalid model size in the coordinator's setup")
    size = int(value)
  let count = int(r.take(uint32))
  if count > 1 shl 20:
    raise newException(ValueError, "Too many tensors in the coordinator's setup")
  var sd: seq[(string, QuantTensor)]
  for _ in 0 ..< count:
    let name = r.takeText(4096)
    let dims = int(r.take(uint32))
    if dims notin 1 .. 4:
      raise newException(ValueError, "Invalid tensor rank for " & name)
    var shape: seq[int]
    var size = 1
    for _ in 0 ..< dims:
      let extent = r.take(int64)
      if extent < 1 or extent > 1 shl 31 or size > (1 shl 40) div int(extent):
        raise newException(ValueError, "Invalid tensor shape for " & name)
      shape.add(int(extent))
      size *= int(extent)
    let values = r.takeArray(float32, limit = size)
    if values.len != size:
      raise newException(ValueError, "Tensor " & name & " does not match its shape")
    sd.add((name, quantizeTensor(values, shape, qkFp32Raw)))
  stateDictToModel(sd, arch[0], arch[1], arch[2], arch[3], arch[4])

# ── Coordinator ──────────────────────────────────────────────────────────────

proc startSpectronLan(options: PackedTrainingOptions): SpectronLan =
  result = SpectronLan(context: options.context, eosWeight: options.eosWeight,
                       logEvery: options.logEvery)
  result.group = listenLan(options.lanListen, SpectronLanApp, options.batch,
                           timeoutMs = options.lanTimeout * 1000, build = SpectronLanBuild)
  echo &"[lan] Start each worker with --lan-join={result.group.lanAddress} --batch=ROWS; " &
       &"every step trains the {options.batch} rows of this machine plus the workers' rows"

proc admit(lan: SpectronLan; model: var NimformerModelSpectron; wait = 0) =
  ## Admits waiting workers, each with a snapshot of the current weights.
  let snapshot = addr model
  let setup = proc(member: LanMember): string = lan.setupPayload(snapshot[])
  for member in lan.group.admitWorkers(setup, wait):
    lan.synced[member.id] = lan.version

proc mergedRows(lan: SpectronLan): int = lan.group.totalShare

proc decodePart(model: var NimformerModelSpectron; payload: sink string;
                step, attempt: int): SpectronLanPart =
  result.reader = initLanReader(payload)
  template r: untyped = result.reader
  if r.take(int64) != int64(step) or r.take(int64) != int64(attempt):
    raise newException(ValueError, "it answered another step")
  result.loss = r.take(float32)
  result.weight = r.take(float64)
  result.balance = r.take(float64)
  if not finite32(result.loss) or result.weight.classify notin {fcNormal, fcZero} or
      result.weight < 0 or result.balance.classify notin {fcNormal, fcSubnormal, fcZero}:
    raise newException(ValueError, "its loss or target weight is not finite")
  for count in r.takeArray(int64, limit = 1 shl 16):
    if count < 0: raise newException(ValueError, "it routed a negative token count")
    result.routes.add(int(count))
  if result.routes.len notin [0, model.expertCount]:
    raise newException(ValueError, "its expert counts do not match this model")
  for flag in r.takeArray(uint8, limit = 1 shl 16):
    if flag > 1: raise newException(ValueError, "invalid expert flag")
    result.experts.add(flag == 1)
  if result.experts.len != model.mixture.experts.len:
    raise newException(ValueError, "its expert list does not match this model")
  # Check every gradient array before merging any of them.
  let start = r.mark
  if result.weight > 0:
    for item in model.spectronSlots(experts = result.experts):
      r.skipArray(float32, item.param[].data.len)
  r.finish()
  r.rewind(start)

proc trainMergedStep(lan: SpectronLan; model: var NimformerModelSpectron; adam: var ModelAdamState;
                     ids, targets: seq[seq[int]]; trained: var seq[bool]; step, attempt: int;
                     ctx: Backend; lr, beta2: float32;
                     options: PackedTrainingOptions): SpectronTrainingStep =
  ## One optimizer step on the merged batch. Rows of a worker that is lost
  ## during the step are left untrained; `trained` marks the rows that count.
  let workers = lan.group.workers
  if workers.len == 0:
    result = checkedTrainStep(model, adam, ids, targets, ctx, lr, beta2, options.gradClip,
                              options.requantizeEvery, options.eosWeight)
    for row in trained.mitems: row = true
    inc lan.version
    return
  let owners = interleaveShares(lan.group.shares)
  if owners.len != ids.len:
    raise newException(ValueError, "The LAN batch layout changed during a step")
  var rowsOf = newSeq[seq[int]](workers.len + 1)
  for row, owner in owners: rowsOf[owner].add(row)

  var parameters = ""
  for k, member in workers:
    let stale = lan.synced.getOrDefault(member.id, -1) != lan.version
    if stale and parameters.len == 0: parameters = model.parameterPayload()
    var w: LanWriter
    w.put(int64(step))
    w.put(int64(attempt))
    w.put(lan.version)
    w.put(uint8(ord(stale)))
    if stale: w.putBytes(addr parameters[0], parameters.len)
    let rows = rowsOf[k + 1]
    w.put(uint32(rows.len))
    w.put(uint32(options.context))
    var tokens = newSeq[int32](rows.len * options.context)
    for i, row in rows:
      for t in 0 ..< options.context: tokens[i * options.context + t] = int32(ids[row][t])
    w.putArray(tokens)
    for i, row in rows:
      for t in 0 ..< options.context: tokens[i * options.context + t] = int32(targets[row][t])
    w.putArray(tokens)
    if lan.group.postWork(member.id, w.data):
      if stale: lan.synced[member.id] = lan.version
    else:
      lan.synced.del(member.id)

  var localIds, localTargets: seq[seq[int]]
  for row in rowsOf[0]:
    localIds.add(ids[row])
    localTargets.add(targets[row])
  let started = getMonoTime()
  var local: SpectronGradientStep
  var rejection = ""
  try:
    local = model.computeGradients(localIds, localTargets, ctx, options.eosWeight)
  except SpectronNumericalError as error:
    rejection = "this machine: " & error.msg
  let computed = getMonoTime()
  var replies = lan.group.gatherReplies()
  lan.localSeconds += float64((computed - started).inNanoseconds) * 1e-9
  lan.waitSeconds += float64((getMonoTime() - computed).inNanoseconds) * 1e-9

  var parts: seq[SpectronLanPart]
  for i in 0 ..< replies.len:
    let member = replies[i].member
    case replies[i].status
    of lanLost:
      lan.synced.del(member)
    of lanRejected:
      if rejection.len == 0: rejection = &"worker {member}: {replies[i].payload}"
    of lanResult:
      var owner = 0
      for k, worker in workers:
        if worker.id == member: owner = k + 1
      try:
        var part = model.decodePart(move(replies[i].payload), step, attempt)
        part.owner = owner
        part.member = member
        parts.add(move(part))
        lan.workerSeconds[member] = lan.workerSeconds.getOrDefault(member) + replies[i].workerSeconds
        lan.workerRounds[member] = lan.workerRounds.getOrDefault(member) + 1
      except CatchableError as error:
        lan.synced.del(member)
        lan.group.dropWorker(member, "its gradients do not fit this model: " & error.msg, refuse = true)
  if rejection.len > 0:
    raise newException(SpectronNumericalError, rejection)

  # sum(weight_k * gradient_k) / sum(weight_k) is the gradient of all merged rows.
  var total = local.weight
  var present = model.expertPresence(local)
  for part in parts:
    total += part.weight
    if part.weight > 0:
      for i, flag in part.experts: present[i] = present[i] or flag
  if total > 0:
    let localScale = float32(local.weight / total)
    let slots = model.spectronSlots(addr local.grads, present, allocate = true)
    if localScale != 1:
      for item in slots:
        for value in item.grad[].data.mitems: value *= localScale
    for part in parts.mitems:
      if part.weight <= 0: continue
      let scale = float32(part.weight / total)
      for item in model.spectronSlots(addr local.grads, part.experts):
        part.reader.addArrayInto(item.grad[].data, scale)
    var loss = local.weight * float64(local.loss)
    var balance = local.weight * local.balanceLoss
    if local.routes.len == 0: local.routes = newSeq[int](model.expertCount)
    for part in parts:
      loss += part.weight * float64(part.loss)
      balance += part.weight * part.balance
      for e, count in part.routes: local.routes[e] += count
    local.loss = float32(loss / total)
    local.balanceLoss = balance / total
    local.weight = total
  result = model.applyTrainingStep(adam, local, ctx, lr, beta2, options.gradClip,
                                   options.requantizeEvery)
  for row in rowsOf[0]: trained[row] = true
  for part in parts:
    for row in rowsOf[part.owner]: trained[row] = true
  inc lan.version
  inc lan.steps

proc logWindow(lan: SpectronLan; step: int) =
  ## Mean seconds per step: local compute, the wait for workers after it, and
  ## each worker's compute. A long wait means the workers have too many rows.
  if lan.steps == 0: return
  let steps = float64(lan.steps)
  let batch = lan.group.shares.join("+")
  var line = &"[lan] step={step} workers={lan.group.len} batch={batch} " &
             &"local_s={lan.localSeconds / steps:.3f} wait_s={lan.waitSeconds / steps:.3f}"
  for member in lan.group.workers:
    let rounds = lan.workerRounds.getOrDefault(member.id)
    if rounds > 0:
      line.add(&" worker{member.id}_s={lan.workerSeconds[member.id] / float64(rounds):.3f}")
  echo line
  lan.steps = 0
  lan.localSeconds = 0
  lan.waitSeconds = 0
  lan.workerSeconds.clear()
  lan.workerRounds.clear()

# ── Worker ───────────────────────────────────────────────────────────────────

proc runLanWorker(options: PackedTrainingOptions) =
  ## Serves the coordinator at --lan-join with --batch rows per step until it
  ## finishes training. The backend starts first, so a missing GPU fails early.
  if options.tensorCoreMode == "require":
    putEnv("BYBY_VULKAN_TENSOR_CORES", "force")
  elif options.tensorCoreMode == "off":
    putEnv("BYBY_VULKAN_TENSOR_CORES", "0")
    putEnv("BYBY_FINETUNE_ACCELERATED_GEMM", "0")
  var ctx = newBackend(options.backendName)
  defer: closeBackend(ctx)
  if options.tensorCoreMode == "require":
    ctx.enableTrainingTensorCores()
    echo "[lan-worker] Tensor Core probe passed (Vulkan FP16 inputs, FP32 accumulation)"
  var model: NimformerModelSpectron
  var version = -1'i64
  var context, logEvery, served = 0
  var eosWeight = 1'f32
  let setup = proc(member: int; payload: string) =
    var r = initLanReader(payload)
    let setupContext = r.take(int64)
    let setupEosWeight = r.take(float32)
    let setupLogEvery = r.take(int64)
    let setupVersion = r.take(int64)
    if setupContext notin 1'i64 .. (1'i64 shl 20) or not finite32(setupEosWeight) or
        setupEosWeight < 1 or setupLogEvery < 1:
      raise newException(ValueError, "Invalid training settings in the coordinator's setup")
    var next = r.takeSnapshot()
    let hash = r.take(uint64)
    r.finish()
    if parameterHash(next.spectronSlots()) != hash:
      raise newException(ValueError, "The model snapshot does not reproduce the coordinator's weights")
    model = move(next)
    context = int(setupContext)
    eosWeight = setupEosWeight
    logEvery = int(setupLogEvery)
    version = setupVersion
    served = 0
    echo &"[lan-worker] Worker {member}: vocab={model.vocab} blocks={model.blocks.len} " &
         &"experts={model.expertCount} hrm={model.hrmEnabled} context={context} " &
         &"rows_per_step={options.batch}"
  let work = proc(payload: string): string =
    var r = initLanReader(payload)
    let step = r.take(int64)
    let attempt = r.take(int64)
    let workVersion = r.take(int64)
    let fresh = r.take(uint8)
    if fresh == 1:
      for item in model.spectronSlots(): r.takeArrayInto(item.param[].data)
      version = workVersion
    elif fresh != 0 or workVersion != version:
      raise newException(ValueError, &"The coordinator's weights are at version {workVersion}, " &
                                     &"this worker holds {version}")
    let rows = int(r.take(uint32))
    let rowContext = int(r.take(uint32))
    if rows < 1 or rows > 1 shl 20 or rowContext != context:
      raise newException(ValueError, "Invalid rows from the coordinator")
    let ids = r.takeArray(int32, limit = rows * context)
    let targets = r.takeArray(int32, limit = rows * context)
    r.finish()
    if ids.len != rows * context or targets.len != rows * context:
      raise newException(ValueError, "The coordinator's rows do not match their size")
    var idsBatch = newSeq[seq[int]](rows)
    var targetsBatch = newSeq[seq[int]](rows)
    for row in 0 ..< rows:
      idsBatch[row] = newSeq[int](context)
      targetsBatch[row] = newSeq[int](context)
      for t in 0 ..< context:
        let id = ids[row * context + t]
        let target = targets[row * context + t]
        if id < 0 or id >= model.vocab or target < -1 or target >= model.vocab:
          raise newException(ValueError, "A token ID from the coordinator is outside the vocabulary")
        idsBatch[row][t] = int(id)
        targetsBatch[row][t] = int(target)
    let started = getMonoTime()
    var gradients: SpectronGradientStep
    try:
      gradients = model.computeGradients(idsBatch, targetsBatch, ctx, eosWeight)
    except SpectronNumericalError as error:
      echo &"[lan-worker] step={step} attempt={attempt} rejected: {error.msg}"
      raise newException(LanTaskRejected, error.msg)
    let seconds = float64((getMonoTime() - started).inNanoseconds) * 1e-9
    if served == 0 or int(step) mod logEvery == 0 or attempt > 0:
      echo &"[lan-worker] step={step} rows={rows} loss={gradients.loss:.4f} compute_s={seconds:.3f}"
    inc served
    var w: LanWriter
    w.put(step)
    w.put(attempt)
    w.put(gradients.loss)
    w.put(gradients.weight)
    w.put(gradients.balanceLoss)
    var routes = newSeq[int64](gradients.routes.len)
    for i, count in gradients.routes: routes[i] = int64(count)
    w.putArray(routes)
    let present = model.expertPresence(gradients)
    var flags = newSeq[uint8](present.len)
    for i, flag in present: flags[i] = uint8(ord(flag))
    w.putArray(flags)
    if gradients.weight > 0:
      # Zero-filled where the backward left a gradient empty, so every array has its full size.
      for item in model.spectronSlots(addr gradients.grads, present, allocate = true):
        w.putArray(item.grad[].data)
    w.data
  serveLan(options.lanJoin, SpectronLanApp, options.batch, setup, work,
           backend = options.backendName, build = SpectronLanBuild)
