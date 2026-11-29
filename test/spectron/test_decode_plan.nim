## Check resident GPU inference against the unpadded CPU reference.
## Build with the same module search paths as test_nimformer.
import std/[os, random, strformat]
import backend, test_nimformer

proc checkDecode(model: NimformerModelSpectron, label: string, ctx, cpu: Backend) =
  const context = 30
  let plan = model.newSpectronDecodePlan(ctx, 3, context, 4)
  defer: plan.close()
  doAssert plan.decodeKernelCount > 0

  var rng = initRand(431)
  for (batch, width, count) in [(3, 9, 4), (1, 13, 1), (2, context, 4)]:
    var windows = newSeq[seq[int]](batch)
    for window in windows.mitems:
      window = newSeq[int](width)
      for token in window.mitems: token = rng.rand(model.vocab - 1)
    let first = width - count
    let expected = model.decodeLogits(windows, first, count, cpu)
    let logits = model.decodeLogits(windows, first, count, ctx, plan)
    let greedy = model.decodeLogits(windows, first, 1, ctx, plan)
    doAssert logits.shape == @[batch, count, model.vocab]
    for i, value in logits.data:
      doAssert abs(value - expected.data[i]) < 5e-4'f32,
        &"{label}: logit {i} differs at batch={batch}, width={width}"
    for row in 0 ..< batch:
      for token in 0 ..< model.vocab:
        doAssert abs(greedy.data[row * model.vocab + token] -
                     logits.data[row * count * model.vocab + token]) < 5e-5'f32
  echo "PASS: ", label, " resident decode matches CPU logits for full and padded windows"

setForbidCpuFallback(true)
let ctx = if paramCount() > 0: newBackend(paramStr(1)) else: newBackend()
let cpu = newBackend("cpu")
randomize(24)
var model = newNimformerModelSpectron(31, 16, 2, 2, 2)
model.checkDecode("dense", ctx, cpu)
model.hrm = HrmConfig(lLayers: 1, cycles: 2, lSteps: 2, segments: 2)
model.initHrmResiduals()
model.checkDecode("HRM", ctx, cpu)
model.upcycleExperts(2)
for blk in model.blocks.mitems:
  blk.extraExperts[0].fc2.bias.data[0] += 0.2'f32
model.checkDecode("HRM with routed experts", ctx, cpu)
closeBackend(cpu)
closeBackend(ctx)
