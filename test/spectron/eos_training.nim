## Extend checkpoints with EOS and measure predictions on dataset boundaries.

proc extendWithEos(model: var NimformerModelSpectron, adam: var ModelAdamState) =
  ## Keep every existing parameter and Adam moment. The new output row starts
  ## at zero and leaves the old token logits intact.
  inc model.vocab
  model.hasEos = true
  model.embed.vocab = model.vocab
  model.outProj.outF = model.vocab
  template grow(weights, moments: untyped) =
    weights.shape[0] = model.vocab
    let size = model.vocab * (if weights.shape.len == 1: 1 else: model.embed.dim)
    weights.data.setLen(size)
    moments.m.setLen(size)
    moments.v.setLen(size)
  grow(model.embed.weight, adam.embed)
  grow(model.outProj.weight, adam.outProjW)
  grow(model.outProj.bias, adam.outProjB)
  let dim = model.embed.dim
  let boundary = randnTensor(@[1, dim], sqrt(2'f32 / float32(model.vocab)))
  for i in 0 ..< dim:
    model.embed.weight.data[model.eosTokenId * dim + i] = boundary.data[i]

proc evalEos(model: NimformerModelSpectron, corpus: PackedCorpus, candidates: EosCandidates,
             options: PackedTrainingOptions, step: int, ctx: Backend) =
  let code = candidates[packedCode].len
  let english = candidates[packedEnglish].len
  if code == 0 and english == 0:
    echo &"[eos-val] step={step} status=no_dataset_boundaries"
    return
  let eos = model.eosTokenId
  var rng = initRand(230171)
  var ids, targets = newSeq[seq[int]](options.batch)
  for row in 0 ..< options.batch:
    let domain = PackedDomain(row mod 2)
    discard corpus.eosWindow(candidates, domain, options.context, rng, ids[row], targets[row])
  let logits = model.forwardBatch(ids, ctx)
  var correct, early, before = 0
  var probability = 0.0
  for row, labels in targets:
    for position, target in labels:
      let offset = (row * options.context + position) * model.vocab
      var best = 0
      for token in 0 ..< model.vocab:
        if not finite32(logits.data[offset + token]):
          raise newException(SpectronNumericalError, "Non-finite EOS validation logit")
        if logits.data[offset + token] > logits.data[offset + best]: best = token
      if target == eos:
        if best == eos: inc correct
        let peak = float64(logits.data[offset + best])
        var total = 0.0
        for token in 0 ..< model.vocab:
          total += exp(float64(logits.data[offset + token]) - peak)
        probability += exp(float64(logits.data[offset + eos]) - peak) / total
        break
      inc before
      if best == eos: inc early
  echo &"[eos-val] step={step} stop_top1={correct}/{options.batch} " &
       &"early_stop_top1={early}/{before} mean_stop_p={probability / float64(options.batch):.6f} " &
       &"source=dataset_inferred code_boundaries={code} english_boundaries={english}"
