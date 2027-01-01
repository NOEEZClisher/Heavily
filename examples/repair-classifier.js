async () => {
  const info = await weights.inspect({})
  const rows = await weights.examples({})
  const missed = rows.find(row => row.label !== row.prediction)
  if (!missed) return info.dev

  // In the example network each class should respond to its own input.
  const tensor = info.layers.at(-1).weight
  const index = [missed.label, missed.label]
  const before = await weights.read({ tensor, index })
  const patch = await weights.patch({ tensor, index, before, value: -before })
  const score = await weights.evaluate({ patch })
  return score.eligible ? { patch, score } : { score }
}
