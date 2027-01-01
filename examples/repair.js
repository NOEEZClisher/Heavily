async () => {
  const [model, rows, weight] = await Promise.all([
    weights.inspect({}),
    weights.examples({}),
    weights.read({ tensor: "classifier.weight" }),
  ])

  // A segment that is usually lit should contribute positive evidence.
  // Infer the expected sign from the failing class's observations.
  const missed = rows.find(row => row.prediction !== row.label)
  if (!missed) return model.dev
  const digit = missed.label
  const inputs = rows.filter(row => row.label === digit).map(row => row.input)
  const mismatches = []
  for (const [column, value] of weight[digit].entries()) {
    const mean = inputs.reduce((sum, row) => sum + row[column], 0) / inputs.length
    if (Math.sign(mean - 0.5) !== Math.sign(value)) mismatches.push(column)
  }
  if (mismatches.length !== 1) throw Error("Expected one inconsistent segment")

  const column = mismatches[0]
  const patch = await weights.patch({
    tensor: "classifier.weight",
    index: [digit, column],
    value: -weight[digit][column],
  })
  const score = await weights.evaluate({ patch })
  if (score.correct !== score.total || score.otherChanges) return { score }
  return { patch, score }
}
