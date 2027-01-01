async () => {
  const {direction, radius, devSize} = await latent.inspect({})
  const limit = 0.999 * radius / Math.max(Math.hypot(...direction), 1e-12)
  const edits = [0.25, 0.5, 0.75, 1, 1.25, 1.5].map(step => ({
    delta: direction.map(v => v * Math.min(step, limit))
  }))

  // Fit a separate affine map on each latent axis using up to ten dev pairs.
  const pairs = []
  for (let index = 0; index < Math.min(10, devSize); index++) {
    const a = await latent.encode({index})
    const b = await latent.encode({index, target: true})
    pairs.push([a.z, b.z])
  }
  const mean = f => pairs.reduce((sum, [x,y]) => sum + f(x,y), 0) / pairs.length
  const scale = direction.map((_, i) => {
    const a = mean(x => x[i])
    const b = mean((x,y) => y[i])
    const variance = mean(x => (x[i] - a) ** 2)
    if (variance < 1e-8) return 1
    return mean((x,y) => (x[i] - a) * (y[i] - b)) / variance
  })
  const delta = scale.map((s, i) => mean((x,y) => y[i] - s*x[i]))

  let best
  for (const edit of [...edits, {delta, scale}]) {
    try {
      const {gain, eligible} = await latent.evaluate(edit)
      if (!best || (eligible && !best.eligible) || (eligible === best.eligible && gain > best.gain)) {
        best = {edit, gain, eligible}
      }
    } catch (error) {
      if (!String(error).includes("radius exceeded")) throw error
    }
  }
  return best.edit
}
