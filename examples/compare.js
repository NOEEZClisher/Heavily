async () => {
  const tensor = "plane.feedback"
  const values = await weights.read({tensor})
  return values.map((before, i) => ({id: "no" + i, tensor, index: [i], before, value: 0}))
}
