async () => {
  const tensor = "encoder.layer.11.attention.output.dense.weight"
  const meta = await weights.inspect({prefix: tensor})
  const shape = meta.tensors[tensor]
  if (!shape || shape[0] !== 768 || shape[1] !== 768) throw Error("Expected LaBSE output projection")
  const remove = index => ({op:"zero", tensor, head:{axis:1, count:12, index}})
  return [
    {id:"head0", edits:[remove(0)]},
    {id:"head1", edits:[remove(1)]},
    {id:"both", edits:[remove(0), remove(1)]},
    {id:"all_heads", edits:[{op:"zero", tensor}]}
  ]
}
