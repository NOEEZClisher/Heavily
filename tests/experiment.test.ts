import assert from "node:assert/strict"
import { existsSync } from "node:fs"
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { after, test } from "node:test"
import { createOpenAI } from "@ai-sdk/openai"
import { runAgent, runLocalAgent, task } from "../src/agent.ts"
import { experiment, replay } from "../src/experiment.ts"

const output = await mkdtemp(join(tmpdir(), "heavily-test-"))
after(() => rm(output, { recursive: true, force: true }))
const demo = await readFile(new URL("../examples/repair.js", import.meta.url), "utf8")

for (let seed = 0; seed < 7; seed++) {
  test("Code Mode finds and fixes the failed segment at index " + seed, async () => {
    const { report, directory } = await experiment({ mode: "demo", seed, output }, async bench => {
      const reply = await bench.execute(demo)
      assert.equal(reply.error, undefined)
      assert.equal(reply.verification?.correct, 100)
      assert.ok(bench.submitted())
    })
    const result = report.verdict
    assert.ok(result?.passed)
    assert.deepEqual(result.diff, { tensor: "classifier.weight", index: [8, seed], before: -1, value: 1 })
    assert.deepEqual(result.before, { total: 1000, correct: 900, eights: 100, correctEights: 0, otherChanges: 0 })
    assert.deepEqual(result.after, { ...result.before, correct: 1000, correctEights: 100 })
    assert.notEqual(report.editedHash, report.baseHash)
    if (seed === 0) {
      const copy = await replay(directory)
      assert.deepEqual(await readFile(join(copy, "edited.safetensors")), await readFile(join(directory, "edited.safetensors")))
      await writeFile(join(directory, "base.safetensors"), "changed")
      await assert.rejects(replay(directory), /checkpoint has changed/)
    }
  })
}

test("isolated programs cannot submit fake scores, invalid patches or access the holdout", async () => {
  const { directory, report } = await experiment({ mode: "session", seed: 0, output }, async bench => {
    assert.doesNotMatch(bench.description, /finish|holdout|seed/)
    const cases = [
      'async () => weights.finish({})',
      'async () => weights.evaluate({split: "holdout"})',
      'async () => weights.read({tensor: "other"})',
      'async () => weights.patch({tensor: "classifier.weight", index: [8,-1], value: 1})',
      'async () => ({patch: {tensor:"classifier.weight", index:[8,0], value:1, before:1}})',
      'async () => ({patch: {tensor:"classifier.weight", index:[8,0], value:NaN}})',
      'async () => ({patch: {tensor:"classifier.weight", index:[8,0], value:-1}})',
      'async () => ({patch: {tensor:"classifier.weight", index:[8,0], value:1, extra:true}})',
      'async () => (await fetch("http://127.0.0.1/")).status',
    ]
    for (const code of cases) assert.ok((await bench.execute(code)).error, code)
    const fake = await bench.execute(`async () => ({
      patch: { tensor:"classifier.weight", index:[8,0], value: 10 },
      score: { correct: 100, otherChanges: 0 }
    })`)
    assert.ok((fake.verification?.otherChanges ?? 0) > 0)
    assert.ok(!bench.submitted())
    const probe = await bench.execute(`async () => {
      const patch = await weights.patch({tensor:"classifier.weight", index:[8,0], value:1})
      const inputs = [[1,1,1,1,1,1,1]]
      const patched = await weights.forward({inputs,patch})
      const base = await weights.forward({inputs})
      return [patched.predictions[0],base.predictions[0]]
    }`)
    assert.deepEqual(probe.result, [8, 0])
  })
  assert.equal(report.verdict, null)
  assert.ok(!existsSync(join(directory, "edited.safetensors")))
})

test("a dev-perfect patch that fails unseen examples never creates an edited checkpoint", async () => {
  const { directory, report } = await experiment({ mode: "run", seed: 4, output }, async bench => {
    const reply = await bench.execute('async () => ({patch: {tensor:"classifier.weight",index:[8,4],value:0.26}})')
    assert.equal(reply.verification?.correct, 100)
  })
  assert.equal(report.verdict?.passed, false)
  assert.ok(report.verdict!.after.correct < 1000)
  assert.ok(!existsSync(join(directory, "edited.safetensors")))
  await assert.rejects(replay(directory), /No successful patch/)
})

test("AI SDK agent gets real execution feedback, retries, then stops at the first valid candidate", async () => {
  let requests = 0
  const model = createOpenAI({
    apiKey: "test-only",
    fetch: async (_, init) => {
      const request = JSON.parse(String(init!.body))
      assert.deepEqual(request.tools.map((t: { function: { name: string } }) => t.function.name), ["codemode"])
      assert.ok(!JSON.stringify(request).includes("test-only"))
      const codes = [
        'async () => weights.inspect({})',
        'async () => ({patch:{tensor:"classifier.weight",index:[8,1],value:10}})',
        'async () => {const w=(await weights.read({tensor:"classifier.weight"}))[8];return {patch:await weights.patch({tensor:"classifier.weight",index:[8,w.indexOf(-1)],value:1})}}',
      ]
      if (requests === 1) assert.match(request.messages.at(-1).content, /"correct":90/)
      if (requests === 2) assert.match(request.messages.at(-1).content, /"verification"/)
      const code = codes[requests++]
      assert.ok(code)
      return Response.json({
        id: "test", model: "local-test", created: 1, object: "chat.completion",
        choices: [{ index: 0, finish_reason: "tool_calls", message: {
          role: "assistant", content: null, tool_calls: [{
            id: "call_" + requests, type: "function",
            function: { name: "codemode", arguments: JSON.stringify({ code }) },
          }],
        } }],
        usage: { prompt_tokens: 10, completion_tokens: 10, total_tokens: 20 },
      })
    },
  }).chat("local-test")
  const { report } = await experiment({ mode: "agent", seed: 5, output }, bench => runAgent(bench, model, task))
  assert.equal(requests, 3)
  assert.equal(report.trace.length, 3)
  assert.ok(report.verdict?.passed)
})

test("direct JS uses actual observations, cleans code fences, and reports the verified edit", async () => {
  let requests = 0
  const model = createOpenAI({
    apiKey: "test-only",
    fetch: async (_, init) => {
      const request = JSON.parse(String(init!.body))
      const prompt = request.messages.at(-1).content
      assert.doesNotMatch(prompt, /seed|holdout/)
      if (requests === 1) assert.match(prompt, /Actual row = \[1,1,-1,1,1,1,1\]/)
      if (requests === 2) assert.match(prompt, /fixed no examples/)
      if (requests === 3) assert.match(prompt, /repeated a failed attempt/)
      const wrong = 'return {patch:await weights.patch({tensor:"classifier.weight",index:[8,0],value:-1})}'
      const code = [
        'return (await weights.read({tensor:"classifier.weight"}))[8]',
        wrong, wrong,
        'async () => {return {patch:await weights.patch({tensor:"classifier.weight",index:[8,row.indexOf(-1)],value:1})}}',
      ][requests++]
      assert.ok(code)
      return Response.json({
        id: "test", model: "local-test", created: 1, object: "chat.completion",
        choices: [{ index: 0, finish_reason: "stop", message: {
          role: "assistant", content: "```js\n" + code + "\n```",
        } }],
      })
    },
  }).chat("local-test")
  const { report } = await experiment({ mode: "agent", seed: 2, output }, bench => runLocalAgent(bench, model, task))
  assert.equal(requests, 4)
  assert.equal(report.trace.length, 3)
  assert.ok(report.verdict?.passed)
})
