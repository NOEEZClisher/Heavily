import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { existsSync } from "node:fs"
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { after, before, test } from "node:test"
import { promisify } from "node:util"
import { createOpenAI } from "@ai-sdk/openai"
import { runAgent, runLocalAgent } from "../src/agent.ts"
import { experiment, inspectCheckpoint, replay } from "../src/experiment.ts"
import { pythonExecutable, root } from "../src/runtime.ts"

const output = await mkdtemp(join(tmpdir(), "heavily-checkpoint-"))
const source = join(output, "mixed.safetensors")
const network = join(output, "model", "network.safetensors")
const evaluation = join(output, "model", "evaluation.json")
const python = (...args: string[]) => promisify(execFile)(pythonExecutable(), ["-I", "-B", ...args])

before(async () => {
  await python(join(root, "examples/make_classifier.py"), join(output, "model"))
  await python("-c", `
import sys, torch
from safetensors.torch import save_file
save_file({
    "stem.kernel": torch.arange(12*13*8*9).reshape(12,13,8,9).to(torch.bfloat16),
    "projection.weight": torch.eye(3, 15).half(),
    "projection.bias": torch.zeros(3).half(),
    "scale": torch.tensor(-1.25, dtype=torch.float64),
    "count": torch.tensor(17, dtype=torch.int64),
    **{f"extra.{i}": torch.tensor([0.]) for i in range(60)}
}, sys.argv[1], metadata={"family":"test", "version":"v1"})
`, source)
})
after(() => rm(output, { recursive: true, force: true }))

test("arbitrary ranks, pages, mixed precision and metadata survive an unscored edit and replay", async () => {
  const original = await readFile(source)
  const info = await inspectCheckpoint(source)
  assert.equal(info.totalTensors, 65)
  assert.equal(info.nextOffset, null)
  assert.deepEqual(info.tensors["stem.kernel"], [12, 13, 8, 9])
  assert.equal(info.dtypes["stem.kernel"], "BF16")
  assert.deepEqual(info.tensors.scale, [])
  const { directory, report } = await experiment({ mode: "run", output, source }, async bench => {
    assert.equal(bench.baseline.nextOffset, 50)
    assert.doesNotMatch(bench.description, /digit 8|seven-segment|classifier\.weight|correctEights|regressions/)
    const page = await bench.execute('async () => weights.inspect({prefix:"stem."})')
    assert.deepEqual(page.result, { kind: "checkpoint", tensors: { "stem.kernel": [12,13,8,9] },
      dtypes: { "stem.kernel": "BF16" }, totalTensors: 1, nextOffset: null })
    const read = await bench.execute(`async () => [
      await weights.read({tensor:"stem.kernel",index:[0,0,1],offset:2,limit:3}),
      await weights.read({tensor:"count",index:[]}),
      await weights.read({tensor:"scale",index:[]})
    ]`)
    assert.deepEqual(read.result, [[11, 12, 13], 17, -1.25])
    assert.match((await bench.execute('async () => weights.read({tensor:"stem.kernel"})')).error!, /offset/)
    const reply = await bench.execute(`async () => {
      const patch = await weights.patch({tensor:"stem.kernel",index:[11,12,7,8],value:1.1})
      return {patch}
    }`)
    assert.equal(reply.verification?.kind, "checkpoint")
    assert.equal(reply.verification?.correct, undefined)
    assert.equal(reply.verification?.diff.value, 1.1015625)
  })
  assert.ok(report.verdict && "saved" in report.verdict)
  assert.equal(report.verdict.passed, undefined)
  assert.deepEqual(await readFile(source), original)
  assert.deepEqual(await readFile(join(directory, "base.safetensors")), original)
  const edited = await readFile(join(directory, "edited.safetensors"))
  const changed = original.reduce((n, byte, i) => n + Number(byte !== edited[i]), 0)
  assert.equal(edited.length, original.length)
  assert.ok(changed > 0 && changed <= 2)
  const copy = await replay(directory)
  assert.deepEqual(await readFile(join(copy, "edited.safetensors")), edited)
  await python("-c", `
import sys
from safetensors import safe_open
with safe_open(sys.argv[1],framework="pt") as f:
    assert f.metadata()=={"family":"test","version":"v1"}
    assert f.get_tensor("stem.kernel")[11,12,7,8].item()==1.1015625
    assert f.get_tensor("count").item()==17
`, join(directory, "edited.safetensors"))
})

test("dynamic bounds, rank, dtype, precondition, rounding and overflow are enforced on raw submissions", async () => {
  const { report } = await experiment({ mode: "run", output, source }, async bench => {
    for (const patch of [
      { tensor: "not-found", index: [], value: 1 },
      { tensor: "count", index: [], value: 88 },
      { tensor: "projection.bias", index: [3], value: 1 },
      { tensor: "projection.bias", index: [true], value: 1 },
      { tensor: "projection.bias", index: [0], value: 1e-15 },
      { tensor: "projection.bias", index: [1], value: 1e10 },
      { tensor: "projection.weight", index: [0], value: 2 },
      { tensor: "stem.kernel", index: [11,12,7,9], value: 3 },
      { tensor: "scale", index: [0], value: 5 },
      { tensor: "scale", index: [], before: 0, value: 5 },
    ]) {
      const reply = await bench.execute("async () => ({patch:" + JSON.stringify(patch) + "})")
      assert.ok(reply.error, JSON.stringify(patch))
      assert.ok(!bench.submitted())
    }
    const reply = await bench.execute('async () => ({patch:{tensor:"scale",index:[],value:1234.5}})')
    assert.deepEqual(reply.verification?.diff, { tensor: "scale", index: [], before: -1.25, value: 1234.5 })
  })
  assert.ok(report.editedHash)
})

test("invalid evaluation leaves no orphan checkpoint copy", async () => {
  const directory = join(output, "invalid")
  const file = join(output, "invalid.json")
  await writeFile(file, JSON.stringify({ layers: [{weight: "0.weight"}, {weight: "0.weight"}] }))
  await assert.rejects(experiment({ mode: "run", output: directory, source: network, evaluation: file },
    async () => assert.fail("Invalid networks must be rejected before execution")), /does not match the previous layer/)
  assert.deepEqual(await readdir(directory), [])
})

test("custom feedforward classifier uses its own layers, examples and unseen data", async () => {
  const code = await readFile(join(root, "examples/repair-classifier.js"), "utf8")
  const { report, directory } = await experiment({ mode: "run", output, source: network, evaluation }, async bench => {
    assert.equal(bench.baseline.kind, "classification")
    assert.equal(bench.baseline.dev!.correct, 11)
    assert.deepEqual(bench.baseline.devMistakes, [{label: 11, prediction: 0}])
    assert.doesNotMatch(bench.description, /digit 8|seven-segment|classifier\.weight|correctEights|holdout/)
    assert.ok((await bench.execute('async () => weights.examples({split:"holdout"})')).error)
    assert.ok((await bench.execute('async () => weights.forward({inputs:[[0, 1]]})')).error)
    const check = await bench.execute(`async () => {
      const rows = await weights.examples({label:11})
      const inputs = rows.map(r => r.input)
      const patch = await weights.patch({tensor:"2.weight",index:[11,11],value:1})
      const updated = await weights.forward({inputs,patch})
      const original = await weights.forward({inputs})
      return [inputs[0].length, updated.predictions, original.predictions]
    }`)
    assert.deepEqual(check.result, [13, [11], [0]])
    const bad = await bench.execute('async () => ({patch:{tensor:"2.bias",index:[11],value:100}})')
    assert.equal(bad.verification?.regressions, 11)
    assert.equal(bad.verification?.eligible, false)
    assert.ok(!bench.submitted())
    assert.equal((await bench.execute(code)).verification?.eligible, true)
  })
  assert.ok(report.verdict?.passed)
  assert.deepEqual(report.verdict.before, { total: 24, correct: 22, regressions: 0 })
  assert.deepEqual(report.verdict.after, { total: 24, correct: 24, regressions: 0 })
  await replay(directory)
  await writeFile(join(directory, "evaluation.json"), "{}")
  await assert.rejects(replay(directory), /Evaluation data has changed/)
})

test("inferred linear layer accepts a bias edit but rejects a holdout regression", async () => {
  const input = (i: number, x: number) => Array.from({ length: 15 }, (_, j) => i === j ? x : 0)
  const file = join(output, "eval.json")
  await writeFile(file, JSON.stringify({
    dev: [{ input: input(0, 0.5), label: 2 }, { input: input(1, 2), label: 1 }],
    holdout: [{ input: input(1, 0.75), label: 1 }, { input: input(0, 0.25), label: 2 }],
  }))
  const { report, directory } = await experiment({ mode: "run", output, source, evaluation: file }, async bench => {
    const reply = await bench.execute('async () => ({patch:{tensor:"projection.bias",index:[2],value:1}})')
    assert.ok(reply.verification?.eligible)
  })
  assert.ok(report.verdict && report.verdict.passed === false)
  assert.equal(report.verdict.after.regressions, 1)
  assert.ok(!existsSync(join(directory, "edited.safetensors")))
})

test("both agent protocols operate on actual names without the digit prompt", async () => {
  for (const solve of [runAgent, runLocalAgent]) {
    let calls = 0
    const model = createOpenAI({
      apiKey: "test-only",
      fetch: async (_, init) => {
        const request = JSON.parse(String(init!.body))
        calls++
        assert.match(request.messages[0].content, /2\.weight/)
        assert.doesNotMatch(JSON.stringify(request), /digit 8|seven-segment|classifier\.weight/)
        const code = 'return {patch:await weights.patch({tensor:"2.weight",index:[11,11],value:1})}'
        const message = solve === runAgent
          ? { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function",
            function: { name: "codemode", arguments: JSON.stringify({ code }) } }] }
          : { role: "assistant", content: code }
        return Response.json({
          id: "test", model: "test", created: 1, object: "chat.completion",
          choices: [{ index: 0, message, finish_reason: solve === runAgent ? "tool_calls" : "stop" }],
        })
      },
    }).chat("test")
    const { report } = await experiment({ mode: "agent", source: network, output }, bench =>
      solve(bench, model, "Change 2.weight at [11,11] to 1"))
    assert.equal(calls, 1)
    assert.ok(report.editedHash)
  }
})

test("local classifier agent sees dev feedback and skips duplicate rejected programs", async () => {
  let turn = 0
  const model = createOpenAI({
    apiKey: "test-only",
    fetch: async (_, init) => {
      const { messages } = JSON.parse(String(init!.body))
      turn++
      assert.match(messages[0].content, /"devMistakes":\[\{"label":11,"prediction":0\}\]/)
      if (turn === 2) assert.match(messages[1].content, /Rejected edit at 2\.weight\[0,0\]/)
      if (turn === 3) assert.match(messages[1].content, /already tried/)
      const entry = turn < 3 ? "index:[0,0],value:-1" : "index:[11,11],value:1"
      const content = `async () => ({patch: await weights.patch({tensor:"2.weight",${entry}})})`
      return Response.json({
        id: "test", model: "test", created: 1, object: "chat.completion",
        choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
      })
    },
  }).chat("test")
  const { report } = await experiment({ mode: "agent", source: network, evaluation, output },
    bench => runLocalAgent(bench, model, "Fix the classifier."))
  assert.equal(turn, 3)
  assert.equal(report.trace.length, 2)
  assert.ok(report.verdict?.passed)
})
