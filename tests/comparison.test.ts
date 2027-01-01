import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { existsSync } from "node:fs"
import { copyFile, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { after, before, test } from "node:test"
import { promisify } from "node:util"
import { batch, verifyCompact } from "../src/comparison.ts"
import { replay } from "../src/experiment.ts"
import { pythonExecutable, root } from "../src/runtime.ts"

const work = await mkdtemp(join(tmpdir(), "heavily batch-"))
const source = join(work, "fixture/network.safetensors")
const evaluation = join(work, "fixture/evaluation.json")
const examples = join(root, "examples")
const list = join(examples, "compare.json")
const evaluator = join(examples, "evaluator.py")
const cli = async (...args: string[]) => (await promisify(execFile)(join(root, "bin/heavily"), args, { cwd: work })).stdout

before(async () => {
  await promisify(execFile)(pythonExecutable(), ["-I", "-B", join(examples, "make_classifier.py"), join(work, "fixture")])
})
after(() => rm(work, { recursive: true, force: true }))

test("one external evaluator compares isolated edits to the base and replays only on explicit request", async () => {
  const original = await readFile(source)
  const output = join(work, "external")
  const text = await cli("batch", list, "--base", source, "--evaluator", evaluator,
    "--metric", "loss", "--minimize", "--output", output, "--seed", "87")
  assert.match(text, /minimize loss/)
  const [id] = await readdir(output)
  const path = join(output, id)
  assert.deepEqual(await readdir(path), ["report.json"])
  const report = JSON.parse(await readFile(join(path, "report.json"), "utf8"))
  const { comparison } = report
  assert.deepEqual(comparison.ranking, ["repair", "control", "bias"])
  assert.equal(comparison.base.score, 11)
  assert.deepEqual(comparison.candidates.map((r: { metrics: { score: number } }) => r.metrics.score), [12, 10, 1])
  assert.ok(comparison.candidates[0].delta < 0)
  assert.match(await cli("runs", "--output", output), /3 patches \(loss\)/)
  assert.match(await cli("replay", id, "--output", output), /External scores were not rerun/)
  assert.match(await cli("replay", path, "--evaluator", evaluator), /Replay verified/)
  assert.deepEqual(await readdir(path), ["report.json"])
  const target = join(work, "winner.safetensors")
  await assert.rejects(cli("export", path, target), /candidate ID/)
  await cli("export", id, "repair", target, "--output", output)
  assert.equal((await readFile(target)).length, original.length)
  const snapshot = await readFile(target)
  assert.equal(original.filter((b, i) => b !== snapshot[i]).length, 1)
  await assert.rejects(cli("export", path, "bias", target), /EEXIST/)
  assert.deepEqual(await readFile(target), snapshot)
  assert.deepEqual(await readFile(source), original)
})

test("Code Mode generates independent candidates and classifier export enforces the holdout gate", async () => {
  const file = join(work, "edits.js")
  await writeFile(file, `async () => {
    const tensor = "2.weight", index = [11, 11]
    const before = await weights.read({tensor, index})
    return [1, -2].map((value, i) => ({id:"try"+i, tensor, index, before, value}))
  }`)
  const { directory, report } = await batch(file, { source, evaluation, output: work })
  assert.deepEqual(report.comparison.candidates.map(r => r.diff.before), [-1, -1])
  assert.deepEqual(report.comparison.candidates.map(r => r.metrics?.correct), [12, 11])
  assert.deepEqual(report.comparison.candidates.map(r => r.eligible), [true, false])
  assert.doesNotMatch(JSON.stringify(report), /holdout/)
  assert.deepEqual(await readdir(directory), ["report.json"])
  await replay(directory)
  const destination = join(work, "held.safetensors")
  await assert.rejects(cli("export", directory, "try1", destination), /validation failed/)
  assert.ok(!existsSync(destination))
  await cli("export", directory, "try0", destination)
  assert.ok(existsSync(destination))
})

test("single Code Mode patches can be kept without snapshots, relocated by hash and exported", async () => {
  const output = join(work, "single")
  const base = join(work, "relocate.safetensors")
  await copyFile(source, base)
  const program = join(examples, "repair-classifier.js")
  const reply = await cli("run", program, "--base", base, "--eval", evaluation, "--patch-only", "--output", output)
  assert.match(reply, /Patch recorded/)
  const path = join(output, (await readdir(output))[0])
  assert.deepEqual(await readdir(path), ["report.json"])
  await writeFile(base, "changed")
  await assert.rejects(replay(path), /Base checkpoint has changed/)
  await replay(path, { source })
  await cli("export", path, "materialized.safetensors", "--base", source)
  assert.ok(existsSync(join(work, "materialized.safetensors")))
  const report = JSON.parse(await readFile(join(path, "report.json"), "utf8"))
  report.comparison.candidates[0].diff.value = 25
  await assert.rejects(verifyCompact(report, { source }), /altered comparison/)
})

test("malformed batches and mismatched evaluator replies fail without publishing a run", async () => {
  const output = join(work, "invalid")
  const bad = join(work, "bad.json")
  const first = { tensor: "2.weight", index: [11, 11], value: 1 }
  for (const rows of [[], [{ ...first, id: "base" }], [{ ...first, id: "t" }, { ...first, id: "t" }],
    [first, { ...first, before: 2 }], [{ ...first, score: 100 }]]) {
    await writeFile(bad, JSON.stringify(rows))
    await assert.rejects(batch(bad, { source, output }))
  }
  const script = join(work, "broken.py")
  await writeFile(script, 'print(\'{"id":"forged","metrics":{"score":500}}\')\n')
  await assert.rejects(batch(list, { source, evaluator: script, output }), /External evaluator failed/)
  await writeFile(script, 'print(\'{"id":"base","metrics":{"score":1e350}}\')\n')
  await assert.rejects(batch(list, { source, evaluator: script, output }), /External evaluator failed/)
  assert.ok(!existsSync(output))
})

test("single external evaluation runs once per session and verifies the evaluator fingerprint", async () => {
  const script = join(work, "measure.py")
  const program = join(work, "edit.js")
  const output = join(work, "single-external")
  await writeFile(script, `from heavily_eval import serve
seen = []
def score(req):
    assert req["seed"] == 1
    seen.append(req["id"])
    return {"score": len(seen)}
serve(score)
`)
  await writeFile(program, 'async () => ({patch:{tensor:"2.weight",index:[11,11],value:1}})')
  const text = await cli("run", program, "--base", source, "--evaluator", script, "--seed", "1", "--output", output)
  assert.match(text, /Δ \+1/)
  const directory = join(output, (await readdir(output))[0])
  assert.deepEqual(await readdir(directory), ["report.json"])
  await writeFile(script, 'raise Exception("must never be executed")')
  await assert.rejects(replay(directory, { evaluator: script }), /Evaluator does not match/)
  await replay(directory)
})
