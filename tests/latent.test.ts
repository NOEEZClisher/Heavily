import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises"
import { createServer } from "node:http"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { test } from "node:test"
import { promisify } from "node:util"
import { pythonExecutable, root, startPython } from "../src/runtime.ts"
import { startSandbox } from "../src/sandbox.ts"

const exec = promisify(execFile)
const python = (...args: string[]) => exec(pythonExecutable(), ["-I", "-B", ...args])
const cli = (cwd: string, ...args: string[]) => exec(join(root, "bin/heavily"), ["latent", ...args], {
  cwd, env: { ...process.env, XDG_STATE_HOME: cwd },
})

test("all three VAEs train, preserve no-ops and reject dev-only gains and malformed datasets", async () => {
  await python(join(root, "tests/latent_checks.py"))
})

test("latent Code Mode exposes only dev data and bounded numeric proposals", async t => {
  const directory = await mkdtemp(join(tmpdir(), "heavily-dev-"))
  const runtime = startPython("latent", {
    directory, version: "test", command: "run", epochs: 15,
    spec: { state: "activations", goal: "decrease", seed: 7, radius: 3, minGain: 0.5 },
  })
  t.after(() => { runtime.close(); return rm(directory, { recursive: true, force: true }) })
  await runtime.call("start", {})
  const worker = await startSandbox(runtime, "latent")
  t.after(() => worker.close())
  assert.doesNotMatch(await worker.description(), /holdout|finish|apply\(|weights\./)
  for (const code of [
    "latent.finish({})", "latent.apply({})", "weights.inspect({})",
    "latent.encode({index:0,split:'holdout'})", "latent.encode({index:48})",
    "latent.decode({z:[0,0,0]})", "latent.evaluate({delta:[0,0,0,0],passed:true})",
    "latent.evaluate({delta:[0,0,0,4]})", "fetch('http://127.0.0.1')",
  ]) assert.ok((await worker.execute("async () => " + code)).error, code)
  const reply = await worker.execute(`async () => {
    const {z} = await latent.encode({index:0})
    const {values} = await latent.decode({index:0, z, limit:2})
    const check = await latent.evaluate({delta:z.map(()=>0)})
    return [values.length, check.gain, check.eligible]
  }`)
  assert.deepEqual(reply.result, [2, 0, false])
})

test("the latent agent retries a rejected program using dev feedback and never sees holdout results", async t => {
  const cwd = await mkdtemp(join(tmpdir(), "heavily-agent-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  const prompts: string[] = []
  const server = createServer(async (req, res) => {
    let body = ""
    for await (const chunk of req) body += chunk
    prompts.push(JSON.stringify(JSON.parse(body).messages.map((m: {content: string}) => m.content)))
    const code = prompts.length === 1 ? "return {delta:[0,0,0,0]}"
      : "async () => ({delta:(await latent.inspect({})).direction})"
    res.writeHead(200, { "content-type": "application/json" })
    res.end(JSON.stringify({ id: "test", object: "chat.completion", created: 1, model: "test",
      choices: [{ index: 0, message: { role: "assistant", content: code }, finish_reason: "stop" }] }))
  })
  t.after(() => { server.close() })
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve))
  const address = server.address()
  assert.ok(address && typeof address === "object")
  const { stdout } = await exec(join(root, "bin/heavily"), ["latent", "agent", "--state", "weights"], {
    cwd, env: { ...process.env, XDG_STATE_HOME: cwd, HEAVILY_MODEL: "test", HEAVILY_API_KEY: "test-only",
      HEAVILY_DIRECT_JS: "1", HEAVILY_BASE_URL: "http://127.0.0.1:" + address.port + "/v1" },
  })
  assert.equal(prompts.length, 2)
  assert.match(prompts[0], /step = 1\./)
  assert.match(prompts[1], /verification.*eligible.*false/)
  assert.doesNotMatch(prompts.join(""), /test-only|holdout|randomGains/)
  const run = stdout.split("Run  ")[1].trim()
  const record = JSON.parse(await readFile(join(run, "report.json"), "utf8"))
  assert.equal(record.selected, 1)
  assert.ok(record.verdict.passed)
  assert.equal(record.trace[0].reply.verification.gain, 0)
  assert.match(await readFile(join(run, "report.html"), "utf8"), /"testSize":96/)
})

test("paired text inputs, codec reuse, replay, compact output, tamper and overwrite checks", async t => {
  const cwd = await mkdtemp(join(tmpdir(), "heavily latent-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  const script = join(root, "examples/latent_text.py")
  await python(script, join(cwd, "text"))
  const options = ["--state", "inputs", "--data", "text/pairs.safetensors"]
  const { stdout: trained } = await cli(cwd, "train", ...options)
  const checkpoint = trained.split("Run  ")[1].trim()
  const vae = join(checkpoint, "vae.safetensors")
  const { stdout } = await cli(cwd, "demo", ...options, "--vae", vae)
  assert.match(stdout, /Validation passed/)
  const run = stdout.split("Run  ")[1].trim()
  const report = JSON.parse(await readFile(join(run, "report.json"), "utf8"))
  assert.equal(report.verdict.passed, true)
  assert.equal(report.reused, true)
  assert.equal(report.info.dim, 4)
  assert.equal(report.verdict.holdout.readout, undefined)
  assert.match(await readFile(join(run, "report.html"), "utf8"), /"testSize":40/)
  assert.ok(report.verdict.holdout.gain > 0.8)
  assert.equal(report.trace[0].reply.verification.gain, report.verdict.dev.gain)
  assert.deepEqual(await readFile(vae), await readFile(join(run, "vae.safetensors")))
  const base = "text/new.safetensors"
  const source = await readFile(join(cwd, base))
  const apply = ["apply", run, "--base", base, "--tensor", "tokens", "--out", "edited.safetensors"]
  await cli(cwd, ...apply)
  assert.deepEqual(await readFile(join(cwd, base)), source)
  assert.match((await python(script, "read", join(cwd, "edited.safetensors"))).stdout, /The green mug seems warm/)
  await assert.rejects(cli(cwd, ...apply), /File exists/)
  await assert.rejects(cli(cwd, "replay", run), /--data/)
  assert.match((await cli(cwd, "replay", run, "--data", options[3])).stdout, /Replay verified/)
  await writeFile(join(run, "vae.safetensors"), "modified")
  await assert.rejects(cli(cwd, "replay", run, "--data", options[3]), /checksum mismatch/)
  await assert.rejects(cli(cwd, ...apply), /checksum mismatch/)
})

test("failed and spoofed edits cannot be applied, invalid options do not create runs", async t => {
  const cwd = await mkdtemp(join(tmpdir(), "heavily-bad-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  assert.match((await cli(cwd, "local", "--help")).stdout, /weights .*activations or inputs/)
  await assert.rejects(cli(cwd, "demo", "--state", "bad"), /--state must/)
  await assert.rejects(cli(cwd, "demo", "--min-gain", "0"), /Invalid --min-gain/)
  assert.deepEqual(await readdir(cwd), [])
  await writeFile(join(cwd, "zero.js"), "async () => ({delta:[0,0,0,0]})")
  await assert.rejects(cli(cwd, "run", "zero.js", "--epochs", "1"), /Command failed/)
  const dir = join(cwd, "heavily/runs")
  const run = join(dir, (await readdir(dir))[0])
  const file = join(run, "report.json")
  const report = JSON.parse(await readFile(file, "utf8"))
  assert.equal(report.verdict.passed, false)
  assert.equal(report.verdict.holdout, undefined)
  const apply = ["apply", run, "--base", "a", "--tensor", "b", "--out", "c"]
  await assert.rejects(cli(cwd, ...apply), /passing latent edit/)
  report.verdict.passed = true
  await writeFile(file, JSON.stringify(report))
  await assert.rejects(cli(cwd, ...apply), /checksum mismatch/)
})
