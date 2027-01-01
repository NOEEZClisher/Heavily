import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { mkdtemp, readFile, readdir, rm, stat, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { test } from "node:test"
import { promisify } from "node:util"
import { pythonExecutable, root } from "../src/runtime.ts"

const exec = promisify(execFile)
test("projection, interventions, sharded layout, restoration and paired statistics", async () => {
  await exec(pythonExecutable(), ["-I", "-B", join(root, "tests/study_checks.py")])
})

test("study survives a failed scorer, rejects drift, resumes once per seed and verifies without scorer execution", async t => {
  const cwd = await mkdtemp(join(tmpdir(), "heavy study-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  const command = async (...args: string[]) => (await exec(join(root, "bin/heavily"), ["study", ...args], { cwd })).stdout
  const example = join(root, "examples/study.json")
  const dir = join(cwd, "run")
  const scorer = join(cwd, "score.py")
  const data = join(cwd, "tracked")
  await writeFile(data, "fixed")
  const code = `import pathlib
def score(weights, seed):
    if seed==7 and not pathlib.Path("recovered").exists():
        raise ValueError("simulated interruption")
    return {"items": {str(seed): float(weights["2.weight"][11,11])}, "metrics":{"preserved": 1}}
`
  await writeFile(scorer, code)
  await exec(pythonExecutable(), ["-I","-B", join(root, "examples/make_classifier.py"), join(cwd, "model")])
  const args = [example,"--base","model/network.safetensors","--scorer",scorer,"--output",dir,"--track",data]
  await assert.rejects(command(...args), /simulated interruption/)
  const [id] = await readdir(dir)
  const run = join(dir, id)
  const file = join(run, "units/3.json")
  const time = (await stat(file)).mtimeMs
  assert.match(await command("status", run), /1\/12 complete/)
  const resume = [...args, "--resume", id, "--devices", "cpu,cpu"]
  await writeFile(data, "changed")
  await assert.rejects(command(...resume), /Resume refused/)
  await writeFile(data, "fixed")
  await writeFile(join(cwd, "recovered"), "ok")
  await command(...resume)
  assert.equal((await stat(file)).mtimeMs, time)
  assert.equal((await readdir(join(run, "units"))).length, 12)
  assert.ok(!(await readdir(run)).some(f => f.endsWith(".safetensors")))
  assert.match(await command("verify", run, "--inputs"), /Verified unit/)
  await writeFile(scorer, 'raise RuntimeError("should never execute")')
  await command("verify", run)
  await assert.rejects(command("verify", run, "--inputs"), /Study inputs have changed/)
  const doc = JSON.parse(await readFile(file,"utf8"))
  doc.data.results.base.metrics.accuracy = 100
  await writeFile(file, JSON.stringify(doc))
  await assert.rejects(command("verify", run), /Checksum mismatch/)
})

test("sharded Code Mode study rejects baseline drift and duplicate GPUs, then runs on distinct checkpoints", async t => {
  const cwd = await mkdtemp(join(tmpdir(), "heavy index-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  const cli = async (...args: string[]) => (await exec(join(root,"bin/heavily"),args,{cwd})).stdout
  await exec(pythonExecutable(), ["-I","-B","-c",`
from safetensors.torch import save_file
import json,torch
for i in [0,1]:
    save_file({"x":torch.tensor([float(i+1)])},f"{i}.safetensors")
    save_file({"bias":torch.tensor([0.])},f"bias{i}.safetensors")
    json.dump({"weight_map":{"x":f"{i}.safetensors","bias":f"bias{i}.safetensors"}},open(f"{i}.safetensors.index.json","w"))
`],{cwd})
  assert.equal(JSON.parse(await cli("inspect","0.safetensors.index.json")).totalTensors,2)
  await writeFile(join(cwd,"plan.json"),JSON.stringify({name:"test",unit:"seed",seeds:[0,1],metric:"loss",direction:"min"}))
  await writeFile(join(cwd,"program.js"),'async () => [{id:"remove",edits:[{op:"zero",tensor:"x"}]}]')
  const scorer = join(cwd,"scorer.py")
  const args = ["study","plan.json","--base","{seed}.safetensors.index.json","--scorer",scorer,
    "--program","program.js","--output","studies"]
  await writeFile(scorer, 'def score(m,seed):\n m["bias"].add_(1)\n return {"metrics":{"loss":m["bias"].item()}}')
  await assert.rejects(cli(...args, "--devices","cuda:0,cuda:0"), /same GPU twice/)
  await assert.rejects(cli(...args), /Baseline drift/)
  await writeFile(scorer, 'def score(m,seed):\n return {"metrics":{"loss":m["x"].item()}}')
  assert.match(await cli(...args), /\+1\.5 /)
})
