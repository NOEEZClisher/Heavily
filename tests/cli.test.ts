import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { mkdtemp, readdir, rm, symlink } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { test } from "node:test"
import { promisify } from "node:util"
import pkg from "../package.json" with { type: "json" }

test("CLI symlink works from outside the project and keeps outputs in user state", async t => {
  const cwd = await mkdtemp(join(tmpdir(), "heavily cli-"))
  t.after(() => rm(cwd, { recursive: true, force: true }))
  const executable = join(cwd, "heavily")
  await symlink(new URL("../bin/heavily", import.meta.url), executable)
  const state = join(cwd, "run data")
  const invoke = async (...args: string[]) => (await promisify(execFile)(executable, args, {
    cwd, env: { ...process.env, XDG_STATE_HOME: state },
  })).stdout
  assert.equal((await invoke("--version")).trim(), "heavily " + pkg.version)
  const help = await invoke("local", "--help")
  assert.match(help, /heavily <command>/)
  assert.match(help, /inspect FILE/)
  assert.doesNotMatch(help, /\p{Script=Hangul}/u)
  await assert.rejects(invoke("session", "--base", ""), /--base needs a path/)
  await assert.rejects(invoke("session", "--eval", "task.json"), /--eval requires --base/)
  assert.match(await invoke("runs"), /No runs yet/)
  assert.match(await invoke("demo", "--seed", "2"), /Validation passed/)
  const [id] = await readdir(join(state, "heavily/runs"))
  assert.match(id, /^demo-/)
  const base = join("run data", "heavily/runs", id, "base.safetensors")
  const info = JSON.parse(await invoke("inspect", base))
  assert.equal(info.kind, "checkpoint")
  assert.deepEqual(info.tensors["classifier.weight"], [10, 7])
  assert.deepEqual(await readdir(join(state, "heavily/runs")), [id])
  assert.ok((await invoke("runs")).includes(id))
  assert.match(await invoke("replay", id), /Replay verified/)
  const session = promisify(execFile)(executable, ["session", "--base", base], {
    cwd, env: { ...process.env, XDG_STATE_HOME: state },
  })
  session.child.stdin!.end([
    ".help",
    'async () => weights.read({tensor:"classifier.bias", index:[0]})',
    'async () => ({patch: await weights.patch({tensor:"classifier.bias", index:[0], value:1})})',
    "",
  ].join("\n"))
  const { stdout } = await session
  assert.match(stdout, /Checkpoint saved\. Structure verified\. Model behavior was not evaluated\./)
  assert.match(stdout, /Programs  2/)
  assert.doesNotMatch(stdout, /heavily>|digit 8|\p{Script=Hangul}/u)
  assert.match(await invoke("runs"), /saved \(unscored\)/)
  assert.deepEqual((await readdir(cwd)).sort(), ["heavily", "run data"])
})
