import { spawn } from "node:child_process"
import { createHash } from "node:crypto"
import { createReadStream } from "node:fs"
import { stat } from "node:fs/promises"
import { delimiter, join } from "node:path"
import { createInterface } from "node:readline"
import { z } from "zod"
import { pythonExecutable, root } from "./runtime.ts"

export async function digest(path: string) {
  if (!(await stat(path)).isFile()) throw Error("Expected a regular file at " + path)
  const hash = createHash("sha256")
  for await (const chunk of createReadStream(path)) hash.update(chunk)
  return hash.digest("hex")
}

export type Patch = { tensor: string, index: number[], before: number, value: number }
export type Candidate = { id: string, diff: Patch }
export type Scores = Record<string, number>
type Context = { source: string, baseHash: string, seed: number }
const response = z.strictObject({
  id: z.string(),
  metrics: z.record(z.string().regex(/^[A-Za-z][\w.\/-]{0,79}$/), z.number()),
})

// Only the CLI can start a trusted evaluator. Neither a program nor a report selects an executable.
export async function externalScores(file: string, ctx: Context, candidates: Candidate[], metric: string) {
  const python = file.endsWith(".py")
  const executable = python ? process.env.HEAVILY_EVALUATOR_PYTHON || pythonExecutable() : file
  const env = { ...process.env }
  delete env.OPENAI_API_KEY
  delete env.HEAVILY_API_KEY
  env.PYTHONDONTWRITEBYTECODE = "1"
  env.PYTHONPATH = [join(root, "runtime"), env.PYTHONPATH].filter(Boolean).join(delimiter)
  const child = spawn(executable, python ? ["-B", "-u", file] : [], { stdio: ["pipe", "pipe", "inherit"], env })
  const rows = [{ id: "base", diff: null }, ...candidates]
  const results: Scores[] = []
  let failure: Error | undefined
  let timer: NodeJS.Timeout
  function fail(error: Error) {
    failure ??= error
    child.kill("SIGKILL")
  }
  const done = new Promise<number | null>(resolve => child.once("close", resolve))
  child.once("error", fail)
  child.stdin.on("error", fail)
  const lines = createInterface({ input: child.stdout })
  function send() {
    clearTimeout(timer)
    const row = rows[results.length]
    timer = setTimeout(() => fail(Error("Evaluator timed out at " + (row?.id ?? "shutdown"))), 300_000)
    if (!row) return child.stdin.end()
    child.stdin.write(JSON.stringify({
      id: row.id, base: ctx.source, baseHash: ctx.baseHash, seed: ctx.seed, patch: row.diff,
    }) + "\n")
  }
  try {
    send()
    for await (const line of lines) {
      const expected = rows[results.length]?.id
      const parsed = response.safeParse(JSON.parse(line))
      if (!expected || !parsed.success || parsed.data.id !== expected) {
        throw Error("Expected matching id and finite numeric metrics for " + (expected ?? "end of stream"))
      }
      const { metrics } = parsed.data
      if (!Object.hasOwn(metrics, metric)) throw Error("Missing objective metric " + metric)
      if (results.length && Object.keys(results[0]).sort().join() !== Object.keys(metrics).sort().join()) {
        throw Error("Metric names changed at " + expected)
      }
      results.push(metrics)
      send()
    }
    const status = await done
    if (failure) throw failure
    if (status !== 0 || results.length !== rows.length) {
      throw Error(`Exit status ${status}, received ${results.length} of ${rows.length} results`)
    }
    return results
  } catch (error) {
    throw Error("External evaluator failed. " + String(error))
  } finally {
    clearTimeout(timer!)
    lines.close()
    if (child.exitCode === null) child.kill("SIGKILL")
    await done
  }
}
