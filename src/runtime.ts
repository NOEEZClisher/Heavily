import { spawn } from "node:child_process"
import { existsSync } from "node:fs"
import { homedir } from "node:os"
import { createInterface } from "node:readline"
import { join } from "node:path"

export const root = join(import.meta.dirname, "..")
const data = join(process.env.XDG_DATA_HOME || join(homedir(), ".local/share"), "heavily")
export const runs = join(process.env.XDG_STATE_HOME || join(homedir(), ".local/state"), "heavily/runs")

export type Profile = "digits" | "checkpoint" | "classification"
type RuntimeConfig = {
  kind: Profile
  directory?: string
  seed?: number
  source?: string
  evaluation?: string
  exportTo?: string
}

export function pythonExecutable() {
  const devPython = join(root, ".venv/bin/python")
  const python = process.env.HEAVILY_PYTHON || (existsSync(devPython) ? devPython : join(data, "venv/bin/python"))
  if (!existsSync(python)) throw Error("Python executable not found at " + python)
  return python
}

export function startRuntime(config: RuntimeConfig) {
  return startPython("weights", config)
}

export function startPython(entry: "weights" | "latent", config: object) {
  const child = spawn(pythonExecutable(), [
    "-I", "-B", "-u", join(root, "runtime", entry + ".py"), JSON.stringify(config),
  ], { stdio: ["pipe", "pipe", "inherit"], env: { PATH: process.env.PATH } })

  // The Python loop replies in order, including for simultaneous JS tool calls.
  const queue: Array<{ resolve: (value: unknown) => void, reject: (error: Error) => void }> = []
  let failure: Error | undefined
  function fail(error: Error) {
    failure = error
    for (const item of queue.splice(0)) item.reject(error)
  }
  child.on("error", fail)
  child.stdin.on("error", fail)
  child.on("close", code => fail(failure ?? new Error("PyTorch runtime stopped (" + code + ")")))
  createInterface({ input: child.stdout }).on("line", line => {
    const pending = queue.shift()
    if (!pending) return
    try {
      const reply = JSON.parse(line)
      if ("error" in reply) pending.reject(new Error(reply.error))
      else pending.resolve(reply.result)
    } catch {
      pending.reject(new Error("Invalid response from PyTorch"))
    }
  })
  return {
    call(op: string, args: unknown): Promise<unknown> {
      return new Promise((resolve, reject) => {
        if (failure) return reject(failure)
        const line = JSON.stringify([op, args])
        queue.push({ resolve, reject })
        child.stdin.write(line + "\n")
      })
    },
    close() {
      child.stdin.end()
    },
  }
}
