import { spawn } from "node:child_process"
import { readFile } from "node:fs/promises"
import { join, resolve } from "node:path"
import { pythonExecutable, root, runs, startRuntime } from "./runtime.ts"
import { startSandbox } from "./sandbox.ts"

async function generate(base: string, program: string) {
  const source = await readFile(program, "utf8")
  const runtime = startRuntime({ kind: "checkpoint", source: resolve(base) })
  try {
    const sandbox = await startSandbox(runtime, "checkpoint")
    try {
      const reply = await sandbox.execute(source)
      if (reply.error) throw Error(reply.error)
      if (!Array.isArray(reply.result)) throw Error("The study program must return an array of candidates")
      return { source, result: reply.result }
    } finally {
      await sandbox.close()
    }
  } finally {
    runtime.close()
  }
}

export async function study(args: string[]) {
  function option(key: string) {
    const index = args.findIndex(arg => arg === key || arg.startsWith(key + "="))
    if (index < 0) return
    return args[index] === key ? args[index + 1] : args[index].slice(key.length + 1)
  }
  const base = option("--base"), program = option("--program")
  const run = !["verify", "status"].includes(args[0]) && !args.includes("--help")
  const first = run && base?.includes("{seed}") && program
    ? base.replaceAll("{seed}", String(JSON.parse(await readFile(args[0], "utf8")).seeds[0])) : base
  const data = run && first && program ? await generate(first, program) : null
  const child = spawn(pythonExecutable(), ["-I", "-u", "-B", join(root, "runtime/study.py"), ...args], {
    env: { ...process.env, HEAVILY_RUNS: runs }, stdio: ["pipe", "inherit", "inherit"],
  })
  const stop = () => child.kill("SIGTERM")
  process.once("SIGINT", stop)
  process.once("SIGTERM", stop)
  try {
    child.stdin.on("error", () => {})
    child.stdin.end(JSON.stringify(data))
    process.exitCode = await new Promise<number>((res, reject) => {
      child.once("error", reject)
      child.once("close", code => res(code ?? 1))
    })
  } finally {
    process.removeListener("SIGINT", stop)
    process.removeListener("SIGTERM", stop)
  }
}
