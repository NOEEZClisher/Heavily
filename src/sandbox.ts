import { randomUUID } from "node:crypto"
import { join } from "node:path"
import { build } from "esbuild"
import { Miniflare, Response } from "miniflare"
import { root, type Profile, type startRuntime } from "./runtime.ts"

const weights = new Set(["inspect", "read", "examples", "forward", "patch", "evaluate"])
const latent = new Set(["inspect", "encode", "decode", "evaluate"])

async function bundle() {
  const result = await build({
    entryPoints: [join(root, "src/worker.ts")], format: "esm", platform: "browser",
    conditions: ["workerd", "worker"], external: ["cloudflare:*", "node:*"],
    target: "es2023", bundle: true, write: false,
  })
  return result.outputFiles[0].text
}

let workerCode: Promise<string> | undefined

export async function startSandbox(runtime: ReturnType<typeof startRuntime>, profile: Profile | "latent") {
  const exposed = profile === "latent" ? latent : weights
  const token = randomUUID()
  const contents = await (workerCode ??= bundle())
  const mf = new Miniflare({
    host: "127.0.0.1", cf: false, enableDevRegistry: false,
    workers: [{ config: {
      name: "heavily", compatibilityDate: "2026-12-01", compatibilityFlags: ["nodejs_compat"],
      manifest: { mainModule: "worker.js", modules: { "worker.js": { type: "esm", contents } } },
      env: {
        TOKEN: { type: "text", value: token },
        PROFILE: { type: "text", value: profile },
        LOADER: { type: "worker-loader" },
        RUNTIME: {
          type: "fetcher",
          async handler(request) {
            const op = new URL(request.url).pathname.slice(1)
            if (!exposed.has(op)) return new Response("Unknown tool", { status: 403 })
            try {
              return Response.json(await runtime.call(op, await request.json()))
            } catch (error) {
              return new Response(String(error), { status: 400 })
            }
          },
        },
      },
    } }],
  })
  async function dispatch(code?: string) {
    const response = await mf.dispatchFetch("http://heavily.local/", {
      headers: { authorization: token }, method: code === undefined ? "GET" : "POST", body: code,
      signal: AbortSignal.timeout(12_000),
    })
    if (!response.ok) throw new Error("Worker failed: " + (await response.text()).slice(0, 500))
    return response
  }
  return {
    async description() { return (await dispatch()).text() },
    async execute(code: string) { return (await dispatch(code)).json() as Promise<CodeOutput> },
    close() { return mf.dispose() },
  }
}

export type CodeOutput = { result?: unknown, error?: string, logs?: string[] }
