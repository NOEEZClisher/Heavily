import { DynamicWorkerExecutor, truncateResult } from "@cloudflare/codemode"
import { createCodeTool, type ToolDescriptor } from "@cloudflare/codemode/ai"
import { z } from "zod"
import type { Profile } from "./runtime.ts"

interface Env {
  LOADER: WorkerLoader
  TOKEN: string
  PROFILE: Profile | "latent"
  RUNTIME: Fetcher
}

const position = z.int().nonnegative()
const tensor = z.string().min(1)
const input = z.array(z.number()).min(1)
const patch = z.strictObject({
  tensor, index: z.array(position), value: z.number(), before: z.number().optional(),
})
const metrics = z.object({ correct: z.number(), total: z.number() })
const page = { offset: position.optional(), limit: z.int().min(1).max(100).optional() }

function codeTool(env: Env) {
  let remaining = 32
  function remote(name: string, description: string, inputSchema: z.ZodType, outputSchema: z.ZodType): ToolDescriptor {
    return {
      description, inputSchema, outputSchema,
      async execute(args) {
        if (--remaining < 0) throw new Error("Tool call budget exhausted")
        const response = await env.RUNTIME.fetch("http://runtime/" + name, {
          method: "POST", body: JSON.stringify(args),
        })
        if (!response.ok) throw new Error(await response.text())
        return response.json()
      },
    }
  }

  const executor = new DynamicWorkerExecutor({
    loader: env.LOADER, globalOutbound: null, timeout: 5000, limits: { cpuMs: 1000, subRequests: 40 },
  })
  if (env.PROFILE === "latent") {
    const vector = z.array(z.number()).min(1).max(64)
    const edit = z.strictObject({ delta: vector, scale: vector.optional() })
    return createCodeTool({
      executor,
      tools: [{ name: "latent", tools: {
        inspect: remote("inspect", "Get the goal, shape, budgets and mean target minus source latent direction on dev.",
          z.strictObject({}), z.object({
            state: z.string(), goal: z.string(), shape: z.array(position), dim: position,
            devSize: position, radius: z.number(), minGain: z.number(), direction: vector, spreadRatio: z.number().nullable(),
          })),
        encode: remote("encode", "Read a dev posterior mean and log variance. Set target to true for its paired target.",
          z.strictObject({ index: position, target: z.boolean().optional() }), z.object({ z: vector, logVariance: vector })),
        decode: remote("decode", "Decode a vector. Supply a dev index to anchor the change to the original state.",
          z.strictObject({ z: vector, index: position.optional(), ...page }),
          z.object({ values: z.array(z.number()), total: position, nextOffset: position.nullable() })),
        evaluate: remote("evaluate", "Measure a proposed edit across dev. Higher gain is better. scale defaults to ones.",
          edit, z.object({ before: z.number(), after: z.number(), gain: z.number(), maxShift: z.number(), eligible: z.boolean() })),
      } }],
      description: [
        "Write an async JavaScript arrow function. Read await latent.inspect({}) and edit z as scale * z + delta.",
        "Return {delta} or {delta, scale} with one finite number per axis. The host validates the result.",
        "Only the development split is accessible. No imports, external requests or filesystem access.",
        "{{types}}",
      ].join("\n"),
    })
  }

  const bare = env.PROFILE === "checkpoint"
  const scores = env.PROFILE === "digits"
    ? metrics.extend({ eights: z.number(), correctEights: z.number(), otherChanges: z.number() })
    : metrics.extend({ regressions: z.number() })
  const tools: Record<string, ToolDescriptor> = {
    inspect: remote("inspect", "List tensor names, shapes and dtypes, 50 per page by default. Follow nextOffset.",
      z.strictObject({ ...page, prefix: z.string().optional() }),
      z.object({
        kind: z.string(), tensors: z.record(z.string(), z.array(z.number())),
        dtypes: z.record(z.string(), z.string()), totalTensors: z.number(), nextOffset: z.number().nullable(),
        ...(!bare && {
          dev: scores, inputWidth: z.number(), classes: z.number(),
          layers: z.array(z.object({ weight: z.string(), bias: z.string().nullable(), activation: z.string() })),
        }),
        ...(env.PROFILE === "classification" && {
          devMistakes: z.array(z.object({ label: position, prediction: position })),
        }),
      })),
    read: remote("read", "Read original values by tensor name. index selects a prefix or a scalar. offset or limit returns a flat page of up to 4096 values.",
      z.strictObject({ tensor, index: z.array(position).optional(), offset: position.optional(),
        limit: z.int().min(1).max(4096).optional() }), z.unknown()),
    forward: remote("forward", bare
      ? "Run a linear layer. Select a matrix using tensor and optionally a bias vector by name."
      : "Run the configured network on a batch of input vectors, optionally with a candidate patch.",
      z.strictObject({ inputs: z.array(input).min(1).max(100), patch: patch.optional(),
        ...(bare ? { tensor: tensor.optional(), bias: tensor.optional() } : {}) }),
      z.object({ logits: z.array(z.array(z.number())), predictions: z.array(position) })),
    patch: remote("patch", "Prepare one scalar edit. Use the full zero-based index and absolute value. The original stays unchanged.",
      patch, patch),
    evaluate: remote("evaluate", bare
      ? "Validate the edit against the checkpoint. No task accuracy is available."
      : "Evaluate development examples. The host independently checks the submitted patch.",
      z.strictObject({ patch: patch.optional() }),
      (bare ? z.object({}) : scores).extend({ kind: z.string(), diff: patch.nullable(), eligible: z.boolean() })),
  }
  if (!bare) {
    tools.examples = remote("examples", "Read labeled development inputs and original predictions.",
      z.strictObject({ ...page, label: position.optional(), ...(env.PROFILE === "digits" ? { digit: position.optional() } : {}) }),
      z.array(z.object({ input, label: position, prediction: position })))
  }
  return createCodeTool({
    tools: [{ name: "weights", tools }],
    executor,
    description: [
      "Execute a JavaScript async arrow function. Example: async () => await weights.inspect({})",
      "Each run starts from the same original. Return {patch} to submit one edit for independent validation.",
      "Use return values for observations. No TypeScript, imports, external requests or filesystem access.",
      "{{types}}",
    ].join("\n"),
  })
}

export default {
  async fetch(request: Request, env: Env) {
    if (request.headers.get("authorization") !== env.TOKEN) return new Response(null, { status: 403 })
    const tool = codeTool(env)
    if (request.method === "GET") return new Response(typeof tool.description === "function" ? tool.description({ context: {} }) : tool.description)
    try {
      const code = z.string().min(1).max(16_384).parse(await request.text())
      const output = await tool.execute!({ code }, { toolCallId: "local", messages: [], context: {} })
      return Response.json(truncateResult(output, { maxChars: 16_384 }))
    } catch (error) {
      return Response.json({ error: String(error).slice(0, 2000) })
    }
  },
}
