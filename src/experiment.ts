import { randomInt } from "node:crypto"
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { isDeepStrictEqual } from "node:util"
import { runs, startRuntime, type Profile } from "./runtime.ts"
import { startSandbox, type CodeOutput } from "./sandbox.ts"
import { digest, type Patch } from "./evaluator.ts"
import { checkInputs, checksum, compare, verifyCompact, type Scoring } from "./comparison.ts"

type Metrics = {
  total: number, correct: number, regressions?: number,
  eights?: number, correctEights?: number, otherChanges?: number
}
type Evaluation = { kind: Profile, diff: Patch, eligible: boolean } & Partial<Metrics>
type Verdict =
  | { passed: boolean, diff: Patch, dev: Metrics, before: Metrics, after: Metrics }
  | { passed?: never, kind: "checkpoint", saved: true, diff: Patch }
type Description = {
  kind: Profile, tensors: Record<string, number[]>, dtypes: Record<string, string>,
  totalTensors: number, nextOffset: number | null, dev?: Metrics
  devMistakes?: { label: number, prediction: number }[]
}
export type Reply = CodeOutput & { verification?: Evaluation }
export type Workbench = {
  baseline: Description
  description: string
  execute(code: string): Promise<Reply>
  submitted(): boolean
}
export type Options = Scoring & {
  mode: string, seed?: number, source?: string, evaluation?: string, output?: string,
  patchOnly?: boolean,
  model?: string, prompt?: string, protocol?: "guided-js" | "tool-calling"
}

export async function inspectCheckpoint(source: string) {
  const runtime = startRuntime({ kind: "checkpoint", source })
  try {
    return await runtime.call("inspect", { limit: null }) as Description
  } finally {
    runtime.close()
  }
}

function checkSeed(seed: number) {
  if (!Number.isSafeInteger(seed) || seed < 0 || seed >= 0x80000000) throw Error("Invalid seed")
}

export function profileFor(options: Options): Profile {
  if (options.evaluator && options.evaluation) throw Error("Choose either --eval or --evaluator")
  if ((options.evaluator || options.patchOnly) && (!options.source || options.mode === "demo")) {
    throw Error("--patch-only and --evaluator require --base and a non-demo command")
  }
  if (options.evaluation) {
    if (!options.source || options.mode === "demo") throw Error("--eval requires --base and a non-demo command")
    return "classification"
  }
  return options.source && options.mode !== "demo" ? "checkpoint" : "digits"
}

export function saved(verdict: Verdict | null) {
  return verdict?.passed === true || (verdict && "saved" in verdict && verdict.saved === true)
}

export async function experiment(options: Options, solve: (bench: Workbench) => Promise<void>) {
  const seed = options.seed ?? randomInt(0x80000000)
  checkSeed(seed)
  const kind = profileFor(options)
  const compact = !!(options.patchOnly || options.evaluator)
  const output = options.output ?? runs
  await mkdir(output, { recursive: true, mode: 0o700 })
  const directory = await mkdtemp(join(output, options.mode + "-"))
  const runtime = startRuntime({ directory: compact ? undefined : directory, seed, kind, source: options.source, evaluation: options.evaluation })
  const trace: { code: string, reply: Reply }[] = []
  let sandbox: Awaited<ReturnType<typeof startSandbox>> | undefined
  let submission: Patch | undefined
  let initialized = false
  try {
    const baseline = await runtime.call("inspect", {}) as Description
    const baseHash = await digest(compact ? options.source! : join(directory, "base.safetensors"))
    const evaluationHash = options.evaluation ? await digest(compact ? options.evaluation : join(directory, "evaluation.json")) : undefined
    const context = { version: compact ? 3 : 2, ...options, seed, baseHash, evaluationHash, baseline, trace,
      storage: compact ? "patch" : undefined }
    const worker = await startSandbox(runtime, kind)
    sandbox = worker
    const bench: Workbench = {
      baseline,
      description: await worker.description(),
      submitted: () => !!submission,
      async execute(code) {
        if (submission) return { error: "A candidate is already submitted." }
        const reply: Reply = await worker.execute(code)
        const result = reply.result
        // Never accept a sandbox's self-reported diff, score or eligibility.
        if (result && typeof result === "object" && "patch" in result) {
          try {
            const checked = await runtime.call("evaluate", { patch: result.patch }) as Evaluation
            reply.verification = checked
            if (checked.eligible) submission ??= checked.diff
          } catch (error) {
            reply.error = String(error)
          }
        }
        trace.push({ code, reply })
        return reply
      },
    }
    initialized = true
    let comparison
    try {
      await solve(bench)
      if (compact) {
        const inputs = { source: options.source!, seed, baseHash, evaluation: options.evaluation, evaluationHash }
        if (submission) comparison = await compare(runtime, inputs, [{ id: "edit", ...submission }], options)
        await checkInputs(inputs)
      }
    } catch (error) {
      // Do not persist provider exceptions, which may contain request headers.
      const interrupted = { ...context, verdict: null, interrupted: true }
      await writeFile(join(directory, "report.json"), JSON.stringify(interrupted, null, 2) + "\n")
      throw Error(String(error) + "\nInterrupted run saved to " + directory)
    }
    const verdict = submission ? await runtime.call("finish", submission) as Verdict : null
    const editedHash = saved(verdict) && !compact ? await digest(join(directory, "edited.safetensors")) : null
    const report = { ...context, editedHash, verdict, comparison, comparisonHash: comparison && checksum(comparison) }
    await writeFile(join(directory, "report.json"), JSON.stringify(report, null, 2) + "\n")
    return { directory, report }
  } finally {
    runtime.close()
    await sandbox?.close()
    // A failed load can leave a full checkpoint copy without a usable run.
    if (!initialized) await rm(directory, { recursive: true, force: true })
  }
}

export async function replay(directory: string, options: { source?: string, evaluator?: string } = {}) {
  const report = JSON.parse(await readFile(join(directory, "report.json"), "utf8"))
  if (report.version === 3) {
    const scored = await verifyCompact(report, options)
    const checks = scored ? (report.comparison.metric ? " Recorded scores match." : "")
      : " External scores were not rerun. Supply --evaluator to verify them."
    return "Original hash and recorded edits match." + checks + "\n" + directory
  }
  if (options.source || options.evaluator) throw Error("Snapshot runs use their saved files")
  if (![1, 2].includes(report.version) || !saved(report.verdict)) throw Error("No successful patch to replay")
  const kind: Profile = report.version === 1 ? "digits" : report.baseline.kind
  const source = join(directory, "base.safetensors")
  if (await digest(source) !== report.baseHash) throw Error("Base checkpoint has changed")
  const evaluation = kind === "classification" ? join(directory, "evaluation.json") : undefined
  if (evaluation && await digest(evaluation) !== report.evaluationHash) throw Error("Evaluation data has changed")
  checkSeed(report.seed)
  // Replay only the saved diff and local snapshots, never the program or external paths.
  const output = await mkdtemp(join(directory, "replay-"))
  const runtime = startRuntime({ directory: output, seed: report.seed, source, evaluation, kind })
  try {
    const verdict = await runtime.call("finish", report.verdict.diff)
    if (!isDeepStrictEqual(verdict, report.verdict) ||
        await digest(join(output, "edited.safetensors")) !== report.editedHash) {
      throw Error("Replayed metrics or checkpoint differ")
    }
    return output
  } finally {
    runtime.close()
  }
}
