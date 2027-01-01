import { createHash, randomInt } from "node:crypto"
import { link, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { dirname, join } from "node:path"
import { isDeepStrictEqual } from "node:util"
import { z } from "zod"
import { digest, externalScores, type Candidate, type Patch, type Scores } from "./evaluator.ts"
import { runs, startRuntime, type Profile } from "./runtime.ts"
import { startSandbox } from "./sandbox.ts"

export type Scoring = { evaluator?: string, metric?: string, minimize?: boolean }
type Runtime = ReturnType<typeof startRuntime>
type Inputs = { source: string, baseHash: string, seed: number, evaluation?: string, evaluationHash?: string }
type Row = Candidate & { metrics?: Scores, delta?: number, eligible?: boolean }
export type Comparison = {
  candidates: Row[], base?: Scores, metric?: string, minimize?: boolean,
  evaluatorHash?: string, ranking?: string[]
}

const candidateSchema = z.strictObject({
  id: z.string().regex(/^[A-Za-z0-9][\w.-]{0,79}$/).optional(),
  tensor: z.string().min(1), index: z.array(z.int().nonnegative()),
  value: z.number(), before: z.number().optional(),
})

function edits(data: unknown) {
  const rows = z.array(candidateSchema).min(1).parse(data)
  const ids = new Set(["base"])
  return rows.map(({ id = String(ids.size), ...patch }) => {
    if (ids.has(id)) throw Error("Duplicate or reserved candidate id " + id)
    ids.add(id)
    return { id, patch }
  })
}

export async function checkInputs(ctx: Inputs) {
  if (await digest(ctx.source) !== ctx.baseHash) throw Error("Base checkpoint has changed")
  if (ctx.evaluation && await digest(ctx.evaluation) !== ctx.evaluationHash) throw Error("Evaluation data has changed")
}

export function checksum(comparison: Comparison) {
  return createHash("sha256").update(JSON.stringify(comparison)).digest("hex")
}

// Validation and scoring always start at the same base. Never use scores supplied by the program.
export async function compare(runtime: Runtime, inputs: Inputs, data: unknown, options: Scoring): Promise<Comparison> {
  const candidates: Row[] = []
  for (const { id, patch } of edits(data)) {
    try {
      const diff = await runtime.call("patch", patch) as Patch
      candidates.push({ id, diff })
    } catch (error) {
      throw Error(`Invalid candidate ${id}. ${error}`)
    }
  }
  if (!options.evaluator && !inputs.evaluation) return { candidates }
  const metric = options.metric ?? (inputs.evaluation ? "correct" : "score")
  const minimize = options.minimize ?? false
  let scores: Scores[], evaluatorHash: string | undefined
  if (options.evaluator) {
    evaluatorHash = await digest(options.evaluator)
    scores = await externalScores(options.evaluator, inputs, candidates, metric)
    if (await digest(options.evaluator) !== evaluatorHash) throw Error("Evaluator changed during the run")
  } else {
    scores = []
    for (const row of [null, ...candidates]) {
      const score = await runtime.call("evaluate", row ? { patch: row.diff } : {}) as
        { correct: number, total: number, regressions: number, eligible: boolean }
      if (row) row.eligible = score.eligible
      scores.push({ correct: score.correct, total: score.total, regressions: score.regressions })
    }
  }
  const base = scores[0]
  for (const [i, row] of candidates.entries()) {
    row.metrics = scores[i + 1]
    row.delta = row.metrics[metric] - base[metric]
    if (!Number.isFinite(row.delta)) throw Error("Invalid metric delta for " + metric)
  }
  const ranking = [...candidates].sort((a, b) => (a.delta! - b.delta!) * (minimize ? 1 : -1)).map(row => row.id)
  return { candidates, metric, minimize, base, ranking, ...(evaluatorHash && { evaluatorHash }) }
}

export async function batch(file: string, options: Scoring & {
  source: string, seed?: number, output?: string, evaluation?: string,
}) {
  const { source, evaluation, seed = randomInt(0x80000000), output = runs } = options
  const kind = evaluation ? "classification" : "checkpoint"
  const content = await readFile(file, "utf8")
  const inputs: Inputs = { source, seed, baseHash: await digest(source), evaluation,
    evaluationHash: evaluation ? await digest(evaluation) : undefined }
  const runtime = startRuntime({ kind, source, evaluation })
  try {
    const baseline = await runtime.call("inspect", {})
    let data: unknown, code: string | undefined
    if (file.endsWith(".js")) {
      code = content
      const sandbox = await startSandbox(runtime, kind)
      try {
        const reply = await sandbox.execute(code)
        if (reply.error) throw Error(reply.error)
        data = reply.result
      } finally {
        await sandbox.close()
      }
    } else data = JSON.parse(content)
    const comparison = await compare(runtime, inputs, data, options)
    await checkInputs(inputs)
    const report = { version: 3, mode: "batch", storage: "patch", ...inputs, baseline, code,
      comparison, comparisonHash: checksum(comparison) }
    await mkdir(output, { recursive: true, mode: 0o700 })
    const directory = await mkdtemp(join(output, "batch-"))
    await writeFile(join(directory, "report.json"), JSON.stringify(report, null, 2) + "\n")
    return { report, directory }
  } finally {
    runtime.close()
  }
}

type Compact = Inputs & {
  version: number, mode: string, storage: string, baseline: { kind: Profile },
  comparison: Comparison, comparisonHash: string, verdict?: unknown
}

export async function verifyCompact(record: Compact, options: {
  source?: string, evaluator?: string, destination?: string, id?: string,
}) {
  const { comparison, baseline, evaluation, seed } = record
  if (record.version !== 3 || record.storage !== "patch" || !comparison?.candidates?.length ||
      checksum(comparison) !== record.comparisonHash) throw Error("Missing or altered comparison")
  const source = options.source ?? record.source
  const kind = evaluation ? "classification" : "checkpoint"
  if (kind !== baseline.kind || Boolean(evaluation) !== Boolean(record.evaluationHash)) throw Error("Invalid evaluation settings")
  const inputs = { source, seed, evaluation, evaluationHash: record.evaluationHash, baseHash: record.baseHash }
  await checkInputs(inputs)
  if (options.evaluator && await digest(options.evaluator) !== comparison.evaluatorHash) {
    throw Error("Evaluator does not match the recorded program")
  }
  const target = options.destination
  const staging = target ? await mkdtemp(join(dirname(target), ".heavily-")) : undefined
  const exportTo = staging && join(staging, "edited.safetensors")
  try {
    const runtime = startRuntime({ source, kind, evaluation, seed, exportTo })
    try {
      const candidates = comparison.candidates
      const scored = !comparison.evaluatorHash || !!options.evaluator
      const checked = await compare(runtime, inputs, candidates.map(({ id, diff }) => ({ id, ...diff })),
        { evaluator: options.evaluator, metric: comparison.metric, minimize: comparison.minimize })
      const expected = scored ? comparison : { candidates: candidates.map(({ id, diff }) => ({ id, diff })) }
      if (!isDeepStrictEqual(checked, expected)) throw Error("Replayed patches or scores differ")
      if (target || record.mode !== "batch") {
        const selected = options.id ? candidates.find(c => c.id === options.id)
          : candidates.length === 1 ? candidates[0] : undefined
        if (!selected) throw Error("Specify a valid candidate ID for export")
        const verdict = await runtime.call("finish", selected.diff) as { passed?: boolean }
        if (record.mode !== "batch" && !isDeepStrictEqual(record.verdict, verdict)) throw Error("Replayed verdict differs")
        if (verdict.passed === false) throw Error("Classifier validation failed. No checkpoint exported.")
      }
      await checkInputs(inputs)
      // A hard link publishes our new file atomically without replacing an existing path.
      if (target && exportTo) await link(exportTo, target)
      return scored
    } finally {
      runtime.close()
    }
  } finally {
    if (staging) await rm(staging, { recursive: true, force: true })
  }
}
