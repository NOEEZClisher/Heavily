import { existsSync } from "node:fs"
import { readFile, readdir, stat } from "node:fs/promises"
import { join, resolve } from "node:path"
import { createInterface } from "node:readline"
import { parseArgs } from "node:util"
import { configuredModel, runAgent, runLocalAgent, task } from "./agent.ts"
import { experiment, inspectCheckpoint, profileFor, replay, saved, type Workbench } from "./experiment.ts"
import { root, runs } from "./runtime.ts"
import { batch, verifyCompact, type Comparison } from "./comparison.ts"
import { study } from "./study.ts"
import { latent } from "./latent.ts"
import pkg from "../package.json" with { type: "json" }

const help = `Heavily ${pkg.version}  ·  Weight-Space and Latent Space Programming

heavily <command> [options]
  inspect FILE     List tensors in a checkpoint or local safetensors index
  local [request]  Ask the local Qwen model to write a weight program
  agent [request]  Ask the configured API model to write a weight program
  session          Enter JavaScript interactively
  run FILE         Run a JavaScript program in Code Mode
  batch FILE       Compare independent edits from JSON or a Code Mode .js array
  latent COMMAND   Program VAE latents for weights, activations or inputs (latent --help)
  study PLAN       Run paired experiments on one or more devices (study --help)
  study verify RUN Recompute a study report from saved units
  study status RUN Show completed paired units
  export RUN [ID] FILE
                   Write one recorded patch to a new safetensors file
  demo             Repair the built-in seven-segment classifier
  runs             Show recent runs and their location
  replay ID        Reproduce an edit by run ID or directory

Options
  --base FILE      Open a single safetensors checkpoint
  --eval FILE      Score a classifier using a JSON network and labeled splits
  --evaluator FILE Run a trusted local Python script or executable for scores
  --metric NAME    Rank by this external metric (default score)
  --minimize       Prefer lower values of the external metric
  --patch-only     Record the change and original hash without checkpoint copies
  --seed N         Reproduce the digit fixture and evaluation inputs
  --output DIR     Set the parent directory for runs
  -h, --help       Show this help
  -v, --version    Print the installed version

Without --base, programs use the digit fixture. Batch and external evaluation
keep patches only. Keep your original file for replay and export.
Default runs directory  ${runs}`

function showComparison(result: Comparison) {
  const { metric, base, ranking, candidates } = result
  const byID = new Map(candidates.map(row => [row.id, row]))
  if (metric && base) {
    console.log(`Baseline  ${JSON.stringify(base)}  ·  ${result.minimize ? "minimize" : "maximize"} ${metric}`)
  } else console.log("Structure verified. Model behavior was not evaluated.")
  for (const id of ranking ?? byID.keys()) {
    const { diff, metrics, delta, eligible } = byID.get(id)!
    const score = delta === undefined ? "" : `  Δ ${delta > 0 ? "+" : ""}${Number(delta.toPrecision(8))}  ${JSON.stringify(metrics)}`
    console.log(`  ${id}  ${diff.tensor}[${diff.index.join(", ")}]  ${diff.before} → ${diff.value}${score}${eligible === false ? "  rejected on dev" : ""}`)
  }
  if (metric && !candidates.some(row => (result.minimize ? row.delta! < 0 : row.delta! > 0))) {
    console.log(`No candidate improved ${metric} over the original.`)
  }
}

async function listRuns(directory: string) {
  console.log(directory)
  const entries = existsSync(directory) ? await readdir(directory, { withFileTypes: true }) : []
  const history = []
  for (const entry of entries) {
    if (!entry.isDirectory()) continue
    const report = join(directory, entry.name, "report.json")
    const pending = entry.name.startsWith("study-") && !existsSync(report)
    const file = pending ? join(directory, entry.name, "manifest.json") : report
    if (!existsSync(file)) continue
    history.push({ name: entry.name, file, pending, time: (await stat(file)).mtimeMs })
  }
  if (!history.length) return console.log("No runs yet.")
  for (const run of history.sort((a, b) => b.time - a.time).slice(0, 10)) {
    const { verdict, interrupted, model, mode, comparison, name, data, command } = JSON.parse(await readFile(run.file, "utf8"))
    if (run.pending) {
      const units = await readdir(join(directory, run.name, "units"))
      const progress = units.filter(file => file.endsWith(".json")).length
      console.log([new Date(run.time).toISOString(), run.name, `${progress}/${data.plan.seeds.length} units`, data.plan.name].join("  "))
      continue
    }
    const status = mode === "study" ? "complete" : mode === "latent" && command === "train" ? "trained"
      : mode === "batch" ? `${comparison.candidates.length} patches (${comparison.metric ?? "unscored"})`
      : verdict?.passed ? "passed" : comparison && verdict?.saved ? (comparison.metric ? "scored patch" : "patch (unscored)")
      : verdict?.saved ? "saved (unscored)"
      : interrupted ? "interrupted" : verdict ? "failed" : "no edit"
    console.log([new Date(run.time).toISOString(), run.name, status, name ?? model ?? mode].join("  "))
  }
}

async function session(bench: Workbench, external: boolean) {
  const { kind, totalTensors } = bench.baseline
  const goal = {
    checkpoint: external ? "The external evaluator will score the original and your submission."
      : "Edits are saved after a structural check. No accuracy data was supplied.",
    classification: "Improve accuracy on both splits without breaking correct predictions.",
    digits: "Repair digit 8 with one weight change while preserving all other predictions.",
  }[kind]
  console.log([
    `Loaded ${totalTensors} ${totalTensors === 1 ? "tensor" : "tensors"}. ${goal}`,
    "Explore    async () => weights.inspect({})",
    "Submit     async () => { /* ... */ return { patch } }",
    "Type .help for available tools or .exit to quit.",
  ].join("\n"))
  const terminal = Boolean(process.stdin.isTTY && process.stdout.isTTY)
  const lines = createInterface({ input: process.stdin, output: process.stdout, terminal, prompt: "heavily> " })
  let showPrompt = terminal
  lines.once("close", () => { showPrompt = false })
  try {
    if (showPrompt) lines.prompt()
    for await (const line of lines) {
      if (line.trim() === ".exit") break
      if (line.trim() === ".help") console.log(bench.description)
      else if (line.trim()) console.log(JSON.stringify(await bench.execute(line), null, 2))
      if (bench.submitted()) break
      if (showPrompt) lines.prompt()
    }
  } finally {
    lines.close()
  }
}

async function main() {
  if (process.argv[2] === "latent") return latent(process.argv.slice(3))
  if (process.argv[2] === "study") return study(process.argv.slice(3))
  const { positionals: [mode, ...args], values } = parseArgs({
    allowPositionals: true,
    options: {
      seed: { type: "string" }, base: { type: "string" }, output: { type: "string" }, eval: { type: "string" },
      evaluator: { type: "string" }, metric: { type: "string" }, minimize: { type: "boolean" },
      "patch-only": { type: "boolean" },
      help: { type: "boolean", short: "h" }, version: { type: "boolean", short: "v" },
    },
  })
  if (values.version) return console.log("heavily " + pkg.version)
  if (!mode || values.help) return console.log(help)
  for (const key of ["base", "eval", "output", "evaluator"] as const) {
    if (values[key] === "") throw Error(`--${key} needs a path`)
  }
  const output = resolve(values.output ?? runs)
  if (mode !== "inspect" && values.base?.endsWith(".safetensors.index.json")) {
    throw Error("Use inspect or study with a sharded checkpoint")
  }
  const source = values.base && resolve(values.base)
  const evaluation = values.eval && resolve(values.eval)
  const evaluator = values.evaluator && resolve(values.evaluator)
  const patchOnly = values["patch-only"]
  const { metric, minimize } = values
  if ((metric !== undefined || minimize) && (!evaluator || mode === "replay")) {
    throw Error("--metric and --minimize require a new run with --evaluator")
  }
  if (metric === "") throw Error("--metric needs a name")
  if (["inspect", "runs", "export", "replay"].includes(mode) &&
      (evaluation || patchOnly || values.seed !== undefined || (mode !== "replay" && evaluator))) throw Error(help)
  const runPath = (id: string) => id.includes("/") || existsSync(id) ? resolve(id) : join(output, id)
  if (mode === "inspect") {
    const file = args[0] ?? values.base
    if (!file || args.length + Number(!!values.base) !== 1 || values.eval || values.seed) {
      throw Error("Usage  heavily inspect FILE")
    }
    return console.log(JSON.stringify(await inspectCheckpoint(resolve(file)), null, 2))
  }
  if (mode === "runs" && !args.length && !values.base && !values.seed && !values.eval) return listRuns(output)
  if (mode === "replay" && args.length === 1) {
    return console.log("Replay verified. " + await replay(runPath(args[0]), { source, evaluator }))
  }
  if (mode === "export" && (args.length === 2 || args.length === 3)) {
    const report = JSON.parse(await readFile(join(runPath(args[0]), "report.json"), "utf8"))
    const destination = resolve(args.at(-1)!)
    await verifyCompact(report, { source, destination, id: args.length === 3 ? args[1] : undefined })
    return console.log("Exported  " + destination)
  }
  if (!(mode === "agent" || (["run", "batch"].includes(mode) && args.length === 1) ||
        (["demo", "session"].includes(mode) && !args.length))) throw Error(help)
  if (values.seed !== undefined && !/^\d+$/.test(values.seed)) throw Error("Invalid seed")
  const seed = values.seed === undefined ? undefined : Number(values.seed)
  if (seed !== undefined && seed >= 0x80000000) throw Error("Invalid seed")
  const options = { mode, seed, source, evaluation, output, evaluator, metric, minimize, patchOnly }
  const kind = profileFor(options)
  if (mode === "batch") {
    if (!source) throw Error("Usage  heavily batch FILE --base CHECKPOINT")
    const { directory, report } = await batch(args[0], { ...options, source })
    showComparison(report.comparison)
    return console.log("Patches only  ·  " + directory)
  }
  const agent = mode === "agent" ? configuredModel() : undefined
  const guided = process.env.HEAVILY_DIRECT_JS === "1"
  const defaultTask = kind === "digits" ? task : kind === "classification"
    ? "Improve this classifier's accuracy without introducing regressions." : ""
  const prompt = agent ? args.join(" ").trim() || defaultTask : undefined
  if (agent && !prompt) throw Error("Describe the requested checkpoint edit, or use heavily inspect FILE.")
  const file = mode === "demo" ? join(root, "examples/repair.js") : mode === "run" ? args[0] : undefined
  const code = file ? await readFile(file, "utf8") : undefined

  console.log(`Heavily  ·  ${agent?.id ?? mode}  /  ${kind}  /  Code Mode  /  PyTorch CPU`)
  const { directory, report } = await experiment({
    ...options, model: agent?.id, prompt,
    protocol: agent ? (guided ? "guided-js" : "tool-calling") : undefined,
  }, async bench => {
    if (agent) {
      let step = 0
      const solve = guided ? runLocalAgent : runAgent
      await solve({
        ...bench,
        async execute(code) {
          const reply = await bench.execute(code)
          const score = reply.verification
          const status = reply.error ? "Program error" : !score ? "Observation returned"
            : score.kind === "checkpoint" ? "Edit checked"
            : `Dev correct ${score.correct}/${score.total} · ${score.eligible ? "eligible" : "rejected"}`
          console.log(`  #${++step}  ${status}`)
          return reply
        },
      }, agent.model, prompt!)
    } else if (code !== undefined) {
      const reply = await bench.execute(code)
      if (mode === "run" || reply.error) console.log(JSON.stringify(reply, null, 2))
    } else {
      await session(bench, !!evaluator)
    }
  })
  const { verdict, trace } = report
  if (verdict) {
    const { diff } = verdict
    if (report.comparison) showComparison(report.comparison)
    else console.log(`  ${diff.tensor}[${diff.index.join(", ")}]   ${diff.before} → ${diff.value}`)
    if ("saved" in verdict) {
      if (!report.comparison) console.log("Checkpoint saved. Structure verified. Model behavior was not evaluated.")
    } else {
      const { before, after } = verdict
      console.log(verdict.passed ? "Validation passed" : "Validation failed. No edited checkpoint saved.")
      console.log(`  Holdout correct    ${before.correct}/${before.total} → ${after.correct}/${after.total}`)
      if (kind === "digits") {
        console.log(`  Digit 8 correct    ${before.correctEights}/${before.eights} → ${after.correctEights}/${after.eights}`)
        console.log(`  Other predictions changed    ${after.otherChanges}`)
      } else {
        console.log(`  Regressions        ${after.regressions}`)
      }
    }
    if (report.comparison && saved(verdict)) console.log("Patch recorded. Use heavily export to write a full checkpoint.")
  } else {
    console.log("No edit submitted.")
  }
  console.log(`Programs  ${trace.length}  ·  ${directory}`)
  if (verdict ? !saved(verdict) : agent || mode === "demo" || trace.some(({ reply }) => reply.error || reply.verification)) {
    process.exitCode = 1
  }
}

main().catch(error => {
  console.error(error.message)
  process.exitCode = 1
})
