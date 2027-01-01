# Paired intervention studies

Use `heavily study` to test a question across independent evaluation panels or model seeds. Each unit evaluates its own baseline, every intervention in a seeded order, then the restored baseline. The scorer sees the same random seed for every arm. A run only publishes an aggregate after all units finish.

## A complete local example

From any working directory after installation, create a fresh synthetic classifier and freeze the experiment before looking at scores.

```sh
data="${XDG_DATA_HOME:-$HOME/.local/share}/heavily"
ex="$data/app/examples"
"$data/venv/bin/python" -I -B "$ex/make_classifier.py" study-model
heavily study "$ex/study.json" --base study-model/network.safetensors \
  --scorer "$ex/study_scorer.py" --prepare
```

Replace `RUN` with the printed study ID. This example deliberately pauses after three units and continues with two CPU workers.

```sh
heavily study "$ex/study.json" --base study-model/network.safetensors \
  --scorer "$ex/study_scorer.py" --resume RUN --devices cpu,cpu --max-units 3
heavily study status RUN
heavily study "$ex/study.json" --base study-model/network.safetensors \
  --scorer "$ex/study_scorer.py" --resume RUN --devices cpu,cpu
heavily study verify RUN --inputs
```

Omit `--prepare`, `--resume` and `--max-units` to run the entire study in one command. Pass the same `--output DIR` to all commands for a custom runs directory. You can also address a run by its directory. `heavily runs` includes unfinished studies.

## Specify the question

The [example plan](examples/study.json) tests a repair, a control, a joint change, a block and two rank-one projections. Each candidate is a named list of ordered edits. For a data-dependent design, omit `candidates` and supply `--program candidates.js`. The Code Mode program returns the list. See the [LaBSE program](examples/labse.js). With a checkpoint per seed, discovery uses the first file. All other files must support the same resolved targets. The program cannot select a scorer or run arbitrary host code.

```json
{
  "name": "Head sensitivity",
  "metric": "margin",
  "direction": "max",
  "unit": "panel",
  "seeds": [0,1,2,3,4,5,6,7,8,9,10,11],
  "analysisSeed": 53,
  "minEffect": 0.001,
  "guardrails": {"top1": {"direction":"max", "maxDrop":0.05}},
  "candidates": [
    {"id":"h0","edits":[{"op":"zero","tensor":"out.weight","head":{"axis":1,"count":12,"index":0}}]},
    {"id":"h1","edits":[{"op":"zero","tensor":"out.weight","head":{"axis":1,"count":12,"index":1}}]}
  ],
  "contrasts": {"h0_vs_h1":{"h0":1,"h1":-1}}
}
```

Declare the primary metric, direction (`max` or `min`), independent unit and unique integer seeds before scoring. A seed identifies a paired unit. Choose units that reflect the population of interest.

- **Panel** requires a disjoint set of stable item IDs for every seed. Each candidate must score exactly the same items as that seed's baseline. The host takes the mean of item values within each panel. Use group IDs if multiple translations or contexts share a source. Items are retained for error analysis.
- **Seed** accepts a scalar primary metric from the scorer. For independently trained models, use a quoted template such as `--base 'checkpoints/{seed}/model.safetensors'`. For a single checkpoint this measures run-to-run variability under the scorer's randomness. Repeating a deterministic evaluation on the same data provides no independent evidence.

Reserve an untouched confirmation dataset after exploratory search. Freeze the final contrasts, thresholds and independent units with `--prepare` and point `--data` to the confirmation set. The engine checks item identity within a study. Researchers remain responsible for avoiding overlap across studies, training sets and correlated groups.

## Edit weight space

Each edit selects a `tensor`, or uses a `prefix` ending in a period or slash to select a whole layer's editable parameters. The manifest records expanded names, dtypes and shapes. F16, BF16, F32 and F64 are editable. Unselected buffers remain intact.

| Selection | Meaning |
| --- | --- |
| No selector | Entire tensor |
| `"index":[0,11]` | A scalar at a full zero-based index |
| `"slice":{"axis":1,"start":128,"stop":256}` | Half-open slice along a stored axis |
| `"head":{"axis":1,"count":12,"index":3}` | One of 12 equal contiguous blocks along axis 1 |

Heads have explicit storage layouts. Check the model implementation before labeling a block as a head. For fused or interleaved layouts compose the necessary slices. To suppress a standard attention head's contribution, zero its columns in the output projection. Scaling all weights under a layer prefix changes its parameters and leaves its computation and residual paths in place.

| Operation | Arguments and semantics |
| --- | --- |
| `zero` | Set the selection to zero |
| `set` | Set a scalar `index` to an absolute `value` |
| `scale` | Multiply by `factor` |
| `project_out` | Supply `axis` and a full-row-rank `basis`. QR forms an orthonormal basis Q from the transposed rows. Along the chosen axis the operation subtracts (xQ)Qᵀ. |
| `project_out` control | Supply `axis`, `randomRank` and `seed` to draw a fixed Gaussian subspace. Matching rank does not guarantee equal perturbation energy. Inspect the recorded L2 changes. |
| `low_rank` | For a matrix, add `factor` times the product of `left` and `right` |
| `replace` | Use `from` to take a matching tensor from a donor checkpoint |

Pass `--aux FILE` for donor tensors and named matrices. A basis or factor can be either an inline numeric matrix or a tensor name from that file. Axes for projections refer to the selected shape. Edits compose in the listed order, including overlaps. The runtime saves selected slices in memory, applies the changes, records per-operation counts and norms, then restores in reverse order even on exceptions. Size GPU memory for the model, active slices, work buffers and forward pass. No edited checkpoint is created. Single scalar edits for deployment still use `batch` and `export`.

## Connect a model

`--scorer FILE.py` is an explicitly trusted local Python module with access to the machine. Review it before execution. It runs in a separate process per device. Existing `batch --evaluator` programs continue to use their JSON-lines interface. Study scorers expose these Python functions.

- `score(model, seed)` returns a dictionary with finite numeric `metrics`. In panel mode also return `items`, a mapping of stable string IDs to primary scores. In seed mode include the primary score in `metrics`. Keep the same metric names in every arm. Never mutate weights or leak cached predictions across arms.
- Without a loader, `model[name]` lazily maps the named tensor onto the worker device. See [the synthetic scorer](examples/study_scorer.py).
- For a live model define `load(checkpoint, data, device)` and `parameters(model)`. The loader receives a lazy checkpoint with `shapes`, `dtypes` and `tensor(name)`, an optional dataset Path and a torch device. It may return a context manager. The second function maps the original names to the actual parameters used in inference. Heavily verifies the targeted tensors against the input. Clear any caches derived from modified weights. See the [LaBSE scorer](examples/labse.py).

The worker resets Python, NumPy and PyTorch seeds before each arm and enables deterministic PyTorch algorithms. It verifies the restored baseline on each unit. External libraries, custom kernels and scorer-owned random generators remain the scorer's responsibility.

## Scale and recover

`--base` accepts a single safetensors file or a local `.safetensors.index.json`. Its weight map must match all shard keys exactly. Shards must be regular sibling files. `heavily inspect` also supports indexes. Checkpoint data is memory mapped. Hash verification streams the original files at the boundaries of the study.

Set `HEAVILY_EVALUATOR_PYTHON` to a CUDA-capable Python with PyTorch and NumPy. Then use `--devices cuda:0,cuda:1` to run separate paired units on separate visible GPUs. Within the worker, its GPU is `cuda:0`. GPU indices respect an existing `CUDA_VISIBLE_DEVICES` list. Each worker reuses its model for all assigned seeds sharing a checkpoint. Use matching GPU models and runtime versions. Parallelism is across units on one host. Each active model working set must fit one device. For CPU use `--devices cpu,cpu`. The default timeout is 1,800 seconds per unit, configurable with `--timeout`.

Every completed unit is written atomically. Interruptions leave the last incomplete unit for rerun. The run lock prevents simultaneous resumes. Use `--track FILE` repeatedly to fingerprint additional datasets, native libraries, tokenizer files or imported code. Resume uses the same plan, paths, hashes, engine and interpreter. A new or changed scorer needs a new run. There is no automatic discovery of transitive dependencies.

| Artifact | Purpose |
| --- | --- |
| `manifest.json` | Frozen input hashes, resolved interventions, versions and plan |
| `units/SEED.json` | Paired measurements, per-item values, randomized order, change magnitudes, hardware and timing |
| `effects.csv` | Raw candidate minus baseline for every metric and seed |
| `report.json` | Per-contrast gains, uncertainty, corrected tests, guardrail failures and record digests |
| `report.html` | Offline interactive chart, per-unit details, regressions and score tables |

`heavily study verify RUN` checks local records and recomputes the reports without executing the scorer. `--inputs` also checks source files. Independent replication requires a new run with the same inputs. Checksums detect accidental changes. They do not authenticate the author. Keep confidential data out of IDs and plans before sharing reports.

## Statistical interpretation

Each unit has equal weight. Baseline contrasts are automatic. A custom contrast is a named zero-sum combination of candidates and `base`. For example, the interaction of A and B is `{"both":1,"A":-1,"B":-1,"base":1}`. The sign reverses for minimization. A positive gain always favors the positive arm in the specified direction.

- The interval is a marginal 95% [paired percentile bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) over whole units with 20,000 draws. Intervals for small samples or degenerate effects can be unstable.
- The two-sided [paired sign-flip test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) assumes independent units and sign symmetry under the null. Up to 16 nonzero differences use exact enumeration. Above that the engine uses 20,000 seeded draws and a plus-one correction.
- [Holm adjustment](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) covers the whole family of baseline and custom contrasts in one plan. The default analysis seed is 42. A directional label requires at least six units, adjusted p below 0.05 and the entire marginal interval beyond the specified `minEffect` (default zero). These labels are screening rules. They are not simultaneous confidence bounds.
- A guardrail checks each constituent arm against its own baseline on each unit. Any drop larger than `maxDrop` blocks a positive label. Review the raw scores even for blocked contrasts. An inconclusive contrast does not establish equivalence.

A controlled weight intervention estimates how that computation responds to the specified change. Inferring a unique mechanism, generalization to new domains or production readiness requires further controls and independent evaluation.

## LaBSE retrieval

This optional example needs a local LaBSE checkpoint, its dense projection, a compatible tokenizer and a JSONL file of translation pairs. It uses 12 disjoint panels of 16 translation groups on one model. The measurements apply to the selected panels and model.

Use one object per line. The `group` field must start with `tatoeba/`, `original` names the source language, and `texts` maps exactly two language codes to sentences. A row has this form.

```json
{"group":"tatoeba/1","original":"en","texts":{"en":"The cup is on the table.","fr":"La tasse est sur la table."}}
```

The [local scorer](examples/labse.py) selects the first 192 eligible distinct development groups in source order, sorts them by group hash and creates 12 fixed retrieval panels. It scores a positive pair's cosine similarity minus the highest cosine similarity to another target in the same panel. Each query faces 15 distractors. These scores describe this retrieval panel design. They are separate from generated translation quality.

The [Code Mode program](examples/labse.js) selects contiguous output-projection columns in the final attention layer to suppress head 0, head 1, both, or all heads. The interaction compares the joint effect with the sum of the individual effects. The base stays memory mapped, with selected vocabulary rows transferred to the evaluation device. Use a Python environment with the `tokenizers` package to prepare IDs once. Each sentence must have between 5 and 48 tokens including special tokens.

```sh
ex="${XDG_DATA_HOME:-$HOME/.local/share}/heavily/app/examples"
weights=/path/to/labse
corpus=/path/to/dev.jsonl
python3 "$ex/labse.py" --corpus "$corpus" --tokenizer "$weights/labse-tokenizer.json" pairs.json
heavily study "$ex/labse.json" --program "$ex/labse.js" \
  --base "$weights/labse-model.safetensors" --scorer "$ex/labse.py" \
  --data pairs.json --devices cpu --track "$weights/labse-2_Dense-model.safetensors" \
  --track "$weights/labse-tokenizer.json" --track "$corpus"
```

For GPU evaluation, use a CUDA-enabled PyTorch installation and replace `--devices cpu` with `--devices cuda:0`. Keep the projection and checkpoint in the same directory.
