# Latent Space Programming

Heavily learns a variational autoencoder (VAE) from a family of numeric states. A JavaScript program edits their compressed coordinates. The CPU host decodes the result, measures progress toward paired targets and tests the same edit on unseen states.

## Run a first experiment

After [installing Heavily](README.md#install-or-update), try these from any directory.

```sh
heavily latent local --state weights
heavily latent demo --state activations --goal attenuate
heavily latent local --state inputs --goal decrease
heavily runs
```

Open the printed `report.html` locally. Pick a development pair to compare its source, edit and target. Switch on **Raw decoder output** to see the effect of reconstruction error. The table below the preview shows how each latent coordinate moved. The holdout numbers summarize all unseen pairs.

| State | Built-in experiment | Extra readout check | Your own states |
| --- | --- | --- | --- |
| `weights` | Change a slope in 4 × 12 linear maps | Output on 128 fixed probe vectors | Same-shaped weights, blocks or parameter deltas |
| `activations` | Change a feature in a 24-value tanh layer | Output through a frozen linear head | Aligned hidden states from one layer and position |
| `inputs` | Change the top stroke of 12 × 12 grayscale images | Four stroke intensities | Numeric images, features or embedded text |

The default state is `weights`. The synthetic fixtures have 768 training states, 48 development pairs and 96 holdout pairs. Choose `--goal increase` (default) or `--goal decrease` to move the first factor while preserving three others. Use `--goal attenuate` to reduce all four factors to 40% of their amplitude. A constant shift cannot generally do this. Each fixture uses its own VAE.

- `local` starts the installed Qwen server for this run. `agent` uses the same API model settings as [Heavily](README.md). Both generate JavaScript and can retry using development feedback, with a maximum of five turns. A free-text request guides the search. Specify the measurable goal with the fixture option or the target tensors.
- `demo` runs [the included program](examples/latent.js) without inference. It tests several translation lengths and fits one scale and offset per latent axis from up to ten pairs. It chooses an eligible edit with the largest development gain when one exists.
- `run FILE` executes your own program. `train` saves a VAE without requesting an edit. `replay RUN` checks a recorded run. `apply RUN` exports a passing edit on new states.

## Write a program

Save this as `edit.js` and run `heavily latent run edit.js --state activations`. Every program sees the original development states.

```js
async () => {
  const {direction, radius} = await latent.inspect({})
  const step = Math.min(1, 0.999 * radius / Math.max(1e-12, Math.hypot(...direction)))
  const delta = direction.map(x => x * step)
  const score = await latent.evaluate({delta})
  console.log(score.gain)
  return {delta}
}
```

The submitted transform is `z' = scale * z + delta`, component by component. Use finite arrays of length `dim`. Omitting `scale` gives all ones. For a pure rescaling, return `{scale, delta: scale.map(() => 0)}`. The same transform applies to every example, including the holdout and future exports. A return value without either field is an observation and creates no applicable edit.

| Call | Result |
| --- | --- |
| `await latent.inspect({})` | State, goal, shape, dimension, development count, radius, minimum gain and two development statistics. `direction` is the average target minus source code. `spreadRatio` compares the joint target and source standard deviations, or returns null for zero source spread. |
| `await latent.encode({index: 0})` | Posterior mean `z` and `logVariance` for a development source. Add `target: true` for its paired target. |
| `await latent.decode({z})` | Raw decoded values in flat order. Pass a development `index` to anchor the decoded change to the original. Page with `offset` and `limit` (up to 100). The response includes `values`, `total` and `nextOffset`. |
| `await latent.evaluate({delta, scale})` | Development MSE before and after, relative gain, max shift, eligibility and any fixture readout metrics. |

Code Mode permits 32 tool calls per program, with no direct filesystem or network access. The host checks every submitted edit again. Only the host can score holdout pairs, open files or export tensors. If you use an API model, the prompt, development summary and program feedback may go to that provider. Use `local` or `run` to keep them on this machine. Treat the resulting files as research data, since programs and observations can contain values from the development split.

## Edit an embedded sentence

This example uses a small fixed vocabulary and a seeded embedding table. The five-token states have shape `[5,8]`. The paired goal changes the final adjective from *cold* to *warm*. A separate sentence is reserved for export. Choose a fresh directory for the example and a fresh output path.

```sh
home="${XDG_DATA_HOME:-$HOME/.local/share}/heavily"
python="$home/venv/bin/python"
example="$home/app/examples/latent_text.py"
"$python" "$example" text-states
heavily latent demo --state inputs --data text-states/pairs.safetensors
```

Replace `RUN` with the ID or directory printed above.

```sh
heavily latent replay RUN --data text-states/pairs.safetensors
heavily latent apply RUN --base text-states/new.safetensors --tensor tokens --out warm.safetensors
"$python" "$example" read warm.safetensors
```

With the default seed the example reads **The green mug seems cold** before the edit and **The green mug seems warm** after nearest-neighbor decoding. The score measures embedding error. It makes no claim about language generation or translation quality.

## Bring your own data

Use one safetensors file. Put the state name in the string metadata field `state` and optionally describe the objective in `goal` (up to 512 printable characters). Pass the matching `--state` and omit `--goal`. The numeric targets define the score. See [the text fixture builder](examples/latent_text.py) for a complete writer.

| Tensor | Shape | Purpose |
| --- | --- | --- |
| `train` | `[N, *shape]` | At least eight independent training states with nonzero variation |
| `dev.source`, `dev.target` | `[D, *shape]` | Aligned source and desired state for each development pair |
| `holdout.source`, `holdout.target` | `[H, *shape]` | Independent pairs reserved for final scoring |

Use finite F16, BF16, F32 or F64 values. Each pair split needs at least one example and a nonzero source-to-target error. Training and scoring use float32 states. Source overlap checks catch identical rows after conversion. Keep related observations together when splitting by document, model or subject. Repeated searches against the same holdout can bias its results.

This version works on precomputed tensors. Capture model activations or embed raw text in your own pipeline. The dense VAE accepts 2 to 65,536 values per state and holds the dataset in CPU memory. For a large matrix, train on aligned rows or blocks and export a batch of matching blocks. Use a fixed layout, coordinate system and preprocessing across all splits and future inputs.

```sh
heavily latent train --state weights --data pairs.safetensors --dim 8 --epochs 100 --seed 7
heavily latent run edit.js --state weights --data pairs.safetensors --vae RUN/vae.safetensors
```

Replace `RUN/vae.safetensors` with the file path in the training directory. A reused VAE must match the state, example shape and training fingerprint. For synthetic data, use the same seed again. The default seed is 42, the default epoch count is 65 and the default dimension is the smaller of 4 and state width minus one. Choose 1 to 64 axes with `--dim`, strictly below the original width.

## How the host scores edits

The VAE centers each coordinate and divides by one training RMS. A dense encoder predicts a diagonal Gaussian. During training, sampled codes feed a dense decoder. The loss combines normalized reconstruction MSE with 0.01 times the mean KL divergence per axis to a standard normal. During evaluation the program sees the posterior mean. No optimizer updates happen during search.

```text
z       = encoder_mean(x)
z'      = scale * z + delta
edited  = x + (decoder(z') - decoder(z))
gain    = 1 - MSE(edited, target) / MSE(x, target)
```

Subtracting the two decodes first preserves the original exactly for a zero edit. `--radius` limits the Euclidean shift of **each** latent vector (default 3). `--min-gain` sets the required reduction in average target MSE (default 0.5). Development and holdout must each pass both limits. Fixtures also require the readout gain to meet the threshold. A failed development edit skips holdout scoring. A failed holdout ends the run.

The report separates unedited reconstruction error, raw decoded gain and anchored gain. It compares the edit with a direct mean shift, a direct per-coordinate affine regression and eight random latent directions with matched shift lengths. Direct controls fit the development pairs. They can outperform latent editing, especially on simple fixtures. These are descriptive controls. A pass establishes the chosen thresholds on these splits only. For custom data, evaluate downstream behavior separately.

## Replay and export

The run directory contains `vae.safetensors` and `report.json` with training history, model name, program trace, hashes, limits and scores. Scored submissions also have `program.js` and an offline `report.html`. For custom data, the preview displays latent coordinates only. Use `--output DIR` to set the run parent and `heavily runs --output DIR` to list recent runs.

Replay validates the recorded checksums, Python scoring sources, PyTorch version, training identity and development summary. It recomputes recorded scores from the saved VAE and transform without executing the stored JavaScript, retraining or calling the AI. Supply the original custom data again with `--data FILE`. Checksums detect changes and do not authenticate untrusted runs.

```sh
heavily latent apply RUN --base model.safetensors --tensor encoder.weight --out edited-weight.safetensors
```

Only a passing edit can be exported. `apply` accepts one matching state or a batch with one additional leading dimension. It checks the radius and finite output after conversion to the original dtype. It writes one tensor under the original key to a new file. The original checkpoint stays unchanged. New data has no paired score. A weight tensor can be tested in a [paired study](STUDIES.md) using `--aux edited-weight.safetensors` and a `replace` intervention with the same key and shape.
