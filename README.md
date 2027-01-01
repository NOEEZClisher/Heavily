# Heavily

Heavily is a local CLI for programming neural network weights and VAE latents, comparing edits and running paired intervention studies. You can write a JavaScript program, ask a model to write one, or explore weights interactively. Programs run in [Cloudflare Code Mode](https://developers.cloudflare.com/agents/tools/codemode/ai-sdk/) through Miniflare. PyTorch checks scalar patches and trains VAEs on the CPU. Study workers run on CPUs or CUDA devices. No Cloudflare account or deployment is required.

[Latent space programming](LATENT.md) · [Paired studies](STUDIES.md) · [Development](#development) · [MIT license](LICENSE)

## Install or update

The installer supports Linux x86-64. Install Git, Node.js 22.19+ with npm, Python 3.12 with venv, Bash, curl, tar and sha256sum. Local execution requires permission to bind loopback ports.

```sh
git clone https://github.com/NOEEZClisher/Heavily.git
cd Heavily
npm run install:local
export PATH="$HOME/.local/bin:$PATH"
heavily --version
heavily demo --seed 42
```

The demo repairs a seven-segment digit classifier and checks the result on unseen examples. It runs without an API key.

The installer puts `heavily` in `~/.local/bin`. Include this directory in your PATH. The installed copy runs independently of this checkout. Rerun the installer to update it. The first installation downloads CPU PyTorch, [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13747) and [Qwen3.5-2B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF). The installer verifies the server archive and model by SHA-256.

| Default location | Contents |
| --- | --- |
| `~/.local/share/heavily/app` | CLI, examples and Node dependencies |
| `~/.local/share/heavily/venv` | Python runtime and CPU dependencies |
| `~/.local/share/heavily/local` | Inference server and Qwen model |
| `~/.local/state/heavily/runs` | Run snapshots, reports and edited checkpoints |

Heavily respects `XDG_DATA_HOME` and `XDG_STATE_HOME`. Set `HEAVILY_PYTHON` to an absolute executable path to override the interpreter.

## Program a latent space

Choose a state with `--state weights`, `--state activations` or `--state inputs`. Heavily learns a VAE from training states, lets a program explore paired development examples and checks the submitted edit on a separate holdout. Every scored edit produces a local HTML comparison. Start with the built-in examples or [bring your own states and targets](LATENT.md).

```sh
heavily latent local --state weights
heavily latent demo --state activations --goal attenuate
heavily latent local --state inputs --goal decrease
heavily latent replay RUN
```

`demo` runs the included JavaScript without an AI model. `local` asks Qwen to write the program. Use `--goal` or paired targets to define success. A free-text request guides the search strategy.

## Run a research study

Use [paired intervention studies](STUDIES.md) for layer, head, subspace, low-rank and joint interventions. A study scores every arm on the same inputs, measures restoration, and produces an offline HTML report, CSV and machine-readable evidence. It can resume across multiple workers on one host. The [guide](STUDIES.md#a-complete-local-example) includes a working CPU example and the [LaBSE retrieval example](STUDIES.md#labse-retrieval) uses local model files.

```sh
heavily study --help
heavily study plan.json --base model.safetensors --scorer score.py --devices cpu,cpu
heavily study verify RUN --inputs
```

## Open a checkpoint

```sh
heavily inspect model.safetensors
heavily session --base model.safetensors
```

`inspect` prints all tensor names, shapes and dtypes as JSON without copying the file. `session` takes a snapshot. Enter one JavaScript function per line. Use `.help` for the available tools and `.exit` to quit. Start with these commands and substitute a tensor name from your file.

```js
async () => weights.inspect({})
async () => weights.read({tensor: "encoder.weight", offset: 0, limit: 8})
```

For a two-dimensional tensor, this example halves the value at row 11, column 12. Submitting a valid edit ends the session. Check the printed change and the run directory before using the saved file.

```js
async () => { const tensor = "encoder.weight", index = [11, 12]; const before = await weights.read({tensor, index}); return {patch: await weights.patch({tensor, index, before, value: before / 2})} }
```

- Open one `.safetensors` file with tensors of any rank. Use a full zero-based index for edits, including `[]` for a scalar. Editable dtypes are F16, BF16, F32 and F64. Other tensors are preserved. Use `inspect` or `study` for a local `.safetensors.index.json`. Scalar export requires a single file. GGUF is unsupported as an edit target.
- Heavily preserves the original file. In the default snapshot mode, it copies the [safetensors header and data](https://github.com/safetensors/safetensors#format), writes the selected value in its original dtype, then reopens the copy to verify the result. For large files, use [batch or --patch-only](#storage-and-export) to avoid checkpoint copies.
- With `--base` alone, a saved edit has passed structural checks only. For example, you can edit a transformer tensor, but Heavily cannot run the full transformer or measure its quality. Supply `--eval` for a supported classifier or `--evaluator` to measure your own model.
- Without `--base`, Heavily loads the built-in seven-segment digit task. Only that demo assumes a 10 × 7 weight matrix.

## Try a two-layer classifier

The installed examples include a synthetic 13 → 16 → 12 classifier with a single incorrect weight. Run these commands from any directory. Pick a fresh directory name for each new fixture.

```sh
data="${XDG_DATA_HOME:-$HOME/.local/share}/heavily"
examples="$data/app/examples"
"$data/venv/bin/python" -I -B "$examples/make_classifier.py" two-layer
heavily inspect two-layer/network.safetensors
heavily run "$examples/repair-classifier.js" \
  --base two-layer/network.safetensors --eval two-layer/evaluation.json
heavily runs
```

The [reference program](examples/repair-classifier.js) uses a misclassified development example to find the faulty diagonal entry in the output layer. The expected holdout score rises from 22/24 to 24/24 with zero regressions. To try the same edit with local Qwen, give it the exact target and value.

```sh
heavily local "Set the single value of tensor '2.weight' at index [11, 11] to 1. Return the patch." \
  --base two-layer/network.safetensors --eval two-layer/evaluation.json
```

You can also ask Qwen to compute the index from the labels. This rule is specific to the synthetic classifier. The model needs guidance and can fail to identify the target from a broader request.

```sh
heavily local 'Find the first misclassified row using weights.examples({}). Let i be the label of that row. Use the variable index = [i, i] in tensor "2.weight" and negate the current weight. Return {patch}.' \
  --base two-layer/network.safetensors --eval two-layer/evaluation.json
```

## Compare independent edits

Use `batch` to change one scalar per candidate. Every change starts from the original checkpoint. The comparison includes the baseline, the metrics for each variant, and the difference from the baseline on the chosen metric. The CLI ranks the variants and flags a batch that fails to beat the original. It never applies a winner automatically.

For example, after [creating the two-layer fixture](#try-a-two-layer-classifier), run the following commands.

```sh
examples="${XDG_DATA_HOME:-$HOME/.local/share}/heavily/app/examples"
heavily batch "$examples/compare.json" --base two-layer/network.safetensors \
  --evaluator "$examples/evaluator.py" --metric loss --minimize
heavily runs
```

The input is a JSON array. Each object has a tensor name, full index and absolute replacement. An optional `before` guards against stale input. IDs default to the one-based row number and must be unique. The name `base` is reserved. Invalid patches abort the batch before external scoring.

```json
[
  {"id":"repair","tensor":"2.weight","index":[11,11],"value":1},
  {"id":"control","tensor":"2.weight","index":[10,10],"value":-1}
]
```

You can also pass a [Code Mode .js file](examples/compare.js) that returns the array. The host validates the resulting values and bounds. Use JSON for long lists to avoid the worker's 16,384-character result limit.

- With `--evaluator FILE`, a trusted program scores the original and all candidates. Use `--metric NAME` to choose a metric (default `score`) and `--minimize` for a loss. Deltas always equal candidate minus baseline.
- With `--eval FILE`, the comparison shows development accuracy and regressions. The holdout stays private. Export requires improvement with zero regressions on both splits.
- With neither option, the report lists structural changes without quality scores.

### Storage and export

`batch` and `--evaluator` runs store only a report. For a single edit, add `--patch-only` to `run`, `session`, `local` or `agent` with `--base`. **Keep the original checkpoint** and any `--eval` file. The report records paths, SHA-256 hashes and exact scalar changes. A moved checkpoint can be supplied again with `--base FILE` if its hash matches. Verification reads the original file without creating new checkpoints.

Replace `RUN` with the run ID or directory printed by Heavily. Omit the candidate ID on export for a single edit. The destination must be a new path. The exported file contains only the chosen change.

```sh
heavily replay RUN
heavily replay RUN --evaluator "$examples/evaluator.py"
heavily export RUN repair ./repaired.safetensors
```

Replay checks the original hash and normalized edits. It reruns external scores only if you explicitly supply the same evaluator file. The file hash is checked. Keep its environment, dependencies, data and seeds reproducible. External scores are measurements, so you can also export a control or a lower-scoring candidate.

## Connect an external evaluator

`--evaluator` runs a **trusted local program outside the Code Mode sandbox** with your account permissions. Use a Python script or a directly executable file. Never supply an untrusted evaluator. Only a CLI argument can select the program. A generated JavaScript function cannot launch one. For a single run, the evaluator sees the original and the final validated submission. Calls to `weights.evaluate` inside the worker remain structural in this mode.

Heavily launches one process per comparison and sends one JSON line at a time on stdin. Reply with one JSON line on stdout and send logs to stderr. The first request has `id` set to `base` and `patch` set to `null`. Each subsequent request describes exactly one edit relative to that same file. The process must return matching IDs and the same finite numeric metric names on every line, then exit successfully at EOF. Flush each reply within five minutes.

A request for one candidate looks like this.

```json
{"id":"repair","base":"/data/model.safetensors","baseHash":"…","seed":53,"patch":{"tensor":"2.weight","index":[11,11],"before":-1,"value":1}}
```

The evaluator returns the measured scores.

```json
{"id":"repair","metrics":{"score":12,"loss":1.6187292337}}
```

For Python, Heavily supplies [heavily_eval](runtime/heavily_eval.py) on the import path. `serve_weights(score)` loads the CPU weights once, applies one scalar in memory and restores it even on exceptions. Your scoring function must leave the weights unchanged. For a model loaded by another framework, use `serve(handler)` to receive each request and restore your model before returning. PyTorch users can wrap inference in `with applied(named_parameters, request["patch"])`. Set `HEAVILY_EVALUATOR_PYTHON` to select a separate interpreter. See the [working evaluator](examples/evaluator.py).

## Score your own classifier

Pass `--base FILE --eval FILE` to `run`, `session`, `local` or `agent`. The JSON file describes a sequence of linear layers and two labeled splits. This minimal example expects a `head.weight` of shape [2, 3] and a `head.bias` of shape [2].

```json
{
  "layers": [{"weight": "head.weight", "bias": "head.bias"}],
  "dev": [{"input": [1, 0, 0], "label": 0}, {"input": [0, 1, 0], "label": 1}],
  "holdout": [{"input": [0.9, 0, 0], "label": 0}, {"input": [0, 0.8, 0], "label": 1}]
}
```

Each weight has shape `[outputs, inputs]`. Each layer accepts an optional bias vector and an optional `activation` of `linear` (default), `relu`, `gelu` or `tanh`. Omit `layers` for a checkpoint with exactly one editable matrix. In that case a matching `bias` or `*.bias` is inferred for a `weight` or `*.weight` matrix. Both splits need finite input vectors and zero-based integer class labels.

Only development examples are available to programs. The checkpoint summary includes the expected and predicted labels of up to five development mistakes. The host independently scores the first qualifying change on the holdout. Saving requires more correct predictions on **each** split with zero previously correct examples becoming incorrect. Evaluation uses float32 arithmetic, or float64 if any configured parameter is float64.

## Write a program

Save an async arrow function in a JavaScript file and use `heavily run ./edit.js --base model.safetensors`. Each program sees the original weights. It can try candidates in memory before returning `{patch}` to submit one. The Code Mode worker has no direct file or outbound network access.

| Call | Result |
| --- | --- |
| `weights.inspect({prefix, offset, limit})` | Optional name prefix and pagination. Follow `nextOffset`. Defaults to 50 names, up to 100. |
| `weights.read({tensor, index, offset, limit})` | Optional leading indices select a slice. A full index reads one value. Offset or limit requests a flat page. Read up to 4,096 values per call. |
| `weights.patch({tensor, index, value, before})` | Candidate with an absolute replacement. Optional `before` guards against a stale value. Non-finite values and changes that round back to the original are rejected. |
| `weights.forward({inputs, patch})` | Logits and predicted labels for a batch with an optional edit. With no evaluation file, use `tensor` and optional `bias` to select a single linear layer in a custom checkpoint. |
| `weights.examples({label, offset, limit})` | Development inputs, labels and predictions for scored tasks. All filters are optional. |
| `weights.evaluate({patch})` | Development scores for a scored task, or structural eligibility for an unscored edit. Omit the patch for a baseline. |

## Choose a model

`heavily local` runs Qwen on loopback for the duration of the command. It needs no API key. Give a specific request when using a checkpoint without labels. A small model may need guidance to identify a useful edit.

`heavily agent` uses an OpenAI Chat Completions compatible endpoint. Set `HEAVILY_MODEL` and `OPENAI_API_KEY`, or configure `HEAVILY_MODEL`, `HEAVILY_BASE_URL` (including `/v1`) and optionally `HEAVILY_API_KEY` for a custom server. The default protocol uses native tool calls. Set `HEAVILY_DIRECT_JS=1` to request JavaScript directly. A remote provider can receive your prompt, tensor names, shapes, and program results including weight values and development examples. The host keeps the holdout private.

For the original digit experiment, use `heavily demo --seed 42` to run the [reference program](examples/repair.js) or `heavily local --seed 42` to let Qwen try. The local digit prompt guides Qwen to look at row 8 and replace its minimum with its maximum. The demo requires perfect scores on 100 development and 1,000 holdout examples, with every other digit's prediction unchanged.

## Review and replay

`heavily runs` shows the ten most recent runs. Each snapshot run stores `base.safetensors`, a `report.json` containing programs, observations and verification results, and a copy of `evaluation.json` when supplied. A successful edit also writes `edited.safetensors`. The original checkpoint stays available for rollback.

For a snapshot run, `heavily replay ID` or `heavily replay ./path/to/run` applies the recorded scalar change to a fresh snapshot and compares the result and file hash. Replay never executes the recorded JavaScript. For compact runs, see [storage and export](#storage-and-export). All relative paths use the current directory. Pass the same `--output DIR` to execution, listing and replay to use a custom parent directory.

## Development

For development without the inference server or model download, create a Python environment in the checkout. If you already ran the installer, you can skip these three commands and use the installed Python environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)"
.venv/bin/python -m pip install -r requirements.txt
```

Run the checks from the source directory.

```sh
npm ci
npm run typecheck
npm test
```

The tests use local Workers and mock model responses. Run `heavily local` separately for live inference.

## License

Heavily is available under the [MIT License](LICENSE). Third-party dependencies, model weights and datasets retain their own licenses. The repository contains no pretrained model weights or research datasets.
