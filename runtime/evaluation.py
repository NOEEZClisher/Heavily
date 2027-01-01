"""Optional classification tasks. Only dev examples cross the tool boundary."""
import json

import torch
import torch.nn.functional as F

from checkpoint import EDITABLE, number
from heavily_eval import applied

WEIGHT = "classifier.weight"
BIAS = "classifier.bias"
PATTERNS = torch.tensor([list(map(int, row)) for row in (
    "1111110", "0110000", "1101101", "1111001", "0110011",
    "1011011", "1011111", "1110000", "1111111", "1111011",
)], dtype=torch.float32)
ACTIVATIONS = {"linear": lambda x: x, "relu": F.relu, "tanh": torch.tanh, "gelu": F.gelu}


def fixture(seed):
    weight = 2 * PATTERNS - 1
    weight[8, seed % 7] *= -1
    return {WEIGHT: weight, BIAS: -PATTERNS.sum(1)}


def samples(seed, count):
    labels = torch.arange(10).repeat_interleave(count)
    noise = torch.rand((len(labels), 7), generator=torch.Generator().manual_seed(seed))
    return PATTERNS[labels] * 0.8 + noise * 0.2, labels


def infer_layer(store, weight=None, bias=None):
    if weight is None:
        matrices = [k for k, s in store.shapes.items() if len(s) == 2 and store.dtypes[k] in EDITABLE]
        if len(matrices) != 1:
            raise ValueError("Specify the weight tensor for forward, or provide layers in --eval")
        weight = matrices[0]
    if bias is None and (weight == "weight" or weight.endswith(".weight")):
        sibling = weight[:-6] + "bias"
        if sibling in store.shapes:
            bias = sibling
    return {"weight": weight, "bias": bias}


class Network:
    def __init__(self, store, layers):
        if not isinstance(layers, list) or not layers:
            raise ValueError("Expected a non-empty layers array")
        self.layers = []
        self.tensors = {}
        self.dtype = torch.float32
        self.width = self.classes = None
        for spec in layers:
            if not isinstance(spec, dict) or set(spec) - {"weight", "bias", "activation"}:
                raise ValueError("Each layer accepts weight, optional bias and optional activation")
            name, bias = spec.get("weight"), spec.get("bias")
            activation = spec.get("activation", "linear")
            if activation not in ACTIVATIONS:
                raise ValueError("Use linear, relu, gelu or tanh for activation")
            weight = store.tensor(name)
            if weight.ndim != 2 or not weight.numel() or store.dtypes[name] not in EDITABLE:
                raise ValueError(f"{name} must be a non-empty floating-point matrix")
            if self.classes is not None and weight.shape[1] != self.classes:
                raise ValueError(f"Input width of {name} does not match the previous layer")
            self.width = self.width or weight.shape[1]
            self.classes = weight.shape[0]
            self.tensors[name] = weight
            if bias is not None:
                vector = store.tensor(bias)
                if vector.shape != (self.classes,) or store.dtypes[bias] not in EDITABLE:
                    raise ValueError(f"{bias} must be a floating-point vector of length {self.classes}")
                self.tensors[bias] = vector
            self.layers.append({"weight": name, "bias": bias, "activation": activation})
        if any(t.dtype == torch.float64 for t in self.tensors.values()):
            self.dtype = torch.float64

    def inputs(self, rows):
        if not isinstance(rows, list) or not rows or any(
            not isinstance(row, list) or len(row) != self.width or not all(map(number, row)) for row in rows
        ):
            raise ValueError(f"Each input must have exactly {self.width} finite numbers")
        values = torch.tensor(rows, dtype=self.dtype)
        if not torch.isfinite(values).all():
            raise ValueError("Inputs overflow the evaluation dtype")
        return values

    def scores(self, x, diff=None):
        def param(name):
            return self.tensors[name].to(self.dtype) if name is not None else None

        # The runtime processes calls serially. Restore the private, memory-mapped
        # parameter before the next candidate, including on a failed forward pass.
        relevant = diff if diff and diff["tensor"] in self.tensors else None
        with applied(self.tensors, relevant):
            for layer in self.layers:
                x = F.linear(x, param(layer["weight"]), param(layer["bias"]))
                x = ACTIVATIONS[layer["activation"]](x)
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite network output")
        return x

    def dataset(self, rows, split):
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Provide a non-empty {split} array in --eval")
        if any(not isinstance(r, dict) or set(r) != {"input", "label"} for r in rows):
            raise ValueError(f"Each {split} example needs input and label")
        labels = [r["label"] for r in rows]
        if any(type(label) is not int or not 0 <= label < self.classes for label in labels):
            raise ValueError(f"{split} labels must be integers in 0..{self.classes - 1}")
        return self.inputs([r["input"] for r in rows]), torch.tensor(labels)


class Evaluation:
    def __init__(self, store, seed, config=None):
        self.digits = config is None
        if self.digits:
            if (store.shapes != {WEIGHT: [10, 7], BIAS: [10]}
                    or any(t != "F32" for t in store.dtypes.values())):
                raise ValueError("The digit demo needs the seven-segment fixture. Use inspect, run or session for other checkpoints.")
            self.net = Network(store, [{"weight": WEIGHT, "bias": BIAS}])
            self.dev = samples(2 * seed, 10)
            self.holdout = samples(2 * seed + 1, 100)
        else:
            task = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(task, dict) or set(task) - {"layers", "dev", "holdout"}:
                raise ValueError("Expected --eval JSON with dev, holdout and optional layers")
            layers = task["layers"] if "layers" in task else [infer_layer(store)]
            self.net = Network(store, layers)
            self.dev = self.net.dataset(task.get("dev"), "dev")
            self.holdout = self.net.dataset(task.get("holdout"), "holdout")
        self.original = self.net.scores(self.dev[0]).argmax(1)

    def examples(self, label=None, offset=0, limit=100):
        if label is not None and not 0 <= label < self.net.classes:
            raise ValueError(f"Label must be in 0..{self.net.classes - 1}")
        x, y = self.dev
        selection = range(len(y)) if label is None else (y == label).nonzero().flatten().tolist()
        return [{"input": x[i].tolist(), "label": int(y[i]), "prediction": int(self.original[i])}
                for i in selection[offset:offset + limit]]

    def metrics(self, data, diff=None):
        x, y = data
        previous = self.original if data is self.dev else self.net.scores(x).argmax(1)
        pred = self.net.scores(x, diff).argmax(1) if diff else previous
        result = {"total": len(y), "correct": int((pred == y).sum())}
        if self.digits:
            eights = y == 8
            result.update(eights=int(eights.sum()), correctEights=int((pred[eights] == 8).sum()),
                          otherChanges=int(((previous != pred) & ~eights).sum()))
        else:
            result.update(regressions=int(((previous == y) & (pred != y)).sum()))
        return result

    def eligible(self, score, before):
        if self.digits:
            return score["correct"] == score["total"] and score["otherChanges"] == 0
        return score["correct"] > before["correct"] and score["regressions"] == 0

    def finish(self, diff):
        dev = self.metrics(self.dev, diff)
        before = self.metrics(self.holdout)
        after = self.metrics(self.holdout, diff)
        passed = self.eligible(dev, self.metrics(self.dev)) and self.eligible(after, before)
        if self.digits:
            passed = passed and before["correctEights"] < before["eights"]
        return {"passed": passed, "diff": diff, "dev": dev, "before": before, "after": after}
