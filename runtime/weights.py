"""Private JSON-lines interface between the host and PyTorch."""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

# Python runs in isolated mode. Import only the modules next to this entrypoint.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import Checkpoint
from evaluation import Evaluation, Network, WEIGHT, fixture, infer_layer


class Experiment:
    def __init__(self, *, kind, directory=None, seed=0, source=None, evaluation=None, exportTo=None):
        self.kind = kind
        self.directory = Path(directory) if directory else None
        self.output = Path(exportTo) if exportTo else None
        self.evaluation = None
        if self.directory:
            base = self.directory / "base.safetensors"
            self.output = self.directory / "edited.safetensors"
            if source:
                shutil.copyfile(source, base)
            else:
                save_file(fixture(seed), base)
        else:
            base = Path(source)
        self.store = Checkpoint(base)
        if kind == "digits":
            self.evaluation = Evaluation(self.store, seed)
        elif kind == "classification":
            config = Path(evaluation)
            if self.directory:
                config = self.directory / "evaluation.json"
                shutil.copyfile(evaluation, config)
            self.evaluation = Evaluation(self.store, seed, config)
        elif kind != "checkpoint":
            raise ValueError("Unknown evaluation mode")

    def patch(self, patch):
        diff = self.store.patch(patch)
        if self.kind == "digits" and (diff["tensor"] != WEIGHT or abs(diff["value"]) > 100):
            raise ValueError("The demo accepts a classifier weight in [-100, 100]")
        return diff

    def tool(self, op, args):
        task = self.evaluation
        if op == "inspect":
            info = self.store.describe(**args)
            info["kind"] = self.kind
            if task:
                info.update(layers=task.net.layers, inputWidth=task.net.width, classes=task.net.classes,
                            dev=task.metrics(task.dev))
            if self.kind == "classification":
                labels = task.dev[1]
                missed = (task.original != labels).nonzero().flatten()[:5].tolist()
                info["devMistakes"] = [{"label": int(labels[i]), "prediction": int(task.original[i])} for i in missed]
            if self.kind == "digits":
                info.update(model="Linear(7, 10), argmax", dtype="float32")
            return info
        if op == "read":
            return self.store.read(**args)
        if op == "examples":
            if not task:
                raise ValueError("Examples require --eval FILE")
            if "digit" in args:
                args["label"] = args.pop("digit")
            return task.examples(**args)
        if op == "patch":
            return self.patch(args)
        diff = self.patch(args["patch"]) if "patch" in args else None
        if op == "forward":
            if task and ("tensor" in args or "bias" in args):
                raise ValueError("Use the configured network without tensor or bias overrides")
            net = task.net if task else Network(self.store, [
                infer_layer(self.store, args.get("tensor"), args.get("bias"))
            ])
            x = net.inputs(args["inputs"])
            if self.kind == "digits" and not ((0 <= x) & (x <= 1)).all():
                raise ValueError("Digit inputs must be in [0, 1]")
            scores = net.scores(x, diff)
            return {"logits": scores.tolist(), "predictions": scores.argmax(1).tolist()}
        if op == "evaluate":
            if not task:
                return {"kind": "checkpoint", "diff": diff, "eligible": diff is not None}
            score = task.metrics(task.dev, diff)
            return {"kind": self.kind, **score, "diff": diff,
                    "eligible": bool(diff) and task.eligible(score, task.metrics(task.dev))}
        raise ValueError("Unknown operation")

    def finish(self, patch):
        # Private host operation. Neither the holdout nor the ability to save is a tool.
        diff = self.patch(patch)
        if self.evaluation:
            verdict = self.evaluation.finish(diff)
            if not verdict["passed"]:
                return verdict
        else:
            verdict = {"kind": "checkpoint", "diff": diff, "saved": True}
        if self.output:
            self.store.save(diff, self.output)
        return verdict


if __name__ == "__main__":
    torch.set_num_threads(1)
    experiment = None
    for line in sys.stdin:
        try:
            if experiment is None:
                experiment = Experiment(**json.loads(sys.argv[1]))
            op, args = json.loads(line)
            result = experiment.finish(args) if op == "finish" else experiment.tool(op, args)
            print(json.dumps({"result": result}, allow_nan=False))
        except (ValueError, KeyError, IndexError, TypeError, RuntimeError, OverflowError,
                OSError, SafetensorError) as exc:
            print(json.dumps({"error": str(exc)}))
