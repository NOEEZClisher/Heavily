"""Helpers for trusted Python evaluators launched via heavily --evaluator."""
from contextlib import contextmanager, redirect_stdout
import json
import sys


def serve(score):
    """Call score(request) once for the baseline and once per independent candidate."""
    for line in sys.stdin:
        request = json.loads(line)
        with redirect_stdout(sys.stderr):
            metrics = score(request)
        print(json.dumps({"id": request["id"], "metrics": metrics}, allow_nan=False), flush=True)


@contextmanager
def applied(tensors, patch):
    """Temporarily edit one parameter of an already loaded model, restoring it on exit."""
    import torch
    with torch.no_grad():
        if patch is None:
            yield
            return
        tensor = tensors[patch["tensor"]]
        index = tuple(patch["index"])
        before = tensor[index].item()
        if before != patch["before"]:
            raise ValueError("Evaluator model does not match the original weight")
        try:
            tensor[index] = patch["value"]
            if tensor[index].item() != patch["value"]:
                raise ValueError("Evaluator parameter dtype does not match the checkpoint")
            yield
        finally:
            tensor[index] = before


def serve_weights(score):
    """Load the CPU weights once. The score function must leave all parameters unchanged."""
    from safetensors.torch import load_file
    weights = None

    def evaluate(request):
        nonlocal weights
        if weights is None:
            weights = load_file(request["base"], device="cpu")
        with applied(weights, request["patch"]):
            return score(weights)

    serve(evaluate)
