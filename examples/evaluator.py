"""Standalone example evaluator for the two-layer synthetic network."""
import torch
from torch.nn.functional import linear
from heavily_eval import serve_weights


def scores(weights):
    x = torch.eye(12, 13)
    hidden = linear(x, weights["0.weight"], weights["0.bias"]).relu()
    logits = linear(hidden, weights["2.weight"], weights["2.bias"])
    targets = torch.arange(12)
    return {"score": int((logits.argmax(1) == targets).sum()), "loss": float(torch.nn.functional.cross_entropy(logits, targets))}


torch.set_num_threads(1)
serve_weights(scores)
