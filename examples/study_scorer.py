"""Independent input panels for the make_classifier.py fixture."""
import torch
from torch.nn.functional import linear


def score(model, seed):
    w = model["0.weight"]
    x = torch.randn((48, 13), device=w.device) * 0.22
    labels = torch.arange(len(x), device=w.device) % 12
    x[torch.arange(len(x), device=w.device), labels] += 1
    h = linear(x, w, model["0.bias"]).relu()
    logits = linear(h, model["2.weight"], model["2.bias"])
    hit = logits.argmax(1).eq(labels)
    return {"items": {f"{seed}-{i}": int(value) for i, value in enumerate(hit.tolist())},
            "metrics": {"preserved": float(hit[labels != 11].float().mean()),
                        "loss": float(torch.nn.functional.cross_entropy(logits, labels))}}
