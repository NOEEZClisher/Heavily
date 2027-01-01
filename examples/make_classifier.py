"""Create a two-layer classifier and a small labeled evaluation file in a new directory."""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

out = Path(sys.argv[1])
out.mkdir(parents=True)
model = torch.nn.Sequential(torch.nn.Linear(13, 16), torch.nn.ReLU(), torch.nn.Linear(16, 12))
with torch.no_grad():
    for layer in (model[0], model[2]):
        torch.nn.init.eye_(layer.weight)
        layer.bias.zero_()
    model[2].weight[11, 11] = -1
save_file(model.state_dict(), out / "network.safetensors", metadata={"example": "two-layer"})


def examples(strength):
    return [{"input": [strength if i == label else -0.25 for i in range(13)], "label": label}
            for label in range(12)]


task = {
    "layers": [
        {"weight": "0.weight", "bias": "0.bias", "activation": "relu"},
        {"weight": "2.weight", "bias": "2.bias"},
    ],
    "dev": examples(1.0),
    "holdout": examples(0.65) + examples(1.5),
}
(out / "evaluation.json").write_text(json.dumps(task, indent=2) + "\n")
