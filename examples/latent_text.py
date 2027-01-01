"""Build an input-state dataset, or read back one edited token sequence."""
import sys
from itertools import product
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


words = [
    ["The"],
    "green red blue white black brown yellow gray".split(),
    "mug bowl plate cup pot glass pan jar bottle spoon fork knife".split(),
    "feels looks seems stays".split(),
    ["cold", "warm"],
]
vocab = sum(words, [])
rng = torch.Generator().manual_seed(17)
embedding = torch.randn(len(vocab), 8, generator=rng)
embedding[-1] = -embedding[-2] * 1.5


def sentence(tokens):
    return embedding[[vocab.index(w) for w in tokens]]


def read(file):
    values = load_file(file)["tokens"]
    ids = torch.cdist(values.float(), embedding).argmin(dim=1)
    return " ".join(vocab[i] for i in ids)


def create(directory):
    directory.mkdir(parents=True)
    stems = list(product(*words[:-1]))
    stems = [stems[i] for i in torch.randperm(len(stems), generator=rng)]
    inputs = torch.stack([sentence((*s, "cold")) for s in stems])
    targets = torch.stack([sentence((*s, "warm")) for s in stems])
    save_file({
        "train": torch.cat([inputs[81:], targets[81:]]),
        "dev.source": inputs[1:41], "dev.target": targets[1:41],
        "holdout.source": inputs[41:81], "holdout.target": targets[41:81],
    }, directory / "pairs.safetensors", metadata={
        "state": "inputs", "goal": "Change cold to warm and preserve the other four token embeddings.",
    })
    save_file({"tokens": inputs[0]}, directory / "new.safetensors")
    print("New input ", read(directory / "new.safetensors"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "read":
        print(read(sys.argv[2]))
    elif len(sys.argv) == 2:
        create(Path(sys.argv[1]))
    else:
        raise SystemExit("Expected a new directory or read FILE")
