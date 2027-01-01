"""Offline state families and paired numeric targets for latent programming."""
import hashlib
import math
from pathlib import Path

import torch
from safetensors import safe_open

from checkpoint import EDITABLE
from study_io import digest


STATES = ("weights", "activations", "inputs")
MAX_WIDTH = 65536


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(tensor):
    require(torch.isfinite(tensor).all(), "Expected finite values representable in float32")
    return tensor


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


def fixture(state, goal, seed):
    """Change the first factor or attenuate all four around their center."""
    rng = torch.Generator().manual_seed(seed)
    sign = 1 if goal == "increase" else -1
    # Independent readouts let us check the effect of editing the actual layer.
    if state == "weights":
        # A family of linear maps. Only the first output should change its slope.
        basis = torch.linalg.qr(torch.randn(12, 4, generator=rng)).Q.T
        probes = torch.randn(128, 12, generator=rng)
        attribute = "the first output's gain along its feature direction"

        def render(x):
            return x[:, :, None] * basis

        def readout(x):
            return x.view(-1, 4, 12) @ probes.T

    elif state == "activations":
        # Hidden states of a fixed nonlinear layer, with a frozen output head.
        layer = torch.randn(4, 24, generator=rng) / 3
        head = torch.linalg.pinv(layer)
        attribute = "the first feature represented in the hidden state"

        def render(x):
            return torch.tanh(x @ layer)

        def readout(x):
            return x @ head

    else:
        # Grayscale images with independently varying stroke intensities.
        grid = torch.arange(12)
        masks = torch.stack([((grid[:, None] - i).abs() <= 1) & (grid >= 2) & (grid <= 9)
                             for i in (1, 4, 7, 10)]).float()
        attribute = "the brightness of the top stroke"

        def render(x):
            return torch.einsum("ni,ihw->nhw", 0.5 + 0.45 * x, masks)

        def readout(x):
            return x @ masks.flatten(1).T / masks.sum((1, 2))

    def factors(n):
        return 2 * torch.rand(n, 4, generator=rng) - 1

    def pairs(n):
        a = factors(n)
        if goal == "attenuate":
            return render(a), render(a * 0.4)
        a[:, 0] = 0.55 * a[:, 0] - sign * 0.35
        b = a.clone()
        b[:, 0] += sign * 0.7
        return render(a), render(b)

    description = f"{goal.capitalize()} {attribute} while preserving the other three."
    if goal == "attenuate":
        description = "Reduce all four factors to 40% of their original amplitude around the training center."
    return description, render(factors(768)), pairs(48), pairs(96), readout


def load_pairs(path, state):
    keys = ("train", "dev.source", "dev.target", "holdout.source", "holdout.target")
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        require(meta.get("state") == state, f"Dataset metadata must specify state={state}")
        goal = meta.get("goal", "Match the paired target states.")
        require(0 < len(goal.strip()) <= 512 and goal.isprintable(), "Expected a short, printable goal")
        require(set(keys) <= set(file.keys()), "Required tensors: " + ", ".join(keys))
        shape = file.get_slice("train").get_shape()[1:]
        require(2 <= math.prod(shape) <= MAX_WIDTH, f"Expected 2 to {MAX_WIDTH} values per state")
        tensors = []
        for key in keys:
            view = file.get_slice(key)
            sizes = view.get_shape()
            require(sizes and sizes[1:] == shape and sizes[0] >= (8 if key == "train" else 1),
                    f"Invalid example count or state shape for {key}")
            require(view.get_dtype() in EDITABLE, f"Expected floating-point data for {key}")
            tensors.append(finite(file.get_tensor(key).float()))
    train, a, b, c, d = tensors
    # Reject overlapping observations after casting. Many-to-one targets are allowed.
    seen = {fingerprint(x) for x in train}
    for source, target in ((a, b), (c, d)):
        require(source.shape == target.shape and not torch.equal(source, target),
                "Each split needs aligned source and target pairs with nonzero differences")
        ids = {fingerprint(x) for x in source}
        require(seen.isdisjoint(ids), "Source observations overlap across splits")
        seen.update(ids)
        seen.update(fingerprint(x) for x in target)
    return goal, train, (a, b), (c, d), None


class Dataset:
    def __init__(self, state, seed, goal, data):
        require(state in STATES, "Unknown state")
        require(type(seed) is int and 0 <= seed < 2**31, "Invalid seed")
        if data:
            require(goal is None, "Custom data defines its own goal")
            path = Path(data)
            self.sha256 = digest(path)
            values = load_pairs(path, state)
        else:
            require(goal in ("increase", "decrease", "attenuate"), "Unknown fixture goal")
            values = fixture(state, goal, seed)
            self.sha256 = None
        self.goal, train, dev, holdout, self.readout = values
        self.shape = list(train.shape[1:])
        self.train = train.flatten(1)
        self.dev = tuple(x.flatten(1) for x in dev)
        self.holdout = tuple(x.flatten(1) for x in holdout)
        self.identity = {"state": state, "shape": self.shape, "trainSha256": fingerprint(self.train)}
