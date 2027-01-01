"""A deterministic latent transform, development API and independent scoring."""
import math
from statistics import median

import torch

from checkpoint import number
from latent_data import finite, require


def vector(values, dim):
    require(isinstance(values, list) and len(values) == dim and all(map(number, values)),
            f"Expected exactly {dim} finite numbers")
    return finite(torch.tensor(values, dtype=torch.float32))


def transform(z, edit):
    require(isinstance(edit, dict) and "delta" in edit and not edit.keys() - {"delta", "scale"},
            "Return {delta} or {delta, scale}")
    dim = z.shape[-1]
    scale = vector(edit["scale"], dim) if "scale" in edit else 1
    return finite(z * scale + vector(edit["delta"], dim))


def anchored(vae, source, z, changed):
    # Subtract first. Adding and then subtracting can drift even for a no-op.
    return finite(source + (vae.decode(changed) - vae.decode(z)))


def distance(z, changed):
    return torch.linalg.vector_norm(changed.double() - z.double(), dim=-1)


def mse(x, y):
    return float(finite((x.double() - y.double()).square().mean()))


def metrics(original, edited, target):
    before = mse(original, target)
    require(before > 0, "The original already matches the target")
    after = mse(edited, target)
    return {"before": before, "after": after, "gain": 1 - after / before}


class LatentSpace:
    def __init__(self, vae, dataset, radius, min_gain):
        require(number(radius) and radius > 0, "Radius must be positive")
        require(number(min_gain) and 0 < min_gain <= 1, "Minimum gain must be in (0, 1]")
        self.vae = vae
        self.data = dataset
        self.radius = radius
        self.min_gain = min_gain
        self.source, self.target = dataset.dev
        self.posteriors = [tuple(map(finite, vae.encode(x))) for x in dataset.dev]
        self.z = self.posteriors[0][0]

    def inspect(self):
        targets = self.posteriors[1][0]
        direction = (targets - self.z).mean(0)
        source_spread = self.z.double().var(0, correction=0).sum()
        target_spread = targets.double().var(0, correction=0).sum()
        ratio = float((target_spread / source_spread).sqrt()) if source_spread > 0 else None
        return {"state": self.data.identity["state"], "shape": self.data.shape, "goal": self.data.goal,
                "dim": self.vae.dim, "devSize": len(self.z), "radius": self.radius,
                "minGain": self.min_gain, "direction": finite(direction).tolist(), "spreadRatio": ratio}

    def check_index(self, index):
        require(type(index) is int and 0 <= index < len(self.z), "Expected a valid development index")

    def encode(self, index, target=False):
        self.check_index(index)
        require(type(target) is bool, "target must be a boolean")
        mu, log_var = self.posteriors[int(target)]
        return {"z": mu[index].tolist(), "logVariance": log_var[index].tolist()}

    def decode(self, z, index=None, offset=0, limit=50):
        value = vector(z, self.vae.dim).unsqueeze(0)
        if index is None:
            decoded = self.vae.decode(value)
        else:
            self.check_index(index)
            origin = self.z[index:index + 1]
            require(distance(origin, value).item() <= self.radius, "Latent radius exceeded")
            decoded = anchored(self.vae, self.source[index:index + 1], origin, value)
        row = decoded[0]
        require(type(offset) is int and 0 <= offset < len(row) and type(limit) is int and 1 <= limit <= 100,
                "Invalid page")
        end = offset + limit
        return {"values": row[offset:end].tolist(), "total": len(row), "nextOffset": end if end < len(row) else None}

    def score(self, source, target, edited, shift):
        result = metrics(source, edited, target)
        result["maxShift"] = float(shift.max())
        if self.data.readout:
            f = self.data.readout
            result["readout"] = metrics(f(source), f(edited), f(target))
        result["eligible"] = (result["maxShift"] <= self.radius and result["gain"] >= self.min_gain
                              and result.get("readout", result)["gain"] >= self.min_gain)
        return result

    def evaluate(self, edit):
        changed = transform(self.z, edit)
        shift = distance(self.z, changed)
        require(shift.max() <= self.radius, "Latent radius exceeded")
        return self.score(self.source, self.target, anchored(self.vae, self.source, self.z, changed), shift)

    def finish(self, edit, seed):
        dev = self.evaluate(edit)
        result = {"edit": edit, "dev": dev, "passed": False}
        if not dev["eligible"]:
            return result
        # This is the only point at which a proposed edit reaches unseen pairs.
        x, target = self.data.holdout
        z = finite(self.vae.encode(x)[0])
        changed = transform(z, edit)
        shift = distance(z, changed)
        if shift.max() > self.radius:
            result["holdout"] = {"eligible": False, "error": "Latent radius exceeded", "maxShift": float(shift.max())}
            return result
        edited = anchored(self.vae, x, z, changed)
        holdout = self.score(x, target, edited, shift)
        result.update(holdout=holdout, passed=holdout["eligible"])
        # Compare against a direct raw-state translation and equal-length random directions.
        generator = torch.Generator().manual_seed(seed + 1)
        random_gains = []
        for _ in range(8):
            direction = torch.randn(self.vae.dim, generator=generator)
            control = z + shift.float()[:, None] * torch.nn.functional.normalize(direction, dim=0)
            random_gains.append(metrics(x, anchored(self.vae, x, z, control), target)["gain"])
        direct = x + (self.target - self.source).mean(0)
        # Fit the stronger per-coordinate linear control in uncompressed state space.
        mean_a, mean_b = self.source.double().mean(0), self.target.double().mean(0)
        a, b = self.source - mean_a, self.target - mean_b
        denom = a.square().sum(0)
        slopes = torch.where(denom > 0, (a * b).sum(0) / denom, 1.)
        affine = mean_b + (x - mean_a) * slopes
        result["controls"] = {
            "reconstructionMSE": mse(x, self.vae.decode(z)),
            "rawDecodeGain": metrics(x, self.vae.decode(changed), target)["gain"],
            "directGain": metrics(x, direct, target)["gain"],
            "directAffineGain": metrics(x, affine, target)["gain"],
            "randomMedianGain": median(random_gains), "randomGains": random_gains,
        }
        return result

    def tool(self, op, args):
        if op == "inspect":
            return self.inspect()
        if op == "encode":
            return self.encode(**args)
        if op == "decode":
            return self.decode(**args)
        if op == "evaluate":
            return self.evaluate(args)
        raise ValueError("Unknown latent tool")
