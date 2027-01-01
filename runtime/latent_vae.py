"""Small continuous-state VAE. Inference always uses the posterior mean."""
import json
import math

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save

from latent_data import MAX_WIDTH, finite, require
from study_io import publish


class VAE(nn.Module):
    def __init__(self, width, dim):
        super().__init__()
        require(type(dim) is int and 1 <= dim <= 64 and dim < width <= MAX_WIDTH,
                f"Latent dimension must be 1 to 64 and smaller than state width {width}")
        self.dim = dim
        hidden = max(32, dim * 2)
        self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 2 * dim))
        self.decoder = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("unit", torch.ones(()))

    def posterior(self, normalized):
        mu, log_var = self.encoder(normalized).chunk(2, dim=-1)
        return mu, log_var.clamp(-12, 8)

    def encode(self, x):
        return self.posterior((x - self.center) / self.unit)

    def decode(self, z):
        return finite(self.decoder(z) * self.unit + self.center)

    def fit(self, train, epochs):
        require(type(epochs) is int and 1 <= epochs <= 10000, "Invalid number of epochs")
        self.center.copy_(train.double().mean(0))
        self.unit.copy_((train.double() - self.center).square().mean().sqrt())
        require(torch.isfinite(self.unit) and self.unit > 0, "Training states need nonzero finite variance")
        data = finite((train - self.center) / self.unit)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.004)
        history = []
        for epoch in range(epochs):
            total = torch.zeros(2)
            for indices in torch.randperm(len(data)).split(128):
                batch = data[indices]
                mu, log_var = self.posterior(batch)
                z = mu + torch.randn_like(mu) * (0.5 * log_var).exp()
                reconstruction = (self.decoder(z) - batch).square().mean()
                kl = 0.5 * (mu.square() + log_var.exp() - 1 - log_var).mean()
                loss = reconstruction + 0.01 * kl
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += torch.stack((reconstruction.detach(), kl.detach())) * len(indices)
            if epoch == 0 or (epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1:
                mse, kl = finite(total / len(data)).tolist()
                history.append({"epoch": epoch + 1, "normalizedMSE": mse, "kl": kl})
        self.eval()
        return history

    def save(self, path, identity, training):
        metadata = {"format": "heavily.vae.v1", "identity": json.dumps(identity),
                    "dim": str(self.dim), "training": json.dumps(training)}
        publish(path, save(self.state_dict(), metadata=metadata))

    @classmethod
    def load(cls, path, identity):
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = file.metadata() or {}
            require(meta.get("format") == "heavily.vae.v1" and json.loads(meta["identity"]) == identity,
                    "VAE state, shape or training observations do not match")
            model = cls(math.prod(identity["shape"]), int(meta["dim"]))
            require(set(file.keys()) == set(model.state_dict()), "Unexpected VAE parameters")
            for name, dest in model.state_dict().items():
                view = file.get_slice(name)
                require(view.get_shape() == list(dest.shape) and view.get_dtype() == "F32", "Invalid VAE parameter")
                dest.copy_(finite(file.get_tensor(name)))
            require(model.unit > 0, "Invalid VAE normalization")
            return model.eval(), json.loads(meta["training"])
