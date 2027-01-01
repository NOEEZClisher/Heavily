"""Numeric and data boundary checks for the latent host."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from latent_data import Dataset, STATES
from latent_edit import LatentSpace, anchored, transform
from latent_vae import VAE


def rejects(fn, fragment):
    try:
        fn()
    except ValueError as error:
        assert fragment.lower() in str(error).lower(), error
        return
    raise AssertionError("Expected an error containing " + fragment)


torch.set_num_threads(1)
for state in STATES:
    data = Dataset(state, 42, "increase", None)
    torch.manual_seed(42)
    vae = VAE(data.train.size(1), 4)
    losses = vae.fit(data.train, 65)
    assert losses[-1]["kl"] > 0 and losses[0]["normalizedMSE"] > losses[-1]["normalizedMSE"]
    with torch.inference_mode():
        space = LatentSpace(vae, data, 3, 0.5)
        zero = {"delta": [0] * 4, "scale": [1] * 4}
        assert torch.equal(space.source, anchored(vae, space.source, space.z, transform(space.z, zero)))
        assert space.evaluate(zero)["gain"] == 0
        assert "holdout" not in space.finish(zero, 42)
        z = space.encode(0)["z"]
        assert space.decode(z, index=0)["values"] == space.source[0, :50].tolist()
        assert space.decode(z, offset=2, limit=3)["nextOffset"] == 5
        rejects(lambda: space.encode(-1), "index")
        rejects(lambda: space.decode([0, 0, 0, float("nan")]), "finite")
        rejects(lambda: space.evaluate({"delta": [9] * 4}), "radius")
        rejects(lambda: space.evaluate({"delta": [0]}), "exactly")
        rejects(lambda: space.evaluate({"delta": [0] * 4, "passed": True}), "return")
        edit = {"delta": space.inspect()["direction"]}
        verdict = space.finish(edit, 42)
        assert verdict["passed"] and verdict["holdout"]["gain"] > 0.9
        assert verdict["holdout"]["readout"]["gain"] > 0.9
        assert len(verdict["controls"]["randomGains"]) == 8
        original, target = data.holdout
        data.holdout = original, original - (target - original)
        other = space.finish(edit, 42)
        assert other["dev"] == verdict["dev"] and not other["passed"]


with TemporaryDirectory() as d:
    file = Path(d) / "test.safetensors"
    pairs = {"train": torch.randn(10, 2, 4), "dev.source": torch.randn(4, 2, 4),
             "dev.target": torch.randn(4, 2, 4), "holdout.source": torch.randn(4, 2, 4),
             "holdout.target": torch.randn(4, 2, 4)}

    def load(state="inputs", **overrides):
        save_file({**pairs, **overrides}, file, metadata={"state": "inputs"})
        return Dataset(state, 42, None, file)

    assert load().shape == [2, 4]
    rejects(lambda: load("weights"), "state")
    rejects(lambda: load(**{"dev.target": torch.randn(4, 8)}), "shape")
    rejects(lambda: load(**{"dev.target": torch.randn(3, 2, 4)}), "aligned")
    rejects(lambda: load(**{"holdout.source": pairs["dev.source"].clone()}), "overlap")
    rejects(lambda: load(train=torch.full((20, 2, 4), float("inf"))), "finite")
    rejects(lambda: VAE(4, 4), "dimension")
