"""CPU host for Heavily latent programs. No user code executes in this process."""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import EDITABLE
from latent_data import Dataset, finite, require
from latent_edit import LatentSpace, anchored, distance, transform
from latent_vae import VAE
from study_io import canonical, checksum, digest, publish


def engine():
    names = ("latent.py", "latent_data.py", "latent_edit.py", "latent_vae.py")
    return {"torch": str(torch.__version__), "device": "cpu",
            "source": {name: digest(Path(__file__).with_name(name)) for name in names}}


def prepare(config):
    directory = Path(config["directory"])
    spec = config["spec"]
    data = Dataset(spec["state"], spec["seed"], spec["goal"], config.get("data"))
    output = directory / "vae.safetensors"
    if config.get("vae"):
        path = Path(config["vae"])
        require(path.is_file(), "Expected a VAE file")
        sha = digest(path)
        model, training = VAE.load(path, data.identity)
        publish(output, path.read_bytes())
        require(digest(output) == sha, "VAE changed during loading")
    else:
        torch.manual_seed(spec["seed"])
        dim = config.get("dim", min(4, data.train.shape[1] - 1))
        model = VAE(data.train.shape[1], dim)
        history = model.fit(data.train, config["epochs"])
        training = {"seed": spec["seed"], "examples": len(data.train), "history": history}
        model.save(output, data.identity, training)
    with torch.inference_mode():
        space = LatentSpace(model, data, spec["radius"], spec["minGain"])
    report = {
        "mode": "latent", "schema": 1, "version": config["version"], "command": config["command"],
        "name": f"Latent · {spec['state']} · {config['command']}", "model": config.get("model"),
        "spec": spec, "dataSha256": data.sha256, "identity": data.identity, "vaeSha256": digest(output),
        "engine": engine(), "training": training, "reused": bool(config.get("vae")),
        "info": space.inspect(), "verdict": None,
    }
    return space, report


def render(space, report):
    verdict = report["verdict"]
    z = space.z[:8]
    changed = transform(z, verdict["edit"])
    preview = {"z": z.tolist(), "changed": changed.tolist(), "targetZ": space.posteriors[1][0][:8].tolist()}
    if space.data.sha256 is None:
        original = space.source[:8]
        preview.update(original=original.tolist(), target=space.target[:8].tolist(),
                       edited=anchored(space.vae, original, z, changed).tolist(), raw=space.vae.decode(changed).tolist())
    values = {"preview": preview, "verdict": verdict, "info": report["info"], "model": report["model"],
              "program": report["trace"][report["selected"]]["code"], "version": report["version"],
              "seed": report["spec"]["seed"], "trainSize": len(space.data.train), "testSize": len(space.data.holdout[0])}
    data = canonical(values).decode().replace("<", "\\u003c")
    return Path(__file__).with_name("latent.html").read_text().replace("/*LATENT_DATA*/", data)


def complete(config, space, report, submission):
    directory = Path(config["directory"])
    if config.get("data"):
        require(digest(Path(config["data"])) == report["dataSha256"], "Dataset changed during run")
    require(digest(directory / "vae.safetensors") == report["vaeSha256"], "VAE changed during run")
    report["trace"] = submission["trace"]
    report["interrupted"] = submission.get("interrupted", False)
    report["prompt"] = submission.get("prompt")
    if "edit" in submission:
        verdict = space.finish(submission["edit"], report["spec"]["seed"])
        report["verdict"] = verdict
        program = submission["trace"][submission["selected"]]["code"]
        publish(directory / "program.js", program)
        report["selected"] = submission["selected"]
        publish(directory / "report.html", render(space, report))
    report["checksum"] = checksum(report)
    publish(directory / "report.json", json.dumps(report, allow_nan=False, indent=2) + "\n")
    return report["verdict"]


def recorded(directory):
    report = json.loads((directory / "report.json").read_bytes())
    expected = report.pop("checksum", None)
    require(report.get("mode") == "latent" and report.get("schema") == 1 and checksum(report) == expected,
            "Invalid latent report or checksum mismatch")
    if "selected" in report:
        code = report["trace"][report["selected"]]["code"]
        require((directory / "program.js").read_bytes() == code.encode(), "Selected program changed")
    path = directory / "vae.safetensors"
    require(digest(path) == report["vaeSha256"], "Saved VAE checksum mismatch")
    require(engine() == report["engine"], "Latent engine changed since recording")
    vae, training = VAE.load(path, report["identity"])
    require(training == report["training"], "Training metadata changed")
    return report, vae


def replay(config):
    report, vae = recorded(Path(config["directory"]))
    spec = report["spec"]
    require(bool(config.get("data")) == bool(report["dataSha256"]),
            "Supply --data FILE only for runs that used a custom dataset")
    data = Dataset(spec["state"], spec["seed"], spec["goal"], config.get("data"))
    require(data.sha256 == report["dataSha256"] and data.identity == report["identity"], "Dataset changed")
    space = LatentSpace(vae, data, spec["radius"], spec["minGain"])
    require(canonical(space.inspect()) == canonical(report["info"]), "Development summary changed")
    verdict = report["verdict"]
    if verdict:
        result = space.finish(verdict["edit"], spec["seed"])
        require(canonical(result) == canonical(verdict), "Replay scores changed")
    return {"state": spec["state"], "passed": verdict and verdict["passed"]}


def apply(config):
    report, vae = recorded(Path(config["directory"]))
    require(report["verdict"] and report["verdict"]["passed"], "Only a passing latent edit can be applied")
    name = config["tensor"]
    shape = report["identity"]["shape"]
    with safe_open(config["base"], framework="pt", device="cpu") as file:
        declared = (file.metadata() or {}).get("state")
        require(declared is None or declared == report["spec"]["state"], "Input state does not match the edit")
        require(name in file.keys(), f"Missing tensor {name}")
        view = file.get_slice(name)
        size = view.get_shape()
        require(view.get_dtype() in EDITABLE, "Expected a floating-point tensor")
        require(size == shape or (size[1:] == shape and size[0] > 0), f"Expected state shape {shape} or a batch")
        original = file.get_tensor(name)
        x = finite(original.float().reshape(-1, vae.center.numel()))
        z = finite(vae.encode(x)[0])
        changed = transform(z, report["verdict"]["edit"])
        shift = float(distance(z, changed).max())
        require(shift <= report["spec"]["radius"], "Latent radius exceeded on new data")
        # Preserve even double precision source values when applying a small residual.
        delta = vae.decode(changed) - vae.decode(z)
        updated = finite((original + delta.reshape(size)).to(original.dtype))
        payload = save({name: updated.contiguous()}, metadata={"state": report["spec"]["state"],
                                                             "vaeSha256": report["vaeSha256"]})
    with Path(config["out"]).open("xb") as output:
        output.write(payload)
    return {"shape": size, "maxShift": shift}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(sys.argv[1])
    space = None
    for line in sys.stdin:
        try:
            op, args = json.loads(line)
            if op == "start":
                space, report = prepare(config)
                result = report["info"]
            else:
                with torch.inference_mode():
                    if op == "replay":
                        result = replay(config)
                    elif op == "apply":
                        result = apply(config)
                    elif op == "finish":
                        result = complete(config, space, report, args)
                    else:
                        result = space.tool(op, args)
            print(json.dumps({"result": result}, allow_nan=False))
        except Exception as exc:
            print(json.dumps({"error": str(exc)}))
