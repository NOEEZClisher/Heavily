"""One private worker per CPU slot or visible CUDA device."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# A CUDA-enabled interpreter may need the installed CPU environment's safetensors package.
sys.path.append(os.environ["HEAVILY_STUDY_SITE"])
import numpy as np
import torch

from checkpoint import Checkpoint, number
from interventions import identifier, intervene, require
from study_io import checksum, digest, write_record


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize(result, plan):
    require(isinstance(result, dict) and result.keys() <= {"metrics", "items"}, "Scorer must return metrics and optional items")
    values = result.get("metrics", {})
    require(isinstance(values, dict) and all(number(v) for v in values.values()), "Expected finite numeric metrics")
    metrics = {identifier(k): float(v) for k, v in values.items()}
    if plan["unit"] == "panel":
        items = result.get("items")
        require(isinstance(items, dict) and items and all(isinstance(k, str) and k and number(v)
                for k, v in items.items()), "Panels need unique nonempty item IDs and finite numeric values")
        items = {k: float(v) for k, v in items.items()}
        require(plan["metric"] not in metrics, "Heavily computes the panel primary metric from items")
        metrics[plan["metric"]] = float(np.mean(list(items.values())))
    else:
        require("items" not in result, "Use panel units for per-item scores")
        items = {}
    require({plan["metric"], *plan.get("guardrails", {})} <= metrics.keys(), "Missing objective or guardrail metric")
    return {"metrics": metrics, "items": items}


def work(job, stack):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = job["device"]
    hardware = {"slot": job["slot"], "device": device, "torch": str(torch.__version__),
                "numpy": np.__version__, "python": sys.version.split()[0], "cuda": torch.version.cuda}
    if device.startswith("cuda"):
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, f"CUDA unavailable for {device}")
        gpu = torch.cuda.get_device_properties(0)
        hardware.update(model=gpu.name, uuid=str(getattr(gpu, "uuid", "")))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = "cuda:0"
    config, plan = job["config"], job["config"]["plan"]
    source, inputs = config["sources"][str(job["seeds"][0])], config["inputs"]
    checkpoint = Checkpoint(Path(source))
    aux = Checkpoint(Path(config["aux"])) if config.get("aux") else None
    scorer = config["scorer"]
    require(digest(Path(scorer)) == inputs[scorer], "Scorer file has changed")
    spec = importlib.util.spec_from_file_location("heavily_study_scorer", scorer)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    seed_all(plan.get("analysisSeed", 42))
    spec.loader.exec_module(module)
    data = Path(config["data"]) if config.get("data") else None
    if hasattr(module, "load"):
        model = module.load(checkpoint, data, torch.device(device))
        if hasattr(model, "__enter__"):
            model = stack.enter_context(model)
        params = module.parameters(model)
    else:
        class LazyWeights(dict):
            def __missing__(self, key):
                self[key] = checkpoint.tensor(key).to(device)
                return self[key]
        params = model = LazyWeights()
    targets = {e["tensor"] for edits in config["edits"].values() for e in edits}
    for key in targets:
        ref, actual = checkpoint.tensor(key), params[key]
        require(actual.device == torch.device(device) and ref.dtype == actual.dtype and
                ref.shape == actual.shape and torch.equal(ref, actual.detach().cpu()), f"Loaded parameter mismatch at {key}")

    for seed in job["seeds"]:
        started = time.monotonic()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        order = sorted(config["edits"])
        random.Random(seed).shuffle(order)
        results, audits = {}, {}
        for name in ["base", *order, "base"]:
            seed_all(seed)
            with intervene(params, config["edits"].get(name, []), aux) as audit:
                row = normalize(module.score(model, seed), plan)
            if results:
                baseline = results["base"]
                require(row["metrics"].keys() == baseline["metrics"].keys(), f"Metric mismatch at {name}")
                require(row["items"].keys() == baseline["items"].keys(), f"Unpaired panel items at {name}")
                if name == "base":
                    require(row == baseline, f"Baseline drift after restoration at seed {seed}")
            results[name] = row
            audits[name] = audit
        record = {"seed": seed, "fingerprint": checksum(config), "hardware": hardware,
                  "order": order, "results": results, "audit": audits, "restored": True,
                  "seconds": time.monotonic() - started,
                  "peakAllocated": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None}
        write_record(Path(job["directory"]) / "units" / f"{seed}.json", record)
        print(f"  {job['device']}  seed {seed}  restored  {record['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    task = json.load(sys.stdin)
    groups = {}
    for seed in task["seeds"]:
        groups.setdefault(task["config"]["sources"][str(seed)], []).append(seed)
    for seeds in groups.values():
        with contextlib.ExitStack() as resources:
            work({**task, "seeds": seeds}, resources)
