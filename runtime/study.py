"""Run paired intervention studies with restartable per-unit records."""
import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch

from checkpoint import Checkpoint, shards, unique_keys
from interventions import require, resolve
from study_io import checksum, digest, publish, read_record, write_record
from study_stats import contrasts, summarize, validate
from study_view import render, csv_rows


def file_list(path):
    return {path, *shards(path).keys()}


def fingerprints(files):
    return {str(path): digest(path) for path in sorted(files)}


def plan_config(args):
    plan = json.loads(args.plan.read_bytes(), object_pairs_hook=unique_keys)
    files = {args.plan, args.scorer, *args.track}
    if args.program:
        require("candidates" not in plan, "Use candidates in the plan or supply --program, not both")
        generated = json.load(sys.stdin)
        require(generated["source"] == args.program.read_text(), "Code Mode program has changed")
        plan["candidates"] = generated["result"]
        files.add(args.program)
    if args.aux:
        files.update(file_list(args.aux))
    if args.data:
        files.add(args.data)
    validate(plan)
    aux = Checkpoint(args.aux) if args.aux else None
    sources = {str(s): str(args.base).replace("{seed}", str(s)) for s in plan["seeds"]}
    edits = None
    for path in dict.fromkeys(sources.values()):
        file = Path(path)
        files.update(file_list(file))
        resolved = resolve(plan, Checkpoint(file), aux)
        require(edits is None or edits == resolved, "Intervention layout differs across checkpoints")
        edits = resolved
    contrasts(plan, edits)
    require(args.scorer.suffix == ".py", "Study scorers must be trusted Python files")
    python = Path(os.environ.get("HEAVILY_EVALUATOR_PYTHON") or sys.executable).absolute()
    engine = {p.name: digest(p) for p in (HERE / "checkpoint.py", HERE / "interventions.py",
              *sorted(HERE.glob("study*.py")), HERE / "study.html")}
    engine["study.ts"] = digest(HERE.parent / "src/study.ts")
    if args.program:
        for name in ("worker.ts", "sandbox.ts", "runtime.ts"):
            engine[name] = digest(HERE.parent / "src" / name)
    return {"version": 1, "plan": plan, "inputs": fingerprints(files), "edits": edits,
            "sources": sources, "scorer": str(args.scorer), "aux": str(args.aux) if args.aux else None,
            "data": str(args.data) if args.data else None, "engine": engine, "python": str(python),
            "pythonHash": digest(python), "numpy": np.__version__, "torch": str(torch.__version__),
            "heavily": json.loads((HERE.parent / "package.json").read_bytes())["version"]}


def unit_records(directory, config):
    require(not (directory / "invalid").exists(), "Study inputs changed during execution. Start a new run.")
    records = []
    expected = checksum(config)
    for seed in config["plan"]["seeds"]:
        file = directory / "units" / f"{seed}.json"
        if file.exists():
            row = read_record(file)
            require(row["seed"] == seed and row["fingerprint"] == expected and row["restored"],
                    f"Invalid paired unit {seed}")
            records.append(row)
    return records


def worker_env(device):
    env = dict(os.environ)
    for key in ("OPENAI_API_KEY", "HEAVILY_API_KEY", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update(HEAVILY_STUDY_SITE=str(Path(torch.__file__).parent.parent),
               CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        index = int(device.split(":")[1])
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            ids = visible.split(",")
            require(index < len(ids) and ids[index] not in ("", "-1"), f"{device} outside CUDA_VISIBLE_DEVICES")
            env["CUDA_VISIBLE_DEVICES"] = ids[index]
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(index)
    return env


def run_slots(directory, config, args, remaining, lock):
    devices = args.devices.split(",")
    require(all(re.fullmatch("cpu|cuda:(0|[1-9][0-9]*)", d) for d in devices),
            "Devices must be comma-separated cpu or cuda:N slots")
    gpu = [worker_env(d)["CUDA_VISIBLE_DEVICES"] for d in devices if d != "cpu"]
    require(not gpu or "cpu" not in devices, "Choose a homogeneous CPU or CUDA worker pool")
    require(len(gpu) == len(set(gpu)), "Do not assign the same GPU twice")
    jobs = []
    try:
        for slot, device in enumerate(devices):
            seeds = remaining[slot::len(devices)]
            if not seeds:
                continue
            task = {"config": config, "seeds": seeds, "directory": str(directory), "slot": slot, "device": device}
            proc = subprocess.Popen([config["python"], "-I", "-u", "-B", HERE / "study_worker.py"],
                                    stdin=subprocess.PIPE, env=worker_env(device), start_new_session=True,
                                    pass_fds=(lock.fileno(),))
            jobs.append([proc, device, seeds, time.monotonic()])
            proc.stdin.write(json.dumps(task).encode())
            proc.stdin.close()
        while jobs:
            for job in jobs[:]:
                proc, device, seeds, start = job
                while seeds and (directory / "units" / f"{seeds[0]}.json").is_file():
                    seeds.pop(0)
                    job[3] = start = time.monotonic()
                code = proc.poll()
                if code is not None:
                    require(code == 0 and not seeds, f"Worker failed on {device}. Resume the same run after fixing the cause.")
                    jobs.remove(job)
                elif time.monotonic() - start > args.timeout:
                    raise TimeoutError(f"Worker timed out on {device}")
            if jobs:
                time.sleep(.1)
    finally:
        for proc, *_ in jobs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    pass


def aggregate(directory, config, records):
    environments = {(r["hardware"]["torch"], r["hardware"]["numpy"], r["hardware"]["python"],
                     r["hardware"].get("cuda"), r["hardware"].get("model")) for r in records}
    require(len(environments) == 1, "Unmatched worker runtimes or GPU models. Start a new study with consistent devices.")
    summary = summarize(config["plan"], records)
    return {"version": 1, "mode": "study", "name": config["plan"]["name"],
            "fingerprint": checksum(config), "records": [checksum(r) for r in records], "summary": summary}


def show_report(report):
    summary = report["summary"]
    print(f"{summary['units']} paired units  ·  {summary['metric']}  ·  positive gain favors the intervention")
    for name, stat in summary["contrasts"].items():
        ci = stat["interval"]
        interval = f"[{ci[0]:+.5g}, {ci[1]:+.5g}]" if ci else "n/a"
        p = f"{stat['pHolm']:.4g}" if ci else "n/a"
        print(f"  {name:20}  {stat['mean']:+.5g}  95% CI {interval}  Holm p {p}  {stat['decision']}")


def check_inputs(config):
    require(fingerprints([Path(p) for p in config["inputs"]]) == config["inputs"], "Study inputs have changed")


def verify(directory, inputs):
    config = read_record(directory / "manifest.json")
    records = unit_records(directory, config)
    print(f"{len(records)}/{len(config['plan']['seeds'])} complete  ·  {directory}")
    if inputs:
        check_inputs(config)
    report = aggregate(directory, config, records)
    require(json.loads((directory / "report.json").read_bytes()) == report, "Recorded analysis differs")
    require((directory / "report.html").read_text() == render(config, report, records) and
            (directory / "effects.csv").read_text() == csv_rows(config, records), "Exported results differ")
    show_report(report)
    print("Verified unit checksums, statistics and reports.")


def main():
    parser = argparse.ArgumentParser(prog="heavily study", description=__doc__, allow_abbrev=False)
    parser.add_argument("action", metavar="PLAN.json | verify | status")
    parser.add_argument("run", nargs="?", metavar="RUN")
    for key, help_text in (("base", "Single checkpoint or .safetensors.index.json"),
                           ("scorer", "Trusted Python module implementing score(model, seed)"),
                           ("aux", "Auxiliary bases, low-rank factors or donor weights"),
                           ("data", "Scorer dataset"), ("program", "Code Mode candidate generator")):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), help=help_text)
    parser.add_argument("--track", type=lambda s: Path(s).resolve(), action="append", default=[], help="Hash another input file")
    parser.add_argument("--output", type=Path, default=Path(os.environ["HEAVILY_RUNS"]))
    parser.add_argument("--devices", default="cpu", help="cpu,cpu or cuda:0,cuda:1")
    parser.add_argument("--timeout", type=int, default=1800, help="Maximum seconds per paired unit")
    parser.add_argument("--resume", metavar="RUN")
    parser.add_argument("--prepare", action="store_true", help="Freeze plan and input hashes without running the scorer")
    parser.add_argument("--max-units", type=int, help="Pause after this many additional paired units")
    parser.add_argument("--inputs", action="store_true", help="Also rehash original files during verify")
    args = parser.parse_args()
    output = args.output.resolve()

    def find(name):
        return Path(name).resolve() if Path(name).is_dir() else output / name

    if args.action in ("verify", "status"):
        require(args.run, "Supply a run ID or directory")
        directory = find(args.run)
        if args.action == "verify":
            return verify(directory, args.inputs)
        config = read_record(directory / "manifest.json")
        done = unit_records(directory, config)
        print(f"{len(done)}/{len(config['plan']['seeds'])} complete  ·  {directory}")
        return
    require(args.base and args.scorer and not args.run and not args.inputs, "Supply PLAN.json --base FILE --scorer FILE")
    require(args.timeout > 0 and (args.max_units is None or args.max_units > 0), "Timeout and unit limit must be positive")
    args.plan = Path(args.action).resolve()
    torch.set_num_threads(1)
    config = plan_config(args)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = find(args.resume) if args.resume else Path(tempfile.mkdtemp(prefix="study-", dir=output))
    print("Study  " + str(directory), flush=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "manifest.json"
        if args.resume:
            require(read_record(path) == config, "Resume refused. Study plan, inputs or runtime changed.")
        else:
            (directory / "units").mkdir()
            write_record(path, config)
        if args.prepare:
            print(f"Prepared {checksum(config)}. Repeat with --resume {directory.name} to run.")
            return
        seeds = config["plan"]["seeds"]
        done = {r["seed"] for r in unit_records(directory, config)}
        remaining = [s for s in seeds if s not in done]
        if remaining:
            run_slots(directory, config, args, remaining[:args.max_units], lock)
        try:
            check_inputs(config)
        except (ValueError, OSError):
            publish(directory / "invalid", "Input file changed during execution. Do not reuse these units.\n")
            raise
        rows = unit_records(directory, config)
        if len(rows) < len(seeds):
            print(f"Paused after {len(rows)}/{len(seeds)} units. Repeat with --resume {directory.name}")
            return
        report = aggregate(directory, config, rows)
        publish(directory / "effects.csv", csv_rows(config, rows))
        publish(directory / "report.html", render(config, report, rows))
        publish(directory / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        show_report(report)
        print("Report  " + str(directory / "report.html"))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Completed units remain available for resume.")
    except Exception as error:
        sys.exit(f"Study failed. {error}")
