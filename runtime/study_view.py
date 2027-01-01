"""Deterministic, offline study exports."""
import csv
from io import StringIO
from pathlib import Path

from study_io import canonical


def csv_rows(config, records):
    out = StringIO(newline="")
    table = csv.writer(out, lineterminator="\n")
    names = sorted(config["edits"])
    metrics = sorted(records[0]["results"]["base"]["metrics"])
    table.writerow(["seed", "device", "candidate", "metric", "baseline", "score", "delta"])
    for record in records:
        baseline = record["results"]["base"]["metrics"]
        for name in names:
            for metric in metrics:
                value = record["results"][name]["metrics"][metric]
                table.writerow([record["seed"], record["hardware"]["device"], name, metric, baseline[metric],
                                value, value - baseline[metric]])
    return out.getvalue()


def render(config, report, records):
    data = {"plan": config["plan"], "report": report, "units": [
        {key: record[key] for key in ("seed", "hardware", "results", "audit", "seconds", "peakAllocated")}
        for record in records]}
    text = canonical(data).decode().replace("<", "\\u003c")
    return Path(__file__).with_name("study.html").read_text().replace("/*STUDY_DATA*/", text)
