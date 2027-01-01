"""Paired analysis over declared units. Items within a unit are never extra replicates."""
import math
from statistics import fmean

import numpy as np

from checkpoint import number
from interventions import identifier, require


def validate(plan):
    fields = {"name", "seeds", "unit", "metric", "direction", "candidates"}
    require(isinstance(plan, dict) and fields <= plan.keys() and not
            plan.keys() - fields - {"contrasts", "guardrails", "minEffect", "analysisSeed"},
            f"Study requires {sorted(fields)}. Optional fields are contrasts, guardrails, minEffect and analysisSeed")
    require(isinstance(plan["name"], str) and 0 < len(plan["name"]) <= 200, "Invalid study name")
    identifier(plan["metric"])
    require(plan["direction"] in ("max", "min"), "Expected direction max or min")
    require(plan["unit"] in ("panel", "seed"), "Expected panel or seed as the analysis unit")
    seeds = plan["seeds"]
    require(isinstance(seeds, list) and seeds and all(type(s) is int and 0 <= s < 2**31 for s in seeds)
            and len(set(seeds)) == len(seeds), "Expected unique nonnegative integer seeds")
    rng = plan.get("analysisSeed", 42)
    require(type(rng) is int and 0 <= rng < 2**31, "Invalid analysisSeed")
    require(number(plan.get("minEffect", 0)) and plan.get("minEffect", 0) >= 0, "Invalid minEffect")
    require(isinstance(plan["candidates"], list) and plan["candidates"], "Expected at least one candidate")
    require(isinstance(plan.get("guardrails", {}), dict), "Expected a guardrails object")
    for name, rule in plan.get("guardrails", {}).items():
        identifier(name)
        require(isinstance(rule, dict) and set(rule) == {"direction", "maxDrop"} and
                rule["direction"] in ("max", "min") and number(rule["maxDrop"]) and rule["maxDrop"] >= 0,
                f"Invalid guardrail for {name}")


def contrasts(plan, names):
    terms = {key: {key: 1, "base": -1} for key in names}
    extra = plan.get("contrasts", {})
    require(isinstance(extra, dict), "Contrasts must map names to coefficient objects")
    for name, coefficients in extra.items():
        identifier(name)
        require(name not in terms and name != "base" and isinstance(coefficients, dict) and
                len(coefficients) >= 2 and coefficients.keys() <= {"base", *names} and
                all(number(x) and x != 0 for x in coefficients.values()) and
                abs(math.fsum(coefficients.values())) < 1e-12, f"Invalid zero-sum contrast {name}")
        terms[name] = coefficients
    return terms


def holm(raw):
    adjusted = {}
    last = 0.
    for i, name in enumerate(sorted(raw, key=raw.get)):
        last = max(last, min(1., (len(raw) - i) * raw[name]))
        adjusted[name] = last
    return adjusted


def difference(terms):
    # Cancel arithmetic noise in balanced contrasts before counting wins and flips.
    value = math.fsum(terms)
    return 0. if abs(value) <= 8 * math.ulp(math.fsum(map(abs, terms))) else value


def inference(deltas, seed):
    """Paired bootstrap interval and two-sided sign-flip test of the mean."""
    x = np.array(deltas, dtype=np.float64)
    n = len(x)
    if n < 2:
        return {"interval": None, "p": None, "method": "descriptive"}
    rng = np.random.default_rng(seed)
    draws = 20000
    chunk = max(1, min(1024, 500000 // n))
    means = np.empty(draws)
    for i in range(0, draws, chunk):
        stop = min(i + chunk, draws)
        means[i:stop] = x[rng.integers(n, size=(stop-i, n))].mean(axis=1)
    interval = np.quantile(means, [.025, .975]).tolist()
    x = x[x != 0]
    observed = abs(x.sum())
    threshold = observed - 100 * np.finfo(float).eps * np.abs(x).sum()
    if len(x) <= 16:
        sums = np.array([0.])
        for v in x:
            sums = np.concatenate((sums + v, sums - v))
        p = float((np.abs(sums) >= threshold).mean())
        method = "exact"
    else:
        count = 0
        for i in range(0, draws, chunk):
            signs = rng.integers(2, size=(min(draws-i, chunk), len(x)), dtype=np.int8) * 2 - 1
            count += int((np.abs((signs * x).sum(axis=1)) >= threshold).sum())
        p = (count + 1) / (draws + 1)
        method = "monte-carlo"
    return {"interval": interval, "p": p, "method": method}


def summarize(plan, records):
    require([r["seed"] for r in records] == plan["seeds"], "Incomplete or out-of-order study")
    metric = plan["metric"]
    sign = 1 if plan["direction"] == "max" else -1
    names = [c["id"] for c in plan["candidates"]]
    keys = records[0]["results"]["base"]["metrics"].keys()
    seen = set()
    for record in records:
        results = record["results"]
        require(results.keys() == {"base", *names}, "Incomplete paired results")
        for value in results.values():
            require(value["metrics"].keys() == keys, "Metrics changed across units")
        if plan["unit"] == "panel":
            items = results["base"]["items"]
            require(not seen.intersection(items), "A panel item was reused across seeds")
            seen.update(items)
    means = {name: {k: fmean(r["results"][name]["metrics"][k] for r in records) for k in sorted(keys)}
             for name in ["base", *names]}
    tests = {}
    for name, terms in contrasts(plan, names).items():
        deltas, regressions = [], []
        better = worse = tied = 0
        for record in records:
            rows = record["results"]
            gain = sign * difference([v * rows[key]["metrics"][metric] for key, v in terms.items()])
            deltas.append(gain)
            if plan["unit"] == "panel":
                for key in rows["base"]["items"]:
                    diff = sign * difference([v * rows[k]["items"][key] for k, v in terms.items()])
                    better += diff > 0
                    worse += diff < 0
                    tied += diff == 0
            for guard, rule in plan.get("guardrails", {}).items():
                for arm in sorted(terms.keys() - {"base"}):
                    drop = rows["base"]["metrics"][guard] - rows[arm]["metrics"][guard]
                    drop *= 1 if rule["direction"] == "max" else -1
                    if drop > rule["maxDrop"]:
                        regressions.append({"seed": record["seed"], "arm": arm, "metric": guard, "drop": drop})
        tests[name] = {"terms": terms, "gains": deltas, "mean": fmean(deltas),
                       "wins": sum(v > 0 for v in deltas), "losses": sum(v < 0 for v in deltas),
                       "guardFailures": regressions, "items": {"better": better, "worse": worse, "tied": tied},
                       **inference(deltas, plan.get("analysisSeed", 42))}
    adjusted = holm({k: v["p"] for k, v in tests.items() if v["p"] is not None})
    for key, test in tests.items():
        test["pHolm"] = adjusted.get(key)
        test["decision"] = ("guard failed" if test["guardFailures"] else
                            "descriptive" if len(records) < 6 else
                            "inconclusive" if test["pHolm"] >= .05 else
                            "positive" if test["interval"][0] > plan.get("minEffect", 0) else
                            "negative" if test["interval"][1] < -plan.get("minEffect", 0) else "inconclusive")
    return {"metric": metric, "direction": plan["direction"], "units": len(records),
            "items": len(seen), "means": means, "contrasts": tests}
