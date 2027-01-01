"""Explicit parameter interventions. All indices address stored tensor axes."""
from contextlib import contextmanager
import math
import re

import torch

from checkpoint import EDITABLE, indices, number


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value),
            f"Invalid identifier {value!r}")
    return value


def axis_index(axis, rank):
    require(type(axis) is int and 0 <= axis < rank, f"Expected a valid axis for rank {rank}")
    return axis


def selection(spec, shape):
    selectors = spec.keys() & {"head", "slice", "index"}
    require(len(selectors) <= 1, "Choose a head, slice or scalar index")
    if "index" in spec:
        return indices(shape, spec["index"]), []
    if not selectors:
        return (), shape
    key = next(iter(selectors))
    sel = spec[key]
    fields = {"axis", "count", "index"} if key == "head" else {"axis", "start", "stop"}
    require(isinstance(sel, dict) and sel.keys() == fields and all(type(v) is int for v in sel.values()),
            f"Invalid {key} specification")
    axis = axis_index(sel["axis"], len(shape))
    n = shape[axis]
    if key == "head":
        count, index = sel["count"], sel["index"]
        require(0 <= index < count and n % count == 0, f"Invalid head or uneven partition on axis {axis}")
        start, stop = index * (n // count), (index + 1) * (n // count)
    else:
        start, stop = sel["start"], sel["stop"]
    require(0 <= start < stop <= n, f"Empty or out-of-bounds {key}")
    view = list(shape)
    view[axis] = stop - start
    return (slice(None),) * axis + (slice(start, stop),), view


def matrix(value, aux):
    if isinstance(value, str):
        require(aux is not None, f"Supply --aux for matrix {value}")
        m = aux.tensor(value)
        require(m.is_floating_point(), "Auxiliary matrices must use floating-point storage")
    else:
        require(isinstance(value, list) and value and all(isinstance(r, list) and all(map(number, r)) for r in value),
                "Expected a finite matrix or an auxiliary tensor name")
        m = torch.tensor(value, dtype=torch.float64)
    require(m.ndim == 2 and m.numel() and torch.isfinite(m).all(), "Invalid matrix")
    return m


def directions(edit, aux, width):
    if "randomRank" in edit:
        rank, seed = edit["randomRank"], edit.get("seed")
        require(type(rank) is int and 0 < rank <= width and type(seed) is int and 0 <= seed < 2**31,
                "Random controls need a valid randomRank and seed")
        raw = torch.randn(rank, width, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    else:
        raw = matrix(edit["basis"], aux).double()
    require(raw.shape[1] == width and raw.shape[0] <= width, "Basis rows must span the selected axis width")
    require(torch.linalg.matrix_rank(raw).item() == raw.shape[0], "Projection directions are linearly dependent")
    return torch.linalg.qr(raw.T, mode="reduced").Q.contiguous()


def resolve(plan, checkpoint, aux):
    seen = {"base"}
    candidates = {}
    operands = {"zero": set(), "scale": {"factor"}, "set": {"value"},
                "project_out": {"axis", "basis"}, "low_rank": {"left", "right", "factor"},
                "replace": {"from"}}
    for variant in plan["candidates"]:
        require(isinstance(variant, dict) and set(variant) == {"id", "edits"}, "Expected candidate id and edits")
        name = identifier(variant["id"])
        require(name not in seen, f"Duplicate or reserved candidate {name}")
        seen.add(name)
        edits = variant["edits"]
        require(isinstance(edits, list) and edits, f"Empty edits in {name}")
        expanded = []
        for spec in edits:
            require(isinstance(spec, dict) and isinstance(spec.get("op"), str), "Each edit needs an operation")
            op = spec["op"]
            require(op in operands, f"Unknown operation {op}")
            keys = operands[op]
            if op == "project_out" and "randomRank" in spec:
                keys = {"axis", "randomRank", "seed"}
            require(set(spec) - {"op", "tensor", "prefix", "index", "head", "slice"} == keys,
                    f"Expected parameters {sorted(keys)} for {op}")
            require(("tensor" in spec) != ("prefix" in spec), "Supply exactly one tensor or prefix")
            if "prefix" in spec:
                prefix = spec["prefix"]
                require(isinstance(prefix, str) and prefix.endswith((".", "/")), "Terminate layer prefixes with . or /")
                names = sorted(k for k in checkpoint.shapes if k.startswith(prefix) and checkpoint.dtypes[k] in EDITABLE)
                require(names, f"No editable tensors under {prefix}")
            else:
                names = [spec["tensor"]]
            for tensor in names:
                require(checkpoint.dtypes.get(tensor) in EDITABLE, f"Missing or non-editable tensor {tensor}")
                shape = checkpoint.shapes[tensor]
                _, size = selection(spec, shape)
                require(math.prod(size) > 0, f"Empty selection in {tensor}")
                if op == "set":
                    require("index" in spec and number(spec["value"]), "set requires an index and finite value")
                if op in ("scale", "low_rank"):
                    require(number(spec["factor"]), "Expected a finite factor")
                if op == "project_out":
                    directions(spec, aux, size[axis_index(spec["axis"], len(size))])
                if op == "low_rank":
                    a, b = matrix(spec["left"], aux), matrix(spec["right"], aux)
                    require(a.size(1) == b.size(0) and [a.size(0), b.size(1)] == size,
                            "Low-rank factors do not match the selected matrix")
                if op == "replace":
                    require(aux is not None and aux.dtypes.get(spec["from"]) in EDITABLE and
                            aux.shapes[spec["from"]] == size, "Replacement requires a matching auxiliary tensor")
                expanded.append({**{k: v for k, v in spec.items() if k != "prefix"}, "tensor": tensor,
                                 "shape": shape, "selected": size, "dtype": checkpoint.dtypes[tensor]})
        candidates[name] = expanded
    return candidates


def transformed(x, edit, aux):
    op = edit["op"]
    if op == "zero":
        return torch.zeros_like(x)
    if op == "set":
        return torch.full_like(x, edit["value"])
    if op == "replace":
        return aux.tensor(edit["from"]).to(x)
    y = x if x.dtype == torch.float64 else x.float()
    if op == "scale":
        return (y * edit["factor"]).to(x)
    if op == "low_rank":
        left, right = (matrix(edit[k], aux).to(y) for k in ("left", "right"))
        return torch.addmm(y, left, right, alpha=edit["factor"]).to(x)
    axis = edit["axis"]
    z = y.movedim(axis, -1)
    q = directions(edit, aux, z.size(-1)).to(y)
    return (z - (z @ q) @ q.T).movedim(-1, axis).to(x)


@contextmanager
def intervene(parameters, edits, aux=None):
    """Snapshot the selected slices, compose edits in order and undo in reverse."""
    undo, audit = [], []
    with torch.no_grad():
        try:
            for edit in edits:
                name = edit["tensor"]
                tensor = parameters[name]
                require(list(tensor.shape) == edit["shape"] and tensor.is_floating_point(), f"Model mismatch at {name}")
                view = tensor[selection(edit, list(tensor.shape))[0]]
                old = view.clone()
                new = transformed(view, edit, aux)
                require(torch.isfinite(old).all() and torch.isfinite(new).all(), f"Non-finite intervention at {name}")
                undo.append((view, old))
                view.copy_(new)
                changed = int((view != old).sum())
                delta = view - old if view.element_size() >= 4 else view.float() - old.float()
                norm = float(torch.linalg.vector_norm(delta, dtype=torch.float64))
                del delta, new
                require(math.isfinite(norm), f"Non-finite change norm at {name}")
                audit.append({"tensor": name, "elements": view.numel(), "changed": changed, "l2": norm})
            require(not edits or any(e["changed"] for e in audit), "Intervention leaves every selected value unchanged")
            yield audit
        finally:
            for view, old in reversed(undo):
                view.copy_(old)
                require(torch.equal(view, old), "Parameter restoration failed")
