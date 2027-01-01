"""Shape-aware, lazy access to a single safetensors checkpoint."""
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open

EDITABLE = {"F16", "BF16", "F32", "F64"}
READ_LIMIT = 4096


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def shards(path):
    """Resolve a local safetensors index strictly within its directory."""
    if not path.name.endswith(".safetensors.index.json"):
        return {path: None}
    index = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a safetensors index with a non-empty weight_map")
    parts = {}
    for key, filename in mapping.items():
        if not isinstance(filename, str) or not filename.endswith(".safetensors") or Path(filename).name != filename:
            raise ValueError("Only sibling safetensors shards are supported")
        file = path.parent / filename
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Missing or linked shard {filename}")
        parts.setdefault(file, set()).add(key)
    return parts


def indices(shape, index, *, prefix=False):
    if not isinstance(index, list) or len(index) > len(shape) or (not prefix and len(index) != len(shape)):
        raise ValueError(f"Expected {'at most ' if prefix else ''}{len(shape)} indices for shape {shape}")
    for axis, (i, size) in enumerate(zip(index, shape)):
        if type(i) is not int or not 0 <= i < size:
            raise ValueError(f"Index {i} is out of bounds on axis {axis} of shape {shape}")
    return tuple(index)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


class Checkpoint:
    def __init__(self, path: Path):
        self.path = path
        self.files = {}
        self.shapes = {}
        self.dtypes = {}
        for part, names in shards(path).items():
            file = safe_open(part, framework="pt", device="cpu")
            if names is not None and set(file.keys()) != names:
                raise ValueError(f"Shard contents disagree with weight_map for {part.name}")
            for name in file.keys():
                view = file.get_slice(name)
                self.files[name] = file
                self.shapes[name] = view.get_shape()
                self.dtypes[name] = view.get_dtype()
        if not self.shapes:
            raise ValueError("The checkpoint contains no tensors")

    def describe(self, offset=0, limit=50, prefix=""):
        keys = [k for k in self.shapes if k.startswith(prefix)]
        page = keys[offset:] if limit is None else keys[offset:offset + limit]
        end = offset + len(page)
        return {
            "tensors": {k: self.shapes[k] for k in page},
            "dtypes": {k: self.dtypes[k] for k in page},
            "totalTensors": len(keys),
            "nextOffset": end if end < len(keys) else None,
        }

    def tensor(self, name):
        if not isinstance(name, str) or name not in self.shapes:
            raise ValueError(f"Unknown tensor {name!r}. Use weights.inspect({{}}) to list names.")
        return self.files[name].get_tensor(name)

    def read(self, tensor, index=None, offset=None, limit=None):
        values = self.tensor(tensor)
        if index is not None:
            values = values[indices(self.shapes[tensor], index, prefix=True)]
        if offset is not None or limit is not None:
            start = offset or 0
            if start < 0 or start > values.numel() or (limit is not None and not 1 <= limit <= READ_LIMIT):
                raise ValueError(f"Invalid flat read range. Use limit 1..{READ_LIMIT}.")
            values = values.view(-1)[start:start + (limit or READ_LIMIT)]
        if values.numel() > READ_LIMIT or (values.numel() == 0 and sum(values.shape) > READ_LIMIT):
            raise ValueError(f"Use an index prefix or offset and limit to read up to {READ_LIMIT} values at a time")
        return values.tolist()

    def patch(self, args):
        if not isinstance(args, dict) or set(args) - {"tensor", "index", "value", "before"}:
            raise ValueError("Expected one scalar patch with tensor, index and value")
        name = args.get("tensor")
        tensor = self.tensor(name)
        if self.dtypes[name] not in EDITABLE:
            raise ValueError(f"{name} is read-only. Edits support F16, BF16, F32 and F64.")
        loc = indices(self.shapes[name], args.get("index"))
        before = tensor[loc].item()
        expected = args.get("before", before)
        if not number(expected) or expected != before:
            raise ValueError("Patch does not match a finite starting value")
        if not number(args.get("value")):
            raise ValueError("Expected a finite numeric value")
        value = torch.tensor(float(args["value"]), dtype=tensor.dtype).item()
        if not math.isfinite(value):
            raise ValueError(f"Value overflows {self.dtypes[name]}")
        if value == before:
            raise ValueError("Patch does not change a weight")
        return {"tensor": name, "index": list(loc), "before": before, "value": value}

    def save(self, diff, output):
        if self.path.name.endswith(".index.json"):
            raise ValueError("Sharded models support inspect and study only")
        # The library validated the file on open. Preserve its exact header, metadata
        # and untouched bytes, including tensors PyTorch cannot materialize.
        name, loc = diff["tensor"], tuple(diff["index"])
        tensor = self.tensor(name)
        if sys.byteorder != "little":
            raise RuntimeError("Checkpoint writes require a little-endian host")
        with self.path.open("rb") as source:
            size = int.from_bytes(source.read(8), "little")
            entry = json.loads(source.read(size))[name]
        start, end = entry["data_offsets"]
        width = tensor.element_size()
        if entry["shape"] != list(tensor.shape) or end - start != tensor.numel() * width:
            raise ValueError("The saved layout no longer matches the tensor")
        element = sum(i * stride for i, stride in zip(loc, tensor.stride()))
        position = 8 + size + start + element * width
        data = torch.tensor([diff["value"]], dtype=tensor.dtype).view(torch.uint8).numpy().tobytes()
        tmp = output.with_suffix(".tmp")
        try:
            shutil.copyfile(self.path, tmp)
            with tmp.open("r+b") as stream:
                stream.seek(position)
                stream.write(data)
            with safe_open(tmp, framework="pt") as check:
                if check.get_tensor(name)[loc].item() != diff["value"]:
                    raise RuntimeError("Saved weight does not match the verified edit")
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
