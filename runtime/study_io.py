"""Canonical run records, atomic publication and content hashing."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def checksum(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def digest(path):
    if not path.is_file():
        raise ValueError(f"Missing regular file {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data.encode() if isinstance(data, str) else data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        tmp.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def write_record(path, data):
    publish(path, json.dumps({"sha256": checksum(data), "data": data}, indent=2, allow_nan=False) + "\n")


def read_record(path):
    doc = json.loads(path.read_bytes())
    if checksum(doc["data"]) != doc["sha256"]:
        raise ValueError(f"Checksum mismatch in {path.name}")
    return doc["data"]
