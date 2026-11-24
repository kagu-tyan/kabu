"""Immutable explicit research partition manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_partition_manifest(path: Path) -> dict[str, Path]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError("Unsupported partition manifest")
    out = {}
    for role in ("research", "selection", "final"):
        entry = payload["partitions"][role]
        for kind in ("dataset", "candles"):
            candidate = (path.parent / entry[kind]).resolve()
            if not candidate.is_file() or file_sha256(candidate) != entry[f"{kind}_sha256"]:
                raise ValueError(f"Missing or changed immutable partition: {candidate}")
            out[f"{role}_{kind}"] = candidate
    return out
