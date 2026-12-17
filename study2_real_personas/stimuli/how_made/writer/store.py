"""Stage cache of the memory writer.

Every stage output lives at how_made/runs/_cache/<stage>/<key>/, where key = sha256(stage name, stage code version,
stage options, upstream stage key, hashes of every prompt and input file the stage reads). The same inputs give the
same key, so changing one option re-runs only that stage and the ones after it. The model stages write partial.jsonl
as they go, so an interrupted run resumes instead of paying again. The cache holds decoded survey records keyed by CES
case id; git ignores runs/.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

HOW_MADE = Path(__file__).resolve().parents[1]
RUNS = HOW_MADE / "runs"
CACHE = RUNS / "_cache"


def file_hash(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def stage_key(stage: str, version: str, options: dict, upstream: str | None,
              files: list[Path]) -> tuple[str, dict]:
    payload = {"stage": stage, "code_version": version, "options": options, "upstream": upstream,
               "files": {Path(f).relative_to(HOW_MADE).as_posix(): file_hash(f) for f in files}}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return key[:12], payload


def _dir(stage: str, key: str) -> Path:
    return CACHE / stage / key


def load(stage: str, key: str) -> list[dict] | None:
    p = _dir(stage, key) / "output.jsonl"
    return [json.loads(line) for line in p.open()] if p.exists() else None


def load_partial(stage: str, key: str) -> dict[str, dict]:
    p = _dir(stage, key) / "partial.jsonl"
    if not p.exists():
        return {}
    return {r["persona_id"]: r for r in (json.loads(line) for line in p.open())}


def append_partial(stage: str, key: str, rec: dict) -> None:
    d = _dir(stage, key)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "partial.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def save(stage: str, key: str, payload: dict, records: list[dict], meta: dict) -> None:
    d = _dir(stage, key)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "output.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
    (d / "meta.json").write_text(json.dumps({"key": key, "inputs": payload,
                                             "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta},
                                            indent=2, default=str))
    part = d / "partial.jsonl"
    if part.exists():
        part.unlink()
