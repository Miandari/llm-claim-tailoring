"""Write the memories of one recipe: sample -> plan -> fill -> requests -> assemble (stages.py).

    python -m study2_real_personas.stimuli.how_made.writer.run study2_real_personas/stimuli/how_made/recipes/<name>.yaml

A record of how the Study 2 memories were written, not a step of the analysis: it needs the CES 2024 file
($CES_2024_CSV), the people's CES case ids in the recipe (the released recipes list study ids instead; the case ids are
in stimuli/ces_records.csv) and paid calls to the writer models (OPENAI_API_KEY / OPENROUTER_API_KEY). The memories the
paper used are in study2_real_personas/stimuli/memories.csv; the edits made after writing are in how_made/changes.csv.

A stage whose cache key already exists is loaded, not run again (store.py). Output:
study2_real_personas/output/stimuli/written/<recipe>/personas.jsonl, one record per person with the survey record
(decoded), the plan, the filled details and the memory lines (keep it private, it holds survey answers); and
manifest.json, the recipe, seed and each stage's cache key and options.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import yaml

from . import stages as S, store

OUT = store.HOW_MADE.parents[1] / "output" / "stimuli" / "written"


async def main(cfg_path: Path) -> None:
    cfg = yaml.safe_load(cfg_path.read_text())
    seed, opts = cfg["seed"], cfg["stages"]
    man = {"recipe": cfg["recipe"], "seed": seed, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": {}}

    async def stage(name, upstream, files, fn):
        """Load the stage's records from the cache, or run fn(key) and cache them."""
        k, payload = store.stage_key(name, S.STAGE_VERSION[name], {**opts[name], "seed": seed}, upstream, files)
        man["stages"][name] = {"key": k, "options": opts[name], "upstream": upstream, "files": payload["files"]}
        recs = store.load(name, k)
        if recs is None:
            print(f"[{name}] running (key {k})", flush=True)
            t0 = time.time()
            recs = await fn(k) if asyncio.iscoroutinefunction(fn) else fn(k)
            use = [r.get("usage") for r in recs if r.get("usage")]
            store.save(name, k, payload, recs, {"n": len(recs), "seconds": round(time.time() - t0, 1),
                                                "tokens_in": sum(u["in"] for u in use),
                                                "tokens_out": sum(u["out"] for u in use)})
        else:
            print(f"[{name}] cached (key {k})", flush=True)
        return k, recs

    k_s, sample = await stage("sample", None, [], lambda k: S.run_sample(opts["sample"], seed))
    k_p, plans = await stage("plan", k_s, [], lambda k: S.run_plan(opts["plan"], seed, sample))

    async def fill_fn(k):
        return await S.run_fill(opts["fill"], seed, sample, plans, k)
    o = opts["fill"]
    k_f, fills = await stage("fill", k_p, [S.prompt_file(o["prompt"]), S.config_file(o["avoid_topics"])], fill_fn)

    async def requests_fn(k):
        return await S.run_requests(opts["requests"], seed, sample, plans, fills, k)
    o = opts["requests"]
    files = [S.prompt_file(o["prompt"]), S.config_file(o["priors"]), S.config_file(o["avoid_topics"])]
    if o.get("inspiration"):
        files.append(S.config_file(o["inspiration"]["bank"]))
    k_r, reqs = await stage("requests", k_f, files, requests_fn)
    o = opts["assemble"]
    _, asm = await stage("assemble", k_r, [S.config_file(o["polish"])] if o.get("polish") else [],
                         lambda k: S.run_assemble(o, seed, sample, plans, fills, reqs))

    by = lambda recs: {r["persona_id"]: r for r in recs}  # noqa: E731
    pl, fi, am = by(plans), by(fills), by(asm)
    out = OUT / cfg["recipe"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "personas.jsonl").open("w") as fh:
        for p in sample:
            if p["persona_id"] in am:
                fh.write(json.dumps({**p, "plan": pl[p["persona_id"]], "fill": fi[p["persona_id"]]["fill"],
                                     "lines": am[p["persona_id"]]["lines"]}, default=str) + "\n")
    (out / "manifest.json").write_text(json.dumps({**man, "recipe_file": cfg_path.name}, indent=2, default=str))
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe", type=Path)
    asyncio.run(main(ap.parse_args().recipe.resolve()))
