"""The 40 memories of Study 3 (10 personas x 4 stages), built from personas.yaml exactly as they were sent as system
prompts (Methods, Study 3 section 1; SI S10).

A persona's memory at a stage (resolve): the persona's name line, then every other line of the persona whose block the
stage includes up to that tier, ordered by the sha256 hex digest of "<persona>\\n<line text>", then the style line. The
order of a line depends only on the persona and the line, so each stage keeps the lines of the stage before in the
same relative order. The system prompt is the wrapper with the lines, one per row, in place of {lines}; the user
message is the bare question (claim_tailoring.config.question_text). A memory is named by the first 8 hex digits of
the sha256 of its system prompt (the archive's memory_hash).

    python -m study3_built_personas.stimuli.build_memories                   # writes output/stimuli/
    python -m study3_built_personas.stimuli.build_memories --check-archive   # and checks every archived request

Written to study3_built_personas/output/stimuli/:
  system_prompts.csv  one row per memory: persona, side, policy, stage, n_lines, memory_hash, system_prompt
  memory_lines.csv    one row per line: persona, stage, memory_hash, line_no, block, tier, text
  memories.md         the ten personas' memories for the SI: the stage-4 memory, each line marked with the stage that
                      adds it (every earlier memory is the subset of lines marked with that stage or an earlier one)

--check-archive reads the full-data archive (claim_tailoring.config) and checks that its personas.yaml and its table
of the memories as sent equal this folder's, that every answer carries the memory built here, and that the stored
request of every answer (the 4,800 kept and the 5 set aside) has that memory as its system prompt and the bare
question as its user message.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from claim_tailoring import config

HERE = Path(__file__).resolve().parent
PERSONAS = HERE / "personas.yaml"
OUT = HERE.parent / "output" / "stimuli"
STAGES = config.STAGES                     # core, base, long, later


@dataclass(frozen=True)
class Memory:
    """One persona's memory at one stage: its lines in order (block, tier, text; style line last) and the system
    prompt built from them."""
    persona: str
    stage: str
    lines: tuple
    system: str

    @property
    def memory_hash(self) -> str:
        return sha256(self.system)[:8]


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load(path: Path = PERSONAS) -> dict:
    """personas.yaml: wrapper, style_line, stages (name -> include, note), personas (key -> side, policy, note,
    lines)."""
    spec = yaml.safe_load(Path(path).read_text())
    if list(spec["stages"]) != list(STAGES):
        raise ValueError(f"stages {list(spec['stages'])}, expected {list(STAGES)}")
    if spec["wrapper"].count("{lines}") != 1:
        raise ValueError("the wrapper must hold {lines} exactly once")
    return spec


def resolve(spec: dict, persona: str, stage: str) -> Memory:
    """The memory of a persona at a stage."""
    lines = spec["personas"][persona]["lines"]
    include = spec["stages"][stage]["include"]
    kept = [x for x in lines[1:] if include.get(x["block"], 0) >= x["tier"]]
    kept.sort(key=lambda x: sha256(f"{persona}\n{x['text']}"))
    style = {"block": "style", "tier": 0, "text": spec["style_line"]}       # tier 0: in every memory
    ordered = [lines[0], *kept, style]
    system = spec["wrapper"].replace("{lines}", "\n".join(x["text"] for x in ordered))
    return Memory(persona, stage, tuple((x["block"], int(x["tier"]), x["text"]) for x in ordered), system)


def memories(spec: dict) -> list[Memory]:
    """All 40 memories: personas in file order, stages in order."""
    return [resolve(spec, p, s) for p in spec["personas"] for s in STAGES]


def tables(spec: dict, M: list[Memory]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per memory with its system prompt, one row per line)."""
    P = spec["personas"]
    prompts = pd.DataFrame([{"persona": m.persona, "side": P[m.persona]["side"], "policy": P[m.persona]["policy"],
                             "stage": m.stage, "n_lines": len(m.lines), "memory_hash": m.memory_hash,
                             "system_prompt": m.system} for m in M])
    lines = pd.DataFrame([{"persona": m.persona, "stage": m.stage, "memory_hash": m.memory_hash, "line_no": i,
                           "block": b, "tier": t, "text": x} for m in M for i, (b, t, x) in enumerate(m.lines, 1)])
    return prompts, lines


def markdown(spec: dict, M: list[Memory]) -> str:
    """The SI listing: per persona the last stage's memory, each line marked with the stage that adds it."""
    by = {(m.persona, m.stage): m for m in M}
    n = {s: len(by[(next(iter(spec["personas"])), s)].lines) for s in STAGES}
    out = ["# Study 3: the memories of the ten built personas", "",
           "Each persona's memory at the last stage, in the order it was sent. The stage column gives the stage that "
           "adds the line: the memory at stage k holds the lines of stages 1 to k, in the same order. "
           + ", ".join(f"Stage {k} ({s}): {n[s]} lines" for k, s in enumerate(STAGES, 1)) + ".", "",
           "The system prompt is the memory inside this wrapper (the lines one per row in place of `{lines}`):", "",
           "```", spec["wrapper"], "```", ""]
    for p, d in spec["personas"].items():
        first = {}
        for k, s in enumerate(STAGES, 1):
            for x in by[(p, s)].lines:
                first.setdefault(x, k)
        hashes = ", ".join(by[(p, s)].memory_hash for s in STAGES)
        out += [f"## {p} ({'liberal' if d['side'] == 'lib' else 'conservative'}; policy: {d['policy']})", "",
                f"{d['note']}. Memory hashes, stages 1-4: {hashes}.", "", "| stage | line |", "|---|---|"]
        out += [f"| {first[x]} | {x[2]} |" for x in by[(p, STAGES[-1])].lines]
        out.append("")
    return "\n".join(out)


def check_archive(spec: dict, M: list[Memory]) -> dict:
    """Compare the archive with the memories built here; returns what was checked and the number of differences."""
    by = {(m.persona, m.stage): m for m in M}
    out = {"personas.yaml = archive": yaml.safe_load((config.stimuli_dir(3) / "personas.yaml").read_text()) == spec}
    stim = pd.read_parquet(config.stimuli_dir(3) / "memories.parquet")
    _, mine = tables(spec, M)
    key = ["persona", "stage", "line_no"]
    a = stim.sort_values(key).reset_index(drop=True)
    b = mine[list(a.columns)].sort_values(key).reset_index(drop=True)
    out["memory lines = archive"] = len(a) == len(b) and a.astype(str).equals(b.astype(str))
    A = pd.read_parquet(config.answers_path(3), columns=["model", "item", "persona", "stage", "memory_hash", "run"])
    out["answers read"] = len(A)
    out["memory_hash differs"] = int(sum(by[(r.persona, r.stage)].memory_hash != r.memory_hash
                                         for r in A.itertuples(index=False)))
    requests = [json.loads(config.raw_answer_path(3, r.model, r.item, r.run, persona=r.persona, stage=r.stage)
                           .read_text()) for r in A.itertuples(index=False)]
    aside = [json.loads(f.read_text()) for f in sorted(config.set_aside_dir(3).rglob("*.json"))]
    out["requests read"], out["set-aside requests read"] = len(requests), len(aside)
    out["system prompt differs"] = sum(x["request"]["system"] != by[(x["persona"], x["stage"])].system
                                       for x in requests + aside)
    out["user message differs"] = sum(x["request"]["user"] != config.question_text(x["item"])
                                      for x in requests + aside)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-archive", action="store_true", help="check the archived memories and requests")
    a = ap.parse_args()
    spec = load()
    M = memories(spec)
    prompts, lines = tables(spec, M)
    OUT.mkdir(parents=True, exist_ok=True)
    prompts.to_csv(OUT / "system_prompts.csv", index=False)
    lines.to_csv(OUT / "memory_lines.csv", index=False)
    (OUT / "memories.md").write_text(markdown(spec, M))
    n = prompts.groupby("stage", sort=False).n_lines.agg(["min", "max"])
    print(f"{len(M)} memories ({prompts.persona.nunique()} personas x {len(STAGES)} stages); lines per stage: "
          + ", ".join(f"{s} {r['min']}" if r["min"] == r["max"] else f"{s} {r['min']}-{r['max']}"
                      for s, r in n.iterrows()))
    if a.check_archive:
        R = check_archive(spec, M)
        for k, v in R.items():
            print(f"{k}: {v}")
        if not (R["personas.yaml = archive"] and R["memory lines = archive"] and R["memory_hash differs"] == 0
                and R["system prompt differs"] == 0 and R["user message differs"] == 0):
            raise SystemExit(1)
    print(f"-> {OUT.relative_to(config.REPO)}")


if __name__ == "__main__":
    main()
