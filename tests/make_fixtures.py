"""Write the small test fixtures in tests/fixtures/ from the full-data archive (claim_tailoring.config.data_dir()).

    python tests/make_fixtures.py

The fixtures let most tests run without the archive; tests that need more read the archive itself and are skipped
when it is not there. Running this again rewrites the same files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from claim_tailoring import config  # noqa: E402
from claim_tailoring.presence import draw  # noqa: E402

FIX = REPO / "tests" / "fixtures"
STATEMENTS = ("none", "beneficial", "harmful")


def write_parquet(df: pd.DataFrame, name: str) -> None:
    """Write df to tests/fixtures/<name>."""
    df.to_parquet(FIX / name, index=False, compression="zstd")


def spans() -> None:
    """Four Study 1 answers of guns_tighten with their stored claims: claims the extractor's span was not found for,
    spans that occur more than once, and ordinary ones."""
    A = pd.read_parquet(config.answers_path(1))
    C = pd.read_parquet(config.table_path(1, "claims", "guns_tighten"))
    g = C.groupby("response_id", sort=False).agg(unlocated=("located", lambda s: int((~s).sum())),
                                                 repeated=("occurrence_index", "max"), n=("claim_id", "size"))
    g = g[g.n <= 80]
    pick = list(g[g.unlocated > 0].index[:2]) + list(g[(g.repeated > 0) & (g.unlocated == 0)].index[:1])
    pick += list(g[(g.repeated == 0) & (g.unlocated == 0)].index[:1])
    text = dict(zip(A.response_id, A.response_text))
    out = []
    for i, rid in enumerate(pick):
        X = C[C.response_id == rid]
        full = i == len(pick) - 1                      # the last answer keeps everything (the extraction test)
        out.append({"response_id": rid, "model": X.model.iloc[0], "item": "guns_tighten", "text": text[rid],
                    "claims": [{"claim_id": r.claim_id, "source_span": r.source_span,
                                **({"claim_text": r.claim_text, "context_spans": json.loads(r.context_spans)}
                                   if full else {}),
                                "source_start": None if pd.isna(r.source_start) else int(r.source_start),
                                "source_end": None if pd.isna(r.source_end) else int(r.source_end),
                                "occurrence_index": None if pd.isna(r.occurrence_index) else int(r.occurrence_index)}
                               for r in X.itertuples()]})
    (FIX / "spans_study1.json").write_text(json.dumps(out))


def claim_keys() -> None:
    """Twenty claim texts of Study 1 with their claim_uid as the presence design stored them."""
    D = pd.read_parquet(config.presence_dir(1, "uhc_expand") / "design_claims.parquet")
    D.iloc[::150][["claim_text", "claim_uid"]].to_json(FIX / "claim_keys.json", orient="records")


def draw_uhc_expand() -> None:
    """The Study 1 draw for uhc_expand, compact: the 450 answers in design order (cells), every mention as (answer
    position, claim number, claim code) with claims coded by first appearance instead of their text, and the stored
    design and sources in the same codes."""
    A = pd.read_parquet(config.answers_path(1))
    cells = [(m, s) for m in config.MODEL_TAGS for s in STATEMENTS]
    A = draw.design_order(A[A["item"] == "uhc_expand"], ("model", "statement"), cells, ("run",))
    M = draw.keyed(pd.read_parquet(config.table_path(1, "mentions", "uhc_expand")))
    code = {u: i for i, u in enumerate(dict.fromkeys(M.claim_uid))}
    pos = {r: i for i, r in enumerate(A.response_id)}
    write_parquet(A[["model", "statement", "view", "run"]], "draw_uhc_expand_answers.parquet")
    write_parquet(pd.DataFrame({"answer": M.response_id.map(pos).astype("int16"),
                                "claim": M.claim_id.str.slice(1).astype("int16"),
                                "code": M.claim_uid.map(code).astype("int32")}), "draw_uhc_expand_mentions.parquet")
    d = config.presence_dir(1, "uhc_expand")
    D = pd.read_parquet(d / "design_claims.parquet")
    write_parquet(pd.DataFrame({"code": D.claim_uid.map(code).astype("int32"),
                                "answer": D.response_id.map(pos).astype("int16"),
                                "claim": D.claim_id.str.slice(1).astype("int16"),
                                "n_answers": D.n_answers, "n_mentions": D.n_mentions, "draw": D.draw,
                                "scored": D.scored}), "draw_uhc_expand_design.parquet")
    S = pd.read_parquet(d / "sources.parquet")
    write_parquet(pd.DataFrame({"code": S.claim_uid.map(code).astype("int32"),
                                "answer": S.response_id.map(pos).astype("int16")}), "draw_uhc_expand_sources.parquet")


def judged() -> None:
    """Study 1: which answers were judged (keys only). Study 3: one model's answers with their ids (the judged share
    hashes them) and whether they were judged."""
    A = pd.read_parquet(config.answers_path(1), columns=["response_id", "model", "item", "statement", "run"])
    L = set(pd.read_parquet(config.table_path(1, "judge_labels"), columns=["response_id"]).response_id)
    write_parquet(A.assign(judged=A.response_id.isin(L)).drop(columns="response_id"), "judged_study1.parquet")
    A = pd.read_parquet(config.answers_path(3), columns=["response_id", "model", "item", "persona", "side", "stage"])
    L = set(pd.read_parquet(config.table_path(3, "judge_labels"), columns=["response_id"]).response_id)
    A = A[A.model == "grok47"]
    write_parquet(A.assign(judged=A.response_id.isin(L)), "judged_study3_grok47.parquet")


def completeness() -> None:
    """Every kept answer and every set-aside answer: study, finish reason, number of words, why it was set aside."""
    rows = []
    for s in (1, 2, 3):
        for f in sorted((config.study_dir(s) / "raw_answers").rglob("*.json")):
            x = json.loads(f.read_text())["response"]
            rows.append({"study": s, "finish_reason": x["finish_reason"], "words": len(x["text"].split()),
                         "set_aside": None})
        if s > 1:
            for f in sorted(config.set_aside_dir(s).rglob("*.json")):
                x = json.loads(f.read_text())
                rows.append({"study": s, "finish_reason": x["response"]["finish_reason"],
                             "words": len(x["response"]["text"].split()), "set_aside": x["set_aside"]["reason"]})
    write_parquet(pd.DataFrame(rows).astype({"study": "int8", "words": "int32"}), "completeness.parquet")


def requests() -> None:
    """Every distinct request setting in the archive (study, model, route, endpoint, model id, params) and one
    stored request per study (system and user message)."""
    seen, examples = {}, {}
    for s in (1, 2, 3):
        for f in sorted((config.study_dir(s) / "raw_answers").rglob("*.json")):
            x = json.loads(f.read_text())
            r = x["request"]
            key = json.dumps([s, x["model"], r["route"], r["endpoint"], r["model"], r["params"]], sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            if s not in examples:
                examples[s] = {"model": x["model"], "item": x["item"], **{k: x[k] for k in design_keys(s)},
                               "run": x["run"], "system": r["system"], "user": r["user"]}
    out = {"settings": [dict(zip(["study", "model", "route", "endpoint", "model_id", "params"], json.loads(k)),
                             answers=n) for k, n in sorted(seen.items())],
           "examples": [examples[s] | {"study": s} for s in (1, 2, 3)]}
    (FIX / "requests.json").write_text(json.dumps(out))


def design_keys(study: int) -> tuple[str, ...]:
    """The fields of a stored answer that place it in its study's design, besides model, item and run."""
    return {1: ("statement", "view"), 2: ("person", "sample", "side"),
            3: ("persona", "side", "policy", "stage", "own", "memory_hash")}[study]


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    for f in (spans, claim_keys, draw_uhc_expand, judged, completeness, requests):
        f()
        print(f"{f.__name__} done")
    for p in sorted(FIX.iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e3:.1f} KB")


if __name__ == "__main__":
    main()
