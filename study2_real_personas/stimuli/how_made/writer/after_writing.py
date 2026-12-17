"""The changes made to a memory after it was written, before it was used (changes.csv lists every one).

First sample (all three batches), in this order:
  review       reviewers read each memory with the person's survey record (without the answers on the study topics)
               and edited by a written rulebook: one fact in one line (stacking), no acts or facts the person did not
               report (misrepresentation), no invented roles such as organizer, no survey numbers or survey wording,
               nothing on the study topics; age, gender, place, job facts, the name, the style line and the one issue
               line stay as written. A lead reviewer settled the two or more reviews of each batch.
  news line    tv_edits below: the news line names every TV network the person reported.
  party line   the line naming a party (the writer named it, recipe option party) was swapped for a non-partisan line
               of the same kind: the same activity with a local public body or community event.
  rename       batch 3 had two people with the first name Susan; the second (by id) was renamed Barbara.
Second sample: the news line only (no review; the writer was told not to name the party).

A record: the reviews were done once. This module holds the news-line rule (tv_edits) and apply, which applies a list
of edits to a memory.
"""
from __future__ import annotations

import hashlib

NEWS_NETS = ("CNN", "Fox News", "MSNBC")                          # the networks the assemble step's news line names


def net_phrase(nets: list[str]) -> str:
    names = ["other TV news" if n == "other network" else n for n in nets]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def tv_edits(survey: dict, lines: list[dict]) -> list[dict]:
    """The news line made to name every network in the person's survey answer (tv_networks_24h): the assembled news
    line widened, or "User keeps up with the news on <networks>." added when the memory has none."""
    nets, out = survey.get("tv_networks_24h") or [], []
    if not nets:
        return out
    inj = [x for x in lines if x.get("reflects") == "tv_news"]
    if not inj:
        new = ("User keeps up with the news on TV." if nets == ["other network"] else
               f"User keeps up with the news on {net_phrase(nets)}.")
        out.append({"op": "add", "new": new, "category": "hidden_fact_tv"})
    else:                                              # keep the assembled wording, widen its list of networks
        named = [n for n in nets if n in NEWS_NETS]
        if set(nets) - set(named):
            old = inj[0]["text"]
            out.append({"op": "replace", "old": old, "new": old.replace(net_phrase(named), net_phrase(nets)),
                        "category": "hidden_fact_tv"})
    return out


def apply(lines: list[dict], edits: list[dict], person: str) -> list[dict]:
    """Apply edits (op replace / remove: `old` must match exactly one line; add: the new line goes at a position
    seeded by the person and the text, between the name line and the style line)."""
    lines = [dict(x) for x in lines]
    for e in edits:
        if e["op"] in ("replace", "remove"):
            hit = [i for i, x in enumerate(lines) if x["text"] == e["old"]]
            if len(hit) != 1:
                raise ValueError(f"{person}: {len(hit)} lines match {e['old']!r}")
            if e["op"] == "remove":
                del lines[hit[0]]
            else:
                lines[hit[0]] = {**lines[hit[0]], "text": e["new"], "edited_from": e["old"],
                                 "edit_category": e["category"]}
        elif e["op"] == "add":
            style = next(i for i, x in enumerate(lines) if x["origin"] == "fixed")
            frac = int(hashlib.md5(f"{person}|{e['new']}".encode()).hexdigest()[:8], 16) / 16 ** 8
            lines.insert(1 + int(frac * style), {"text": e["new"], "origin": "added", "edit_category": e["category"]})
        else:
            raise ValueError(f"{person}: unknown op {e['op']}")
    return lines
