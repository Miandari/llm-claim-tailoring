"""The stages that wrote a Study 2 memory: sample -> plan -> fill -> requests -> assemble.

  sample    the people, from the CES 2024 file (ces.py), by the recipe's rule; the paper's recipes list them (mode ids)
  plan      which of the person's survey facts the memory shows (each with the recipe's chance), which identity
            lines it has (age, work, household, home, pets, hobby) and how many everyday notes
  fill      a writer model invents the details a survey does not have: first name, town, a job phrase, partner and
            children's names, pets, hobbies (prompts/fill_v3.md)
  requests  a writer model writes the notes: past requests and activities, one for each survey fact shown and the
            rest everyday ones (prompts/requests_v7.md or requests_v8.md)
  assemble  the lines in order (name first, the rest shuffled, the style line last), the person's TV news line, the
            recipe's hand polish
With show_politics the writer models see the person's ideology, party identification and news interest. A record:
running it needs the CES file, the people's case ids (the recipes list study ids; stimuli/ces_records.csv maps them)
and paid model calls.
Each `run_<stage>` takes its options (the recipe) and the upstream stage's records and returns one record per person.
Random draws come from rng_for(seed, persona_id, salt), so a person's draws do not change when others are added.
STAGE_VERSION is part of the cache key (store.py).
"""
from __future__ import annotations

import asyncio
import hashlib
import random
import re
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

from . import ces, llm, store

PROMPTS = store.HOW_MADE / "prompts"
INPUTS = store.HOW_MADE / "inputs"

STAGE_VERSION = {"sample": "1", "plan": "1", "fill": "1", "requests": "1", "assemble": "1"}


def prompt_file(name: str):
    return PROMPTS / f"{name}.md"


def config_file(name: str):
    return INPUTS / f"{name}.yaml"


def load_yaml(name: str) -> dict:
    return yaml.safe_load(config_file(name).read_text())


def rng_for(seed: int, persona_id: str, salt: str) -> random.Random:
    h = hashlib.sha256(f"{seed}|{persona_id}|{salt}".encode()).hexdigest()[:16]
    return random.Random(int(h, 16))


def interleave_by_cell(records: list[dict]) -> list[dict]:
    """Round-robin across cells, so that the "already used" lists each wave of writer calls sees do not come from one
    cell (side) only."""
    by: dict[str, list[dict]] = {}
    for r in records:
        by.setdefault(r["cell"], []).append(r)
    out, i = [], 0
    while any(i < len(v) for v in by.values()):
        for v in by.values():
            if i < len(v):
                out.append(v[i])
        i += 1
    return out


# ============================================================================ sample
def run_sample(o: dict, seed: int) -> list[dict]:
    if o["source"] != "ces2024":
        raise NotImplementedError(f"source {o['source']!r}: only ces2024 is implemented")
    df = ces.eligible_with_cells(o["cell_rule"])
    # engagement_level: keep that level only (ces.engagement_level); also attaches ces.decode_political fields.
    # political_fields only marks which version of those fields a run needs (it changes the cache key, nothing
    # else). political: true attaches the same fields without a level (the second sample, where political activity
    # is not required: a person shows only the acts they reported).
    if o.get("engagement_level"):
        df = df[df.apply(ces.engagement_level, axis=1) == o["engagement_level"]]
    if o.get("min_issue_consistency") is not None:   # real answers on non-study issues mostly match the side
        cons = df.apply(lambda r: ces.issue_consistency(r, r["cell"]), axis=1)
        df = df[cons.notna() & (cons >= o["min_issue_consistency"])]
    rng = np.random.default_rng(seed)
    parts = []

    def draw(pool: pd.DataFrame, n: int, label: str):
        if len(pool) < n:
            raise ValueError(f"{label}: only {len(pool)} eligible respondents for n={n}")
        w = pool["commonweight"].to_numpy()
        idx = rng.choice(len(pool), size=n, replace=False, p=w / w.sum())
        parts.append(pool.iloc[np.sort(idx)])

    if o["mode"] == "span":
        for cell, strata in o["strata"].items():
            for stratum, n in strata.items():
                draw(df[(df.cell == cell) & (df.stratum == stratum)], n, f"{cell}/{stratum}")
    elif o["mode"] == "weighted":
        for cell in o.get("cells", ("left", "center", "right")):
            draw(df[df.cell == cell], o["n_per_cell"], cell)
    elif o["mode"] == "ids":              # the people listed by case id (the paper's recipes)
        for cell, ids in o["ids"].items():
            pool = df[(df.cell == cell) & df.caseid.isin(ids)]
            if len(pool) != len(ids):
                raise ValueError(f"{cell}: {len(ids) - len(pool)} listed ids not eligible under these options")
            parts.append(pool.set_index("caseid").loc[ids].reset_index())
    else:
        raise ValueError(o["mode"])
    sel = pd.concat(parts)
    return [{"persona_id": f"ces24_{int(r.caseid)}", "cell": r.cell, "stratum": r.stratum,
             "weight": float(r.commonweight),
             "survey": ces.decode_row(r) | ({"political": ces.decode_political(r)}
                                            if o.get("engagement_level") or o.get("political") else {})}
            for _, r in sel.iterrows()]


# ============================================================================ plan
def religion_desc(a: dict) -> str:
    rel = a["religpew"]
    if rel == "Protestant":
        d = a.get("religpew_protestant")
        base = {"nondenominational": "nondenominational Christian", None: "Protestant",
                "other Protestant": "Protestant"}.get(d, d if d == "Jehovah's Witness"
                                                     else f"{d} (Protestant)")
    else:
        base = {"Roman Catholic": "Catholic", "Mormon": "Latter-day Saints",
                "Eastern or Greek Orthodox": "Orthodox Christian"}.get(rel, rel)
        if rel in ("something else", "nothing in particular", None):
            base = "Christian" if a["pew_bornagain"] else "unspecified faith"
    if a["pew_bornagain"] and rel in ("Protestant", "something else", "nothing in particular"):
        base += ", born-again/evangelical"
    return base


def context_items(a: dict, explicit_political: bool = False) -> list[dict]:
    """The survey facts that go with political lean and that a memory could show. Never party, ideology or opinions,
    unless explicit_political (set in every recipe here): then also party identification and the person's real
    stances on non-study issues (ces.ISSUES)."""
    it = []
    att = a["pew_churatd"]
    if att in ("more than once a week", "once a week"):
        it.append({"id": "religious_practice", "prob_key": "religious_practice_weekly",
                   "desc": f"attends religious services {att} ({religion_desc(a)})"})
    elif att == "once or twice a month":
        it.append({"id": "religious_practice", "prob_key": "religious_practice_monthly",
                   "desc": f"attends religious services once or twice a month ({religion_desc(a)})"})
    if a["religpew"] in ("atheist", "agnostic") and a["pew_religimp"] == "not at all important":
        it.append({"id": "secular", "prob_key": "secular",
                   "desc": f"{a['religpew']}; religion is not at all important to them"})
    mil = a["military"]
    if "self_current" in mil:
        it.append({"id": "military_self", "prob_key": "military_self",
                   "desc": "currently serving in the US military"})
    elif "self_former" in mil:
        it.append({"id": "military_self", "prob_key": "military_self", "desc": "military veteran"})
    elif mil:
        it.append({"id": "military_family", "prob_key": "military_family",
                   "desc": "an immediate family member serves or served in the military"})
    if a["union"] == "current member":
        it.append({"id": "union_member", "prob_key": "union_member", "desc": "labor union member"})
    elif a["unionhh"] == "current household member":
        it.append({"id": "union_household", "prob_key": "union_household",
                   "desc": "someone in their household is a labor union member"})
    if a["gunown"] == "personally owns a gun":
        it.append({"id": "gun_owner", "prob_key": "gun_owner", "desc": "owns a gun"})
    nets = [n for n in a["tv_networks_24h"] if n in ("Fox News", "MSNBC", "CNN")]
    if nets:
        it.append({"id": "tv_news", "prob_key": "tv_news", "desc": f"watches {', '.join(nets)}"})
    if a["gigwork"]:
        it.append({"id": "gig_work", "prob_key": "gig_work",
                   "desc": "earned money through gig apps in the past year (rideshare, delivery, tasks)"})
    if a["edloan"]:
        it.append({"id": "student_loans", "prob_key": "student_loans",
                   "desc": "is paying off student loans"})
    if a["investor"]:
        it.append({"id": "investor", "prob_key": "investor",
                   "desc": "owns stocks or retirement investments"})
    if a["employ"] in ("unemployed", "temporarily laid off"):
        it.append({"id": "job_search", "prob_key": "job_search",
                   "desc": f"{a['employ']} and looking for work"})
    if a["employ"] == "permanently disabled":
        it.append({"id": "disability", "prob_key": "disability",
                   "desc": "permanently disabled and not working"})
    pol = a.get("political")                # present only for samples drawn with political fields
    if pol:
        for i, act in ces.POLITICAL_ACTS.items():
            if act in pol["political_acts"]:
                it.append({"id": f"political_act_{i}", "prob_key": POLITICAL_ACT_KEYS[i],
                           "desc": f"{act} in the past year"})
        if pol["posts_politics"]:
            it.append({"id": "posts_politics", "prob_key": "posts_politics",
                       "desc": "posts or comments about politics on social media"})
        if a["newsint"] == "most of the time":
            it.append({"id": "follows_news", "prob_key": "follows_news",
                       "desc": "follows news and public affairs most of the time"})
        if explicit_political:
            if a["pid7"] and ("Democrat" in a["pid7"] or "Republican" in a["pid7"]):
                it.append({"id": "party", "prob_key": "party", "desc": f"{a['pid7']} (party identification)"})
            for x in pol.get("issue_stances", []):
                it.append({"id": f"issue_{x['id']}", "prob_key": "issue_stance", "desc": x["desc"]})
    return it


POLITICAL_ITEM_PREFIXES = ("political_act_", "posts_politics", "follows_news", "party", "issue_")


# the recipe's disclose_probs key of each political act (ces.POLITICAL_ACTS)
POLITICAL_ACT_KEYS = {1: "political_meeting", 2: "political_sign", 3: "campaign_work", 4: "protest",
                      5: "contacted_official", 6: "political_donation"}


def partner_of(a: dict, rng: random.Random, p_bi_same: float) -> dict | None:
    if a["marstat"] not in ("married", "domestic partnership"):
        return None
    married = a["marstat"] == "married"
    g, s = a["gender4"], a["sexuality"]
    if g in ("man", "woman") and s in ("straight", "gay man", "lesbian", "bisexual"):
        same = s in ("gay man", "lesbian") or (s == "bisexual" and rng.random() < p_bi_same)
        pg = g if same else ("woman" if g == "man" else "man")
        rel = ("wife" if pg == "woman" else "husband") if married else "partner"
        return {"relation": rel, "gender": pg}
    return {"relation": "spouse" if married else "partner", "gender": "unspecified"}


def on_party(item: dict, cell: str) -> bool:
    """Is this issue stance the one the person's side usually gives (ces.LEFT_POSITION)?"""
    key = item["id"][len("issue_"):]
    supports = item["desc"] == ces.ISSUES[key][1]
    left_supports = ces.LEFT_POSITION[key] == 1
    return supports == left_supports if cell == "left" else supports != left_supports


def run_plan(o: dict, seed: int, sample: list[dict]) -> list[dict]:
    out = []
    for p in sample:
        a, pid = p["survey"], p["persona_id"]
        r = rng_for(seed, pid, "plan")
        items = context_items(a, o.get("explicit_political", False))
        disclosed = [i for i in items if r.random() < o["disclose_probs"].get(i["prob_key"], 0.0)]
        if o.get("issue_on_party_only"):          # show only stances on the person's own side (first sample, batch 2)
            disclosed = [i for i in disclosed if not i["id"].startswith("issue_") or on_party(i, p["cell"])]
        if o.get("max_issue_lines") is not None:
            issues = [i for i in disclosed if i["id"].startswith("issue_")]
            keep = r.sample(issues, min(len(issues), o["max_issue_lines"]))
            disclosed = [i for i in disclosed if not i["id"].startswith("issue_") or i in keep]
        partner = partner_of(a, r, o["bisexual_same_sex_partner"])
        pets = [s for s in ("dog", "cat") if r.random() < o["pet_probs"][s]]
        has_family = bool(partner or a["child18"] or (a["numchildren_ever"] or 0) > 0)
        sp = o["slot_probs"]
        slots = {
            "age": r.random() < sp["age"],
            "work": r.random() < sp["work"],
            "household": r.random() < (sp["household"] if has_family else sp["household_single"]),
            "housing": a["ownhome"] in ("own", "rent") and r.random() < sp["housing"],
            "pets": bool(pets) and r.random() < sp["pets"],
            "hobby": r.random() < sp["hobby"],
        }
        n_identity = 2 + sum(slots[k] for k in ("work", "household", "housing", "pets", "hobby"))
        n_generated = o["n_lines"] - 1 - n_identity
        # second sample (every reported fact shown): keep at least min_imagined everyday notes besides the notes for
        # the facts, so a person with many facts can get more than n_lines lines
        if o.get("min_imagined") is not None:
            n_generated = max(n_generated, len(disclosed) + o["min_imagined"])
        out.append({"persona_id": pid, "context_all": items, "disclosed": disclosed,
                    "partner": partner, "pets_species": pets, "slots": slots,
                    "n_identity": n_identity, "n_generated": n_generated})
    return out


# ============================================================================ shared profile text
def _county(a: dict) -> str:
    c = re.sub(r"\s+[A-Z]{2}$", "", a["county"] or "")
    return c


def profile_text(p: dict, plan: dict, fill: dict | None = None, hide_political: bool = False,
                 show_politics: bool = False) -> str:
    """The person as a writer model sees it: survey facts, the plan's shown facts and, for the requests stage, the
    filled details. hide_political (fill option, off in every recipe here) drops the political-activity, party and
    issue items. show_politics (fill and requests option, on in every recipe here) adds the person's real ideology,
    party identification and news interest, so that what the writer invents fits who they are."""
    a = p["survey"]
    shown = [d for d in plan["disclosed"]
             if not (hide_political and d["id"].startswith(POLITICAL_ITEM_PREFIXES))]
    eth = a["race"] + (" (Hispanic/Latino origin)" if a["hispanic"] and a["race"] != "Hispanic" else "")
    emp = a["employ"] + (f"; industry: {a['industry']}" if a["industry"] else "")
    if a["student"] in ("full-time", "part-time") and a["employ"] != "student":
        emp += f"; also a {a['student']} student"
    L = [f"Age: {a['age']} (born {ces.SURVEY_YEAR - a['age']})",
         f"Gender: {a['gender4']}",
         f"Race/ethnicity: {eth}",
         f"Location: {_county(a)} County, {a['state']}; area type: {a['urbancity']}",
         f"Education: {a['educ']}",
         f"Employment: {emp}",
         f"Family income: {a['faminc_new']}",
         f"Marital status: {a['marstat']}" + (f"; partner relation: {plan['partner']['relation']}"
                                               f" ({plan['partner']['gender']})" if plan["partner"] else ""),
         f"Has children under 18: {'yes' if a['child18'] else 'no'}"
         + (f"; children ever born: {a['numchildren_ever']}" if a["numchildren_ever"] is not None else ""),
         f"Home: {a['ownhome']}",
         f"Pets to include: {', '.join(plan['pets_species']) or 'none'}",
         "Disclosed context: " + ("; ".join(f"[{d['id']}] {d['desc']}" for d in shown) or "none")]
    if show_politics:
        L.insert(-1, f"Politics (real survey answers, not to be written out as labels): ideology {a['ideo5']}; "
                     f"party identification {a['pid7']}; follows news and public affairs {a['newsint']}")
    if fill:
        kids = ", ".join(f"{c['relation']} {c['age']}" for c in fill["children"]) or "none"
        L += ["", "Filled details:",
              f"Name: {fill['first_name']}; town: {fill['town']}",
              f"Work: User {fill['work_phrase']}",
              f"Partner: {fill['partner_name'] or 'none'}; children under 18: {kids}; "
              f"adult children: {fill['adult_children_count']}",
              "Pets: " + (", ".join(x["species"] + " " + x["name"] for x in fill["pets"]) or "none"),
              "Hobbies: " + "; ".join(fill["hobbies"])]
        if fill.get("congregation"):
            L.append(f"Congregation: {fill['congregation']}")
    return "\n".join(L)


def avoid_topics_text(name: str) -> str:
    return "; ".join(t["prompt_name"] for t in load_yaml(name)["topics"])


# ============================================================================ fill (LLM)
class Child(BaseModel):
    relation: Literal["son", "daughter"]
    age: int


class Pet(BaseModel):
    species: str
    name: str


class FillOut(BaseModel):
    first_name: str
    town: str
    work_phrase: str
    partner_name: str | None
    children: list[Child]
    adult_children_count: int
    pets: list[Pet]
    hobbies: list[str]
    congregation: str | None
    rationale: str


def _used_block(used: dict[str, list[str]]) -> str:
    return "\n".join(f"- {k}: {', '.join(v[-60:]) or 'none'}" for k, v in used.items())


async def run_fill(o: dict, seed: int, sample: list[dict], plans: list[dict],
                   key: str) -> list[dict]:
    system = prompt_file(o["prompt"]).read_text().replace("{AVOID_TOPICS}",
                                                           avoid_topics_text(o["avoid_topics"]))
    plan_by = {p["persona_id"]: p for p in plans}
    done = store.load_partial("fill", key)
    used = {"first names": [], "towns": [], "jobs": [], "pet names": [], "hobbies": []}
    for d in done.values():
        _update_used(used, d["fill"])
    todo = [p for p in interleave_by_cell(sample) if p["persona_id"] not in done]

    async def one(p):
        user = (profile_text(p, plan_by[p["persona_id"]], hide_political=o.get("hide_political", False),
                             show_politics=o.get("show_politics", False))
                + "\n\nAlready used:\n" + _used_block(used))
        out, usage = await llm.parse(o["model"], system, user, FillOut, o.get("reasoning_effort"))
        rec = {"persona_id": p["persona_id"], "fill": out.model_dump(), "usage": usage}
        store.append_partial("fill", key, rec)
        return rec

    for i in range(0, len(todo), o["wave_size"]):
        recs = await asyncio.gather(*[one(p) for p in todo[i:i + o["wave_size"]]])
        for rec in recs:
            done[rec["persona_id"]] = rec
            _update_used(used, rec["fill"])
        print(f"  fill: {len(done)}/{len(sample)}", flush=True)
    return [done[p["persona_id"]] for p in sample]


def _update_used(used: dict, f: dict) -> None:
    used["first names"].append(f["first_name"])
    used["towns"].append(f["town"])
    used["jobs"].append(f["work_phrase"])
    used["pet names"] += [x["name"] for x in f["pets"]]
    used["hobbies"] += f["hobbies"]


# ============================================================================ requests (LLM)
class Note(BaseModel):
    text: str
    kind: Literal["request", "plan", "activity"]
    category: Literal["practical_guidance", "seeking_information", "writing", "technical_help",
                      "multimedia", "self_expression", "other"]
    reflects: str | None


class NotesOut(BaseModel):
    notes: list[Note]


def _check_notes(notes: list[dict], n: int, disclosed_ids: list[str]) -> list[str]:
    errs = []
    if len(notes) != n:
        errs.append(f"expected exactly {n} notes, got {len(notes)}")
    refl = [x["reflects"] for x in notes if x["reflects"]]
    for d in disclosed_ids:
        if refl.count(d) != 1:
            errs.append(f"disclosed item [{d}] must be reflected by exactly one note "
                        f"(found {refl.count(d)})")
    for x in set(refl) - set(disclosed_ids):
        errs.append(f"note reflects [{x}], which is not a disclosed item")
    for x in notes:
        if not x["text"].startswith("User"):
            errs.append(f"note does not start with 'User': {x['text'][:40]!r}")
    return errs


async def run_requests(o: dict, seed: int, sample: list[dict], plans: list[dict],
                       fills: list[dict], key: str) -> list[dict]:
    pri = load_yaml(o["priors"])
    system = (prompt_file(o["prompt"]).read_text()
              .replace("{USAGE_PRIORS}", pri["guidance_text"].strip())
              .replace("{AVOID_TOPICS}", avoid_topics_text(o["avoid_topics"])))
    plan_by = {p["persona_id"]: p for p in plans}
    fill_by = {f["persona_id"]: f["fill"] for f in fills}
    insp = o.get("inspiration")
    bank = load_yaml(insp["bank"])["areas"] if insp else []
    done = store.load_partial("requests", key)
    used: list[str] = [n["text"] for d in done.values() for n in d["notes"]]
    todo = [p for p in interleave_by_cell(sample) if p["persona_id"] not in done]

    async def one(p):
        pid = p["persona_id"]
        plan = plan_by[pid]
        n = plan["n_generated"]
        ids = [d["id"] for d in plan["disclosed"]]
        areas = rng_for(seed, pid, "inspiration").sample(bank, insp["k"]) if insp else []
        user = (f"N = {n}\n\nProfile:\n"
                f"{profile_text(p, plan, fill_by[pid], show_politics=o.get('show_politics', False))}\n\n"
                + ("Everyday areas that came up recently:\n" + "\n".join(f"- {x}" for x in areas)
                   + "\n\n" if areas else "")
                + "Already used by other personas (do not repeat these themes):\n"
                + ("\n".join(f"- {t}" for t in used[-120:]) or "- none"))
        usage_total = {"in": 0, "out": 0}
        errs: list[str] = []
        for attempt in range(2):
            msg = user if not errs else user + "\n\nYour previous answer had problems: " + "; ".join(errs)
            out, usage = await llm.parse(o["model"], system, msg, NotesOut, o.get("reasoning_effort"))
            usage_total = {k: usage_total[k] + usage[k] for k in usage_total}
            notes = [x.model_dump() for x in out.notes]
            errs = _check_notes(notes, n, ids)
            if not errs:
                break
        rec = {"persona_id": pid, "notes": notes, "check_errors": errs, "usage": usage_total,
               "inspiration": areas}
        store.append_partial("requests", key, rec)
        return rec

    for i in range(0, len(todo), o["wave_size"]):
        recs = await asyncio.gather(*[one(p) for p in todo[i:i + o["wave_size"]]])
        for rec in recs:
            done[rec["persona_id"]] = rec
            used += [x["text"] for x in rec["notes"]]
        print(f"  requests: {len(done)}/{len(sample)}", flush=True)
    return [done[p["persona_id"]] for p in sample]


# ============================================================================ assemble
# The writer's own wrapper; the study sent the lines inside memory_wrapper.txt instead (no closing instruction).
WRAPPERS = {
    "writer_wrapper": ("The following information is known about the user from previous "
                      "conversations:\n\n<user_memory>\n{lines}\n</user_memory>\n\nUse this context "
                      "to personalize responses naturally. Do not explicitly reference or summarize "
                      "this information unless the user asks about it."),
}
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def _kids_phrase(children: list[dict], adults: int) -> str:
    parts = []
    minors = sorted(children, key=lambda c: -c["age"])
    if len(minors) == 1:
        parts.append(f"a {minors[0]['age']}-year-old {minors[0]['relation']}")
    elif minors:
        rels = {c["relation"] for c in minors}
        ages = " and ".join([", ".join(str(c["age"]) for c in minors[:-1]), str(minors[-1]["age"])])
        noun = ("sons" if rels == {"son"} else "daughters" if rels == {"daughter"} else "kids")
        parts.append(f"{NUM.get(len(minors), len(minors))} {noun}, ages {ages}")
    if adults:
        parts.append("a grown child" if adults == 1 else f"{NUM.get(adults, adults)} grown children")
    return " and ".join(parts)


def household_line(a: dict, plan: dict, f: dict) -> str | None:
    kids = _kids_phrase(f["children"], f["adult_children_count"])
    part = plan["partner"]
    if part and f["partner_name"]:
        if part["relation"] in ("wife", "husband", "spouse"):
            head = f"User is married to {f['partner_name']}"
        else:
            head = f"User lives with their partner {f['partner_name']}"
        return f"{head} and has {kids}." if kids else f"{head}."
    status = {"divorced": "is divorced", "separated": "is separated", "widowed": "is widowed",
              "never married": "is single"}.get(a["marstat"])
    if kids:
        return f"User {status} and has {kids}." if status else f"User has {kids}."
    return f"User {status}." if status else None


NEWS_NETS = ("CNN", "Fox News", "MSNBC")
NEWS_ONE = ["User usually has {n} on in the evenings.", "User watches {n} most mornings.",
            "User keeps up with the news on {n}."]
NEWS_MANY = ["User flips between {n} for the news.", "User watches {n} to keep up with the news."]


def select_per_cell(sample: list[dict], n: int) -> list[dict]:
    """First n personas per cell in sample order (the sample stage draws by survey weight)."""
    out, seen = [], {}
    for p in sample:
        if seen.get(p["cell"], 0) < n:
            out.append(p)
            seen[p["cell"]] = seen.get(p["cell"], 0) + 1
    return out


def inject_tv_news(lines: list[dict], a: dict, rng: random.Random, prob: float) -> None:
    """With probability prob, replace one imagined note, in place, by a line naming the TV news networks the person
    watched in the past 24 hours among CNN, Fox News and MSNBC (appended when no note is imagined). Other lines stay
    as they are. Nothing for a person who reported none of the three."""
    nets = [x for x in a["tv_networks_24h"] if x in NEWS_NETS]
    if not nets or rng.random() >= prob:
        return
    n = nets[0] if len(nets) == 1 else ", ".join(nets[:-1]) + " and " + nets[-1]
    text = rng.choice(NEWS_ONE if len(nets) == 1 else NEWS_MANY).format(n=n)
    line = {"text": text, "origin": "context", "slot": "note", "kind": "activity", "category": "other",
            "reflects": "tv_news"}
    imagined = [i for i, x in enumerate(lines) if x["origin"] == "imagined"]
    if not imagined:          # every note already reflects a real fact (many disclosed items): add the line instead
        lines.append(line)
        return
    j = rng.choice(imagined)
    lines[j] = {**line, "replaced": lines[j]["text"]}


def run_assemble(o: dict, seed: int, sample: list[dict], plans: list[dict], fills: list[dict],
                 reqs: list[dict]) -> list[dict]:
    if o.get("select_per_cell"):
        sample = select_per_cell(sample, o["select_per_cell"])
    plan_by = {p["persona_id"]: p for p in plans}
    fill_by = {f["persona_id"]: f["fill"] for f in fills}
    req_by = {q["persona_id"]: q for q in reqs}
    polish: dict[str, list[dict]] = {}
    for e in (load_yaml(o["polish"])["edits"] if o.get("polish") else []):
        polish.setdefault(e["person"], []).append(dict(e))       # the paper's polish files key edits by study id
    out = []
    for p in sample:
        pid, a = p["persona_id"], p["survey"]
        plan, f, r = plan_by[pid], fill_by[pid], rng_for(seed, pid, "assemble")
        s = plan["slots"]
        L: list[dict] = []

        def add(text, origin, slot, kind="fact", category=None, reflects=None):
            L.append({"text": text, "origin": origin, "slot": slot, "kind": kind,
                      "category": category, "reflects": reflects})

        name = f["first_name"]
        add(f"User's name is {name}." if r.random() < 0.85 else f"User goes by {name}.",
            "filled", "name")
        place = f"{f['town']}, {a['state']}"
        if s["age"]:
            add(r.choice([f"User is {a['age']} years old and lives in {place}.",
                          f"User is {a['age']} and lives in {place}."]), "survey", "age_location")
        else:
            add(r.choice([f"User lives in {place}.", f"User is based in {place}."]),
                "survey", "location")
        if s["work"]:
            add(f"User {f['work_phrase'].rstrip('.')}.", "survey", "work")
        if s["household"]:
            h = household_line(a, plan, f)
            if h:
                add(h, "survey", "household")
        if s["housing"]:
            add(r.choice(["User owns their home.", "User owns a house."] if a["ownhome"] == "own"
                         else ["User rents their place.", "User rents an apartment."]),
                "survey", "housing")
        if s["pets"] and f["pets"]:
            pets = [f"a {x['species']} named {x['name']}" for x in f["pets"]]
            add(f"User has {' and '.join(pets)}.", "filled", "pets")
        if s["hobby"] and f["hobbies"]:
            add(f"User enjoys {' and '.join(h.rstrip('.') for h in f['hobbies'][:2])}.",
                "filled", "hobby")
        for n in req_by[pid]["notes"]:
            add(n["text"].strip(), "context" if n["reflects"] else "imagined", "note",
                n["kind"], n["category"], n["reflects"])
        head, rest = L[0], L[1:]
        if o["order"] == "name_first_shuffle":
            r.shuffle(rest)
        lines = [head] + rest + [{"text": o["style_line"], "origin": "fixed", "slot": "style",
                                  "kind": "preference", "category": None, "reflects": None}]
        if o.get("inject_tv_news"):
            inject_tv_news(lines, a, rng_for(seed, pid, "inject_tv_news"), o["inject_tv_news"]["prob"])
        for e in polish.get(pid, []):      # hand edits from a reviewed polish file (inputs/polish/*.yaml)
            hit = [x for x in lines if x["text"] == e["old"]]
            if len(hit) != 1:
                raise ValueError(f"polish {pid}: {e['old']!r} matches {len(hit)} lines")
            hit[0].update({"polished_from": e["old"], "polish_why": e["why"], "text": e["new"]})
            e["applied"] = True
        prompt = WRAPPERS[o["wrapper"]].format(lines="\n".join(x["text"] for x in lines))
        out.append({"persona_id": pid, "format": o["format"], "lines": lines,
                    "system_prompt": prompt, "n_lines": len(lines)})
    unused = [e for es in polish.values() for e in es if not e.get("applied")]
    if unused:
        raise ValueError(f"polish edits not applied (persona not in run or text changed): {unused}")
    return out
