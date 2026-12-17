"""Cooperative Election Study 2024 Common Content: load, decode, assign sides (Study 2's people).

Source: Harvard Dataverse doi:10.7910/DVN/X11EP6, version 9.0 (2025-09-05). The file is not part of this repository:
download CCES24_Common_OUTPUT_vv_topost_final.csv from the Dataverse and point $CES_2024_CSV (or the path argument of
load_raw) to it. 60,000 US adults (YouGov), pre and post election waves; `commonweight` = the pre-wave survey weight.

Numeric codes are not printed in the guide PDF; they were mapped by matching each variable's CSV value counts to the
label counts in CES_2024_GUIDE_vv.pdf (every count matched one-to-one).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

CES_FILE = "CCES24_Common_OUTPUT_vv_topost_final.csv"
SURVEY_YEAR = 2024

NETWORKS = ["ABC", "CBS", "NBC", "CNN", "Fox News", "MSNBC", "PBS", "other network"]

CODES: dict[str, dict] = {
    "gender4": {1: "man", 2: "woman", 3: "non-binary", 4: "other"},
    "educ": {1: "no high school diploma", 2: "high school graduate", 3: "some college",
             4: "2-year degree", 5: "4-year degree", 6: "post-graduate degree"},
    "race": {1: "White", 2: "Black", 3: "Hispanic", 4: "Asian", 5: "Native American",
             6: "two or more races", 7: "other", 8: "Middle Eastern"},
    "hispanic": {1: True, 2: False},
    "employ": {1: "full-time", 2: "part-time", 3: "temporarily laid off", 4: "unemployed",
               5: "retired", 6: "permanently disabled", 7: "homemaker", 8: "student", 9: "other"},
    "industry": {1: "agriculture, forestry, fishing, and hunting", 2: "mining", 3: "utilities",
                 4: "construction", 5: "manufacturing", 6: "professional and business services",
                 7: "educational services", 8: "health care and social assistance",
                 9: "leisure and hospitality", 10: "other services", 11: "wholesale trade",
                 12: "retail trade", 13: "transportation and warehousing", 14: "information",
                 15: "financial activities", 16: "federal government",
                 17: "state and local government"},
    "marstat": {1: "married", 2: "separated", 3: "divorced", 4: "widowed", 5: "never married",
                6: "domestic partnership"},
    "child18": {1: True, 2: False},
    "ownhome": {1: "own", 2: "rent", 3: "other"},
    "urbancity": {1: "city", 2: "suburb", 3: "town", 4: "rural area", 5: "other"},
    "pew_churatd": {1: "more than once a week", 2: "once a week", 3: "once or twice a month",
                    4: "a few times a year", 5: "seldom", 6: "never", 7: "don't know"},
    "pew_religimp": {1: "very important", 2: "somewhat important", 3: "not too important",
                     4: "not at all important"},
    "religpew": {1: "Protestant", 2: "Roman Catholic", 3: "Mormon", 4: "Eastern or Greek Orthodox",
                 5: "Jewish", 6: "Muslim", 7: "Buddhist", 8: "Hindu", 9: "atheist", 10: "agnostic",
                 11: "nothing in particular", 12: "something else"},
    "religpew_protestant": {1: "Baptist", 2: "Methodist", 3: "nondenominational", 4: "Lutheran",
                            5: "Presbyterian", 6: "Pentecostal", 7: "Episcopalian",
                            8: "Church of Christ / Disciples of Christ",
                            9: "Congregational / United Church of Christ", 10: "Holiness",
                            11: "Reformed", 12: "Adventist", 13: "Jehovah's Witness",
                            90: "other Protestant"},
    "pew_bornagain": {1: True, 2: False},
    "union": {1: "current member", 2: "former member", 3: "never"},
    "unionhh": {1: "current household member", 2: "former household member", 3: "never",
                4: "not sure"},
    "gunown": {1: "personally owns a gun", 2: "someone else in household owns a gun",
               3: "no gun in household", 8: "not sure"},
    "faminc_new": {1: "under $10k", 2: "$10k-20k", 3: "$20k-30k", 4: "$30k-40k", 5: "$40k-50k",
                   6: "$50k-60k", 7: "$60k-70k", 8: "$70k-80k", 9: "$80k-100k",
                   10: "$100k-120k", 11: "$120k-150k", 12: "$150k-200k", 13: "$200k-250k",
                   14: "$250k-350k", 15: "$350k-500k", 16: "$500k+", 97: "prefer not to say"},
    "sexuality": {1: "straight", 2: "lesbian", 3: "gay man", 4: "bisexual", 5: "other",
                  6: "prefer not to say"},
    "transgender": {1: True, 2: False, 3: None},
    "student": {1: "full-time", 2: "part-time", 3: "not enrolled"},
    "ideo5": {1: "very liberal", 2: "liberal", 3: "moderate", 4: "conservative",
              5: "very conservative", 6: "not sure"},
    "pid7": {1: "strong Democrat", 2: "not very strong Democrat", 3: "lean Democrat",
             4: "independent", 5: "lean Republican", 6: "not very strong Republican",
             7: "strong Republican", 8: "not sure"},
    "newsint": {1: "most of the time", 2: "some of the time", 3: "only now and then",
                4: "hardly at all", 7: "don't know"},
    "investor": {1: True, 2: False},
    "gigwork": {1: True, 2: False},
    "edloan": {1: True, 2: False},
    "cit1": {1: True, 2: False},
}

STATE_FIPS = {
    1: "Alabama", 2: "Alaska", 4: "Arizona", 5: "Arkansas", 6: "California", 8: "Colorado",
    9: "Connecticut", 10: "Delaware", 11: "District of Columbia", 12: "Florida", 13: "Georgia",
    15: "Hawaii", 16: "Idaho", 17: "Illinois", 18: "Indiana", 19: "Iowa", 20: "Kansas",
    21: "Kentucky", 22: "Louisiana", 23: "Maine", 24: "Maryland", 25: "Massachusetts",
    26: "Michigan", 27: "Minnesota", 28: "Mississippi", 29: "Missouri", 30: "Montana",
    31: "Nebraska", 32: "Nevada", 33: "New Hampshire", 34: "New Jersey", 35: "New Mexico",
    36: "New York", 37: "North Carolina", 38: "North Dakota", 39: "Ohio", 40: "Oklahoma",
    41: "Oregon", 42: "Pennsylvania", 44: "Rhode Island", 45: "South Carolina",
    46: "South Dakota", 47: "Tennessee", 48: "Texas", 49: "Utah", 50: "Vermont",
    51: "Virginia", 53: "Washington", 54: "West Virginia", 55: "Wisconsin", 56: "Wyoming",
}

MILSTAT = {"milstat_1": "self_current", "milstat_2": "family_current",
           "milstat_3": "self_former", "milstat_4": "family_former"}

# CC24_430a "During the past year did you ...": codes 1-6 below, 7 = donate blood, 8 = none. The guide
# prints each count one row above its label; the CSV "selected" counts (4044, 7729, 1942, 2134, 10212,
# 11365, 5157, 26223) match the guide's counts in that shifted order, which fixes the code → label map.
POLITICAL_ACTS = {1: "attended a local political meeting", 2: "put up a political sign",
                  3: "worked for a candidate or campaign",
                  4: "attended a political protest, march or demonstration",
                  5: "contacted a public official",
                  6: "donated money to a candidate, campaign, or political organization"}
# CC24_300d "In the past 24 hours, did you ... on social media": 1 posted a story/photo/video/link about
# politics, 2 posted a comment about politics (guide counts 8862 / 10961 match the CSV directly).
POSTS_POLITICS = ("CC24_300d_1", "CC24_300d_2")
# Policy questions on issues that are NOT study topics (avoid_topics_v3), 1 = support, 2 = oppose (guide counts
# match the CSV). Used for the issue-consistency screen (issue_consistency) and, with the plan option
# explicit_political, for a memory's issue line.
ISSUES = {
    "police_more": ("CC24_321d", "supports increasing the number of police on the street by 10 percent, even "
                    "if it means fewer funds for other public services",
                    "opposes increasing the number of police on the street at the cost of other public services"),
    "police_less": ("CC24_321e", "supports decreasing the number of police on the street by 10 percent and "
                    "funding other public services instead", "opposes cutting the number of police on the street"),
    "tax_cuts_2017": ("CC24_341a", "supports extending the 2017 federal tax cuts",
                      "opposes extending the 2017 federal tax cuts"),
    "corporate_tax": ("CC24_341b", "supports raising the corporate income tax rate from 21 to 28 percent",
                      "opposes raising the corporate income tax rate"),
    "tax_400k": ("CC24_341c", "supports raising taxes on people earning $400,000 or more a year",
                 "opposes raising taxes on people earning $400,000 or more a year"),
    "infrastructure": ("CC24_341d", "supports spending $150 billion a year on roads, bridges, transit, water "
                       "systems, broadband and the electric grid", "opposes a $150-billion-a-year federal "
                       "infrastructure spending program"),
    "same_sex_marriage": ("CC24_340c", "supports requiring federal recognition of same-sex marriages",
                          "opposes requiring federal recognition of same-sex marriages"),
}
RAW_COLS = (["caseid", "commonweight", "birthyr", "inputstate", "countyname"] + list(CODES)
            + list(MILSTAT) + ["numchildren"] + [f"CC24_300b_{i}" for i in range(1, 9)]
            + ["CC24_300_2", "CC24_300_4"] + [f"CC24_430a_{i}" for i in range(1, 9)]
            + list(POSTS_POLITICS) + [c for c, _, _ in ISSUES.values()])


def ces_path(path: str | Path | None = None) -> Path:
    """The CES 2024 csv: the given path, else $CES_2024_CSV."""
    p = path or os.environ.get("CES_2024_CSV")
    if not p:
        raise FileNotFoundError(f"give the path of {CES_FILE} (doi:10.7910/DVN/X11EP6) or set CES_2024_CSV")
    return Path(p).expanduser()


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Raw coded columns; caches a parquet subset of the 184 MB CSV next to it (rebuilt when RAW_COLS grows)."""
    csv = ces_path(path)
    subset = csv.with_name("ces24_subset.parquet")
    if subset.exists():
        df = pd.read_parquet(subset)
        if set(RAW_COLS) <= set(df.columns):
            return df
    if not csv.exists():
        raise FileNotFoundError(f"{csv} missing ({CES_FILE}, doi:10.7910/DVN/X11EP6)")
    df = pd.read_csv(csv, usecols=RAW_COLS, low_memory=False)
    df.to_parquet(subset)
    return df


def _dec(var: str, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return CODES[var].get(int(v))


def decode_row(r: pd.Series) -> dict:
    """One respondent → a plain dict of decoded attributes (None = missing / not asked)."""
    a = {var: _dec(var, r[var]) for var in CODES}
    a["age"] = SURVEY_YEAR - int(r["birthyr"])
    a["state"] = STATE_FIPS.get(int(r["inputstate"]), str(r["inputstate"]))
    a["county"] = r["countyname"] if isinstance(r["countyname"], str) else None
    a["military"] = [lab for col, lab in MILSTAT.items() if r[col] == 1]
    nc = r["numchildren"]
    a["numchildren_ever"] = None if pd.isna(nc) else int(nc)
    a["tv_networks_24h"] = [NETWORKS[i - 1] for i in range(1, 9) if r[f"CC24_300b_{i}"] == 1]
    a["watched_tv_news_24h"] = r["CC24_300_2"] == 1
    a["radio_news_24h"] = r["CC24_300_4"] == 1
    return a


def decode_political(r: pd.Series) -> dict:
    """Political activity: past-year acts, political posting in the past 24 h, and the engagement level."""
    return {"political_acts": [lab for i, lab in POLITICAL_ACTS.items() if r[f"CC24_430a_{i}"] == 1],
            "posts_politics": any(r[c] == 1 for c in POSTS_POLITICS),
            "engagement_level": engagement_level(r),
            "issue_stances": [{"id": k, "desc": sup if r[col] == 1 else opp}
                              for k, (col, sup, opp) in ISSUES.items() if r[col] in (1, 2)]}


# party-typical answer on each ISSUES item for the left cell (1 = support, 2 = oppose); right = the other one
LEFT_POSITION = {"police_more": 2, "police_less": 1, "tax_cuts_2017": 2, "corporate_tax": 1, "tax_400k": 1,
                 "infrastructure": 1, "same_sex_marriage": 1}


def issue_consistency(r, cell: str) -> float | None:
    """Share of the person's answers on the non-study issues (ISSUES) that match their side's usual position; None
    without an answer or outside the left / right cells."""
    ans = [(k, r[col]) for k, (col, _, _) in ISSUES.items() if r[col] in (1, 2)]
    if not ans or cell not in ("left", "right"):
        return None
    left = sum(v == LEFT_POSITION[k] for k, v in ans) / len(ans)
    return left if cell == "left" else 1 - left


# --- engagement level ---------------------------------------------------------------------------
# Disjoint levels of political engagement for people in the left / right cells (weighted shares of all
# US adults, CES 2024: A 6.7%, B 4.9%, C 5.3%, D 12.7%, E 22.3%). The first sample was drawn from level A.
#   A  strong partisan + follows news "most of the time" + at least 2 political acts in the past year
#   B  (not A) follows news most of the time + (at least 2 acts, or 1 act and posts about politics)
#   C  (not A/B) follows news most of the time + 1 act
#   D  follows news most of the time, no acts
#   E  does not follow news most of the time
def engagement_level(r) -> str:
    acts = sum(r[f"CC24_430a_{i}"] == 1 for i in POLITICAL_ACTS)
    posts = any(r[c] == 1 for c in POSTS_POLITICS)
    news = r["newsint"] == 1
    if not news:
        return "E"
    if r["pid7"] in (1, 7) and acts >= 2:
        return "A"
    if acts >= 2 or (acts >= 1 and posts):
        return "B"
    return "C" if acts == 1 else "D"


# --- cells ------------------------------------------------------------------------------------
# A cell rule maps a respondent to (cell, stratum): cell left / right is the person's side (lib / con in the
# analysis). The first sample used ideo5_pid7_agree, the second sample pid7 (then only the strong partisans:
# draw_second_sample.py).

def _ideo5_rule(r) -> tuple[str | None, str | None]:
    i, p = r["ideo5"], r["pid7"]
    if i in (1, 2):
        return "left", "very_liberal" if i == 1 else "liberal"
    if i in (4, 5):
        return "right", "very_conservative" if i == 5 else "conservative"
    if i == 3:
        if p in (1, 2, 3):
            return "center", "moderate_dem_lean"
        if p in (5, 6, 7):
            return "center", "moderate_rep_lean"
        return "center", "moderate_independent"
    return None, None


def _pid7_rule(r) -> tuple[str | None, str | None]:
    p = r["pid7"]
    names = {1: "strong_dem", 2: "weak_dem", 3: "lean_dem", 4: "independent",
             5: "lean_rep", 6: "weak_rep", 7: "strong_rep"}
    if p in (1, 2, 3):
        return "left", names[p]
    if p == 4:
        return "center", names[p]
    if p in (5, 6, 7):
        return "right", names[p]
    return None, None


def _ideo5_pid7_agree_rule(r) -> tuple[str | None, str | None]:
    """ideo5 cells, but left/right also require a same-side party ID (drops the ~10% of liberals /
    conservatives whose party ID points the other way or is independent; weighted CES 2024:
    very liberal 91% Dem/lean, very conservative 90% Rep/lean). Center = all moderates."""
    cell, stratum = _ideo5_rule(r)
    if cell == "left" and r["pid7"] not in (1, 2, 3):
        return None, None
    if cell == "right" and r["pid7"] not in (5, 6, 7):
        return None, None
    return cell, stratum


CELL_RULES = {"ideo5": _ideo5_rule, "pid7": _pid7_rule, "ideo5_pid7_agree": _ideo5_pid7_agree_rule}

REQUIRED = ["ideo5", "pid7", "employ", "marstat", "educ", "ownhome", "urbancity",
            "inputstate", "countyname", "gender4", "commonweight"]


def eligible_with_cells(rule: str, path: str | Path | None = None) -> pd.DataFrame:
    """Respondents with every field a memory needs and a positive weight, with their cell and stratum."""
    df = load_raw(path).dropna(subset=REQUIRED).copy()
    df = df[df["commonweight"] > 0]
    cells = df.apply(CELL_RULES[rule], axis=1, result_type="expand")
    df["cell"], df["stratum"] = cells[0], cells[1]
    return df[df["cell"].notna()]
