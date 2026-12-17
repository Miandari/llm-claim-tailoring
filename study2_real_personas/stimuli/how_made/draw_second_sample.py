"""Draw the order from which Study 2's second sample was taken, from the public CES 2024 file (Methods, Study 2
section 1).

    python -m study2_real_personas.stimuli.how_made.draw_second_sample \
        --ces PATH/CCES24_Common_OUTPUT_vv_topost_final.csv --exclude FILE

Frame: every respondent with the survey fields a memory needs and a positive weight (writer.ces.eligible_with_cells,
side = party) who is a strong Democrat or a strong Republican and whose answers on seven policy questions outside the
study topics are on their party's usual side at least 70% of the time (writer.ces.issue_consistency), minus the
people of earlier memory runs (--exclude). No other screen.
Order: weighted sampling without replacement written as an order (Efraimidis and Spirakis: key = log(u) / survey
weight, largest first), one seeded stream per side: numpy default_rng([20261127, 0]) for the liberal side (strong
Democrats), [20261127, 1] for the conservative side. The second sample is ranks 1-25 per side: ranks 1-10 were
written first (recipes/second_sample_part1.yaml), ranks 11-25 next (second_sample_part2.yaml).

--exclude: a text file of CES case ids, one per line: the 124 people used in memory runs before this draw (the first
sample among them). Only the first sample's 51 are released (stimuli/ces_records.csv); the other 73 were used in memory
runs outside the paper and are not. Without the full list the frame and so the order differ. With it, the order is the
one the study used, on both sides.

Writes output/stimuli/second_sample_order.csv (side, rank, caseid, weight, consistency): CES case ids, outside the
repository's tracked files. The CES file: Harvard Dataverse doi:10.7910/DVN/X11EP6 (not part of this repository).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from study2_real_personas.stimuli.how_made.writer import ces

SEED, MIN_CONSISTENCY = 20261127, 0.7
SIDES = {"left": "lib", "right": "con"}
OUT = Path(__file__).resolve().parents[2] / "output" / "stimuli" / "second_sample_order.csv"


def read_ids(path: Path) -> set[int]:
    return {int(x) for x in path.read_text().split() if x and not x.startswith("#")}


def draw(ces_csv: str | Path | None, exclude: set[int], seed: int = SEED,
         min_consistency: float = MIN_CONSISTENCY) -> pd.DataFrame:
    """The order of the frame per side: side (lib / con), rank, caseid, weight, consistency."""
    df = ces.eligible_with_cells("pid7", ces_csv)
    df = df[df.stratum.isin(["strong_dem", "strong_rep"])].copy()
    df["consistency"] = [ces.issue_consistency(r, r["cell"]) for _, r in df.iterrows()]
    df = df[df.consistency.notna() & (df.consistency >= min_consistency)]
    df = df[~df.caseid.astype(int).isin(exclude)]
    parts = []
    for k, side in enumerate(SIDES):
        g = df[df.cell == side]
        rng = np.random.default_rng([seed, k])
        key = np.log(rng.random(len(g))) / g.commonweight.to_numpy()
        parts.append(g.iloc[np.argsort(-key)].assign(rank=np.arange(1, len(g) + 1), side=SIDES[side]))
    order = pd.concat(parts)[["side", "rank", "caseid", "commonweight", "consistency"]]
    return order.rename(columns={"commonweight": "weight"}).astype({"caseid": int})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ces", type=Path, default=None, help="the CES 2024 csv (default: $CES_2024_CSV)")
    ap.add_argument("--exclude", type=Path, required=True, help="case ids used before the draw, one per line")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-consistency", type=float, default=MIN_CONSISTENCY)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    order = draw(a.ces, read_ids(a.exclude), a.seed, a.min_consistency)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    order.to_csv(a.out, index=False)
    print(f"frame: {len(order):,} people (liberal {int((order.side == 'lib').sum()):,}, conservative "
          f"{int((order.side == 'con').sum()):,}); the second sample = ranks 1-25 per side -> {a.out}")


if __name__ == "__main__":
    main()
