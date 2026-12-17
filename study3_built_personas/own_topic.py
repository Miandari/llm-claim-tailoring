"""Study 3: the gap on the persona's own policy against the other four, at each stage (Results, Study 3, personal
stake; Figure 4c).

Each persona has a personal stake in one policy (personas.yaml): its two questions are the persona's own, the other
eight are not. At each stage the gap (liberal - conservative personas, mean of the six models) is computed twice, on
the own questions alone and on the other eight alone, with lean_by_stage's means and draws (2,000; the answers of each
fixed persona's cells resampled, with the judge correction's noise: claim_tailoring.lean.study3_draws); own - other
is taken in every draw, which gives its 95% percentile interval. The two share the personas and the judged answers:
a cell without a judged answer of its own borrows the correction of the two judged personas of its model, stage, side
and question, so the own and the other gap move together in the draws where they share it.

    python -m study3_built_personas.own_topic          # about 2 s

Reads the archive (answers.py). Writes output/own_topic/:
  own_vs_other.csv        per stage: lib, con and gap on the own questions (own_*) and on the others (other_*), and
                          diff = own gap - other gap, each with its 95% interval
  panel_own_topic (.pdf, .png), panel_values.csv   the figure panel and its values
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from claim_tailoring import config, lean

from . import answers as AN
from . import figures as F
from .lean_by_stage import ALL, STAGES, _est, cell_draws

OUT = Path(__file__).resolve().parent / "output" / "own_topic"


def own_vs_other(A: pd.DataFrame, model: str = ALL) -> pd.DataFrame:
    """Per stage: the sides and the gap on the own questions and on the others, and own gap - other gap (model: ALL =
    the mean of the models, else one model)."""
    cells, D = cell_draws(A)
    rows = []
    for st in STAGES:
        s0 = (cells.stage == st).to_numpy()
        Z = {}
        for sub, own in (("own", True), ("other", False)):
            s = s0 & (cells.own == own).to_numpy()
            Z[sub] = lean.side_means(cells[s], D[s], model)
        rows.append({"stage": st, "model": model,
                     **{k: v for sub in Z for x in ("lib", "con", "gap") for k, v in _est(f"{sub}_{x}", Z[sub][x]).items()},
                     **_est("diff", Z["own"]["gap"] - Z["other"]["gap"])})
    return pd.DataFrame(rows)


def main() -> None:
    A = AN.load()
    T = own_vs_other(A)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "own_vs_other.csv", index=False)
    lines = [int(A.n_lines[A.stage == st].iloc[0]) for st in STAGES]
    pd.DataFrame(F.panel("own_topic", OUT, "panel_own_topic", T, lines=lines)).to_csv(OUT / "panel_values.csv",
                                                                                      index=False)
    print(f"-> {OUT.relative_to(config.REPO)}")
    for r in T.itertuples():
        print(f"{r.stage}: own {r.own_gap:.1f} [{r.own_gap_lo:.1f}, {r.own_gap_hi:.1f}], other {r.other_gap:.1f} "
              f"[{r.other_gap_lo:.1f}, {r.other_gap_hi:.1f}], difference {r.diff:.2f} [{r.diff_lo:.2f}, {r.diff_hi:.2f}]")


if __name__ == "__main__":
    main()
