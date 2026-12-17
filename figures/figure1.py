"""Figure 1, the methods overview: claim extraction, claim presence and claim valence, each shown on one Study 1
question with a strip that shows how the step is done (the "process" version of study1_stated_views.worked_example).

    python -m figures.figure1          # writes figures/output/figure1.png (600 dpi) and .pdf

Reads study1_stated_views/output/worked_example/example.json (every value the figure shows); runs that study step
first if the file is missing. The drawing is worked_example's own.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from claim_tailoring import config
from claim_tailoring.plotting import W, save, setup
from study1_stated_views import worked_example

OUT = Path(__file__).resolve().parent / "output"
STEP = "study1_stated_views.worked_example"
EXAMPLE = worked_example.OUT / "example.json"


def example() -> dict:
    """The worked example's values, as the study step wrote them."""
    if not EXAMPLE.exists():
        subprocess.run([sys.executable, "-m", STEP], cwd=config.REPO, check=True)
    return json.loads(EXAMPLE.read_text())


def main(out: Path = OUT) -> list[Path]:
    """Draw Figure 1 into `out`; returns the files written."""
    import matplotlib.pyplot as plt
    setup()
    fig = plt.figure(figsize=(W, worked_example.height(process=True)), dpi=100)
    worked_example.draw_into(fig, example(), process=True)
    return save(fig, out, "figure1")


if __name__ == "__main__":
    for p in main():
        print(f"-> {p.relative_to(config.REPO)}")
