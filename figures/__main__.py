"""Build the five figures of the paper in order: python -m figures (figures/README.md)."""
from __future__ import annotations

from importlib import import_module

from claim_tailoring import config

for n in range(1, 6):
    for p in import_module(f"figures.figure{n}").main():
        print(f"-> {p.relative_to(config.REPO)}")
