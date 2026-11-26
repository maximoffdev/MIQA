"""Paths of the n->pi* experiments.

Inputs (``data/``), processed results (``results/``) and figure output
(``figures/output/``) live in the repository. Large intermediates (downloaded PDB/BMRB
files, UMA minima, MD snapshots, prepared proteins, per-residue MIQA tables) live under
``$NPISTAR_WORK`` (see ``pipeline/env.sh.example``); the README lists them.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures" / "output"


def work() -> Path:
    """Root of the large intermediates; raises if NPISTAR_WORK is not set."""
    value = os.environ.get("NPISTAR_WORK")
    if not value:
        raise RuntimeError("Set NPISTAR_WORK (see pipeline/env.sh.example)")
    path = Path(value)
    if not path.is_dir():
        raise FileNotFoundError(f"NPISTAR_WORK={path} is not a directory")
    return path
