"""Merge the contact-validation shards (unconditioned charge model) into one table in
kcal/mol (run in the prep environment, python -I).

Input: $NPISTAR_WORK/results/contact_validation/{test,peptides}_unconditioned_shard*.csv
(npistar_contact_validation, energies in eV). Output:
results/01_validation/contacts_unconditioned.csv with a ``src`` column (test, peptides).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import RESULTS, work

KCAL_PER_EV = 23.060548
ENERGIES = [f"{t}_{s}" for t in ("e_inter", "v_cl", "v_xc") for s in ("dft", "miqa")]

parts = []
for src in ("test", "peptides"):
    files = sorted(
        (work() / "results/contact_validation").glob(f"{src}_unconditioned_shard*.csv")
    )
    files = [f for f in files if not f.name.endswith("_summary.csv")]
    if not files:
        raise FileNotFoundError(f"no {src} shards")
    parts.append(pd.concat([pd.read_csv(f) for f in files]).assign(src=src))
d = pd.concat(parts, ignore_index=True)
d[ENERGIES] *= KCAL_PER_EV
d.to_csv(RESULTS / "01_validation/contacts_unconditioned.csv", index=False)
print(f"{len(d)} pairs: {d.src.value_counts().to_dict()}")
