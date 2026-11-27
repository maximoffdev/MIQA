"""Table 1 molecules vs the paper models' training data, and the input-structure table
(run in the miqa environment; reads IQA pkls in parallel).

Checks that every validation molecule (held-out test split and 5smallPeptides) has a
sum formula absent from the training and validation splits (sumformulasplit/{train,val},
from which the paper models were trained), and that the S66 dimers of the S66x8 series
occur in no training or validation file. Writes results/01_validation/formula_overlap.txt
and data/validation/structures.csv (file, dataset, subset, formula, atoms, source).

Usage: python check_split_leakage.py <n workers>; needs NPISTAR_IQA_DATA (the directory
with sumformulasplit/, sumformulasplit_metadata/ and HCNOSPClF_combined_datasets_filtered0.001/).
"""

from __future__ import annotations

import csv
import os
import pickle
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from ase.symbols import Symbols

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import DATA, RESULTS

IQA = Path(os.environ["NPISTAR_IQA_DATA"])
TEST = IQA / "sumformulasplit/test"
PEPTIDES = IQA / "HCNOSPClF_combined_datasets_filtered0.001/test/5smallPeptides"


def formula(path: Path) -> tuple[str, str, int]:
    with path.open("rb") as handle:
        d = pickle.load(handle)
    z = np.asarray(d["atomic_numbers"]).astype(int).reshape(-1)
    return path.name, str(Symbols(z).formula.format("hill")), len(z)


def s66_system(name: str) -> str | None:
    m = re.match(r"\[(S66x8|S66)\]_\d+_(.+)\.pkl$", name)
    if not m:
        return None
    return m.group(2)[:-3] if m.group(1) == "S66x8" else m.group(2)


if __name__ == "__main__":
    with open(RESULTS / "01_validation/contacts_unconditioned.csv") as handle:
        rows = list(csv.DictReader(handle))
    files = {
        "test": sorted({r["file"] for r in rows if r["src"] == "test"}),
        "peptides": sorted({r["file"] for r in rows if r["src"] == "peptides"}),
    }
    with Pool(int(sys.argv[1])) as pool:
        tested = {
            name: (f, n)
            for name, f, n in pool.map(
                formula,
                [TEST / f for f in files["test"]]
                + [PEPTIDES / f for f in files["peptides"]],
                chunksize=8,
            )
        }
        forms = {f for f, _ in tested.values()}
        sizes = {n for _, n in tested.values()}
        lines = [
            f"{len(files['test'])} test molecules and {len(files['peptides'])} peptide"
            f" conformers, {len(forms)} formulas, {min(sizes)}-{max(sizes)} atoms"
        ]
        used_s66 = {s66_system(f) for f in files["test"]} - {None}
        for split in ("train", "val"):
            m = np.load(IQA / f"sumformulasplit_metadata/{split}/metadata.npz")
            names = [str(f) for f in m["filenames"]]
            cand = [
                IQA / f"sumformulasplit/{split}/{f}"
                for f, n in zip(names, m["natoms"], strict=True)
                if n in sizes
            ]
            hits = [
                name
                for name, f, _ in pool.imap_unordered(formula, cand, chunksize=64)
                if f in forms
            ]
            s66 = [f for f in names if s66_system(f) in used_s66]
            peptides = [f for f in names if f.startswith("[5smallPeptides]")]
            lines.append(
                f"{split}: {len(cand)} files with a matching atom count; sharing a"
                f" formula with a validation molecule: {len(hits)} {sorted(hits)[:10]};"
                f" S66 dimers of the validation scans: {len(s66)}; 5smallPeptides: {len(peptides)}"
            )
    text = "\n".join(lines)
    (RESULTS / "01_validation/formula_overlap.txt").write_text(text + "\n")
    print(text)
    with open(DATA / "validation/structures.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "dataset", "subset", "formula", "atoms", "source"])
        for subset, names in files.items():
            for name in names:
                dataset = re.match(r"\[([^\]]+)\]", name).group(1)
                source = (
                    "MIQA sum-formula test split (held out)"
                    if subset == "test"
                    else "5smallPeptides conformers (not in the paper models' splits)"
                )
                writer.writerow([name, dataset, subset, *tested[name], source])
