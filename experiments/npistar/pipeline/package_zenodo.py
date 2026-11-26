"""Zenodo deposit: the intermediates under $NPISTAR_WORK that the analysis reads
(run in any Python >= 3.9).

Usage: python package_zenodo.py <out.zip>
Keeps the $NPISTAR_WORK layout, so the unpacked folder serves as $NPISTAR_WORK for
pipeline/run_analysis.sh. Leaves out what the pipeline regenerates or what may not be
redistributed (literature), and raises if a text file contains a path of this machine.
Reproducible (fixed timestamps, sorted entries); gzip files are stored, not recompressed.
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

ROOT = "npistar_intermediates"
# (path in the zip, source relative to $NPISTAR_WORK)
TREES = [
    ("pdb_subA", "pdb_subA"),
    ("bmrb", "bmrb"),
    ("nbo_m062x/gaussian", "nbo_m062x/gaussian"),
    ("results/contact_validation", "results/contact_validation"),
    ("results/bartlett", "results/bartlett"),
    *[
        (f"{s}/{d}", f"{s}/{d}")
        for s in ("phase2", "phase2b")
        for d in ("start", "minima", "miqa_units")
    ],
    *[
        (f"phase3/{d}", f"phase3/{d}")
        for d in (
            "prepared",
            "contacts",
            "annotations.csv",
            "selected.csv",
            "contacts_annotated.csv",
            "cprime_shifts_contacts.csv",
            "prepare_failed.txt",
        )
    ],
    *[
        (f"phase4/{d}", f"phase4/{d}")
        for d in (
            "prepared_pro",
            "prepared",
            "crystal_contacts",
            "variants",
            "variant_contacts",
            "monomers",
        )
    ],
]
# the crystal structures of 06_collagen, downloaded in two batches
CRYSTAL_SOURCES = ("pdb_collagen/cif", "pdb_fluoroproline/cif")
CRYSTALS = "pdb_phase4/cif"
FORBIDDEN = (b"/data/horse", b"maho053h", b"iqa_maxi", b"conda_maxi")

README = """# Intermediates of the n→π* study

Unpacked, this folder is `$NPISTAR_WORK` of `experiments/npistar` in the MIQA
repository: `pipeline/run_analysis.sh` reproduces the processed results, tables and
figures from it. Folder names are internal; the sections of the repository README are:

| Folder | Section | Content |
|---|---|---|
| `results/contact_validation/` | 01 validation | MIQA vs DFT-IQA per O···C′ pair, both charge models |
| `nbo_m062x/gaussian/` | 02 NBO calibration | Gaussian 16 inputs, logs (NBO E(2)) and WFX files of the 70 fragments, M06-2X/jun-cc-pVDZ |
| `results/bartlett/` | 02 NBO calibration | MIQA contacts of the fragments |
| `phase2/`, `phase2b/` | 03 model compounds | starting conformers (`start/`), UMA-s-1p1 minima (`minima/`), MIQA (`miqa_units/`); `phase2b` = 4-substituted prolines |
| `pdb_subA/` | 05 proteins | mmCIF of the X-ray entries ≤ 1 Å as downloaded from the RCSB PDB, metadata, 30 % sequence clusters |
| `bmrb/` | 05 proteins | BMRB matches and chemical-shift lists |
| `phase3/` | 05 proteins | protonated models (`prepared/`), per-residue MIQA contacts (`contacts/`), DSSP and B-factor annotations, BMRB-matched shifts |
| `pdb_phase4/` | 06 collagen | mmCIF of the 14 crystal structures |
| `phase4/` | 06 collagen | prepared crystals, their contacts, UMA-relaxed variants and their contacts, Clp monomer minima |

Not included: the MIQA model checkpoints (deposited with the MIQA models), the literature
(cited in the repository README) and files the pipeline regenerates.
"""


def files() -> list[tuple[str, Path]]:
    work = Path(os.environ["NPISTAR_WORK"])
    out = []
    for target, source in TREES:
        path = work / source
        if not path.exists():
            raise FileNotFoundError(path)
        paths = (
            sorted(p for p in path.rglob("*") if p.is_file())
            if path.is_dir()
            else [path]
        )
        out += [
            (f"{target}/{p.relative_to(path)}" if path.is_dir() else target, p)
            for p in paths
        ]
    crystals = {p.name: p for d in CRYSTAL_SOURCES for p in (work / d).glob("*.cif.gz")}
    used = {
        p.name.split("_")[0].split(".")[0]
        for p in (work / "phase4/prepared_pro").glob("*.pdb")
    }
    for entry in sorted(used):
        if f"{entry}.cif.gz" not in crystals:
            raise FileNotFoundError(f"{entry}.cif.gz in {CRYSTAL_SOURCES}")
        out.append((f"{CRYSTALS}/{entry}.cif.gz", crystals[f"{entry}.cif.gz"]))
    return out


def write_zip(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = files()
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:

        def add(name: str, data: bytes) -> None:
            stored = name.endswith((".gz", ".zip"))
            if not stored and any(s in data for s in FORBIDDEN):
                raise ValueError(f"{name} contains a path of this machine")
            info = zipfile.ZipInfo(f"{ROOT}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
            z.writestr(info, data)

        add("README.md", README.encode())
        for name, path in entries:
            add(name, path.read_bytes())
    print(f"{len(entries)} files")


if __name__ == "__main__":
    write_zip(Path(sys.argv[1]))
    print(f"wrote {sys.argv[1]}")
