"""Input-structure tables, one per experiment (run in the prep environment, python -I).

Writes data/<experiment>/structures.csv with the name of every input structure, where
it comes from (PDB ID, publication, or how it was built) and the measured quantity it is
compared with. Reads the repository data and results and, for counts and PDB titles,
$NPISTAR_WORK. The validation table (data/validation/structures.csv) is written by
01_validation/check_split_leakage.py, which reads the IQA pkls.
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import gemmi
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA, RESULTS, work

W = work()
BUILT = "built from SMILES (RDKit ETKDGv3, 30 conformers x trans/cis), optimized with UMA-s-1p1"
REFERENCES = {
    "kubyshkin2016": "Kubyshkin, V.; Durkin, P.; Budisa, N. New J. Chem. 2016, 40, 5209-5220, "
    "doi:10.1039/C5NJ03611A",
    "kotch2008": "Kotch, F. W.; Guzei, I. A.; Raines, R. T. J. Am. Chem. Soc. 2008, 130, "
    "2952-2953, doi:10.1021/ja800225k (94:6 D2O/CD3OD)",
    "newberry2013": "Newberry, R. W.; VanVeller, B.; Guzei, I. A.; Raines, R. T. J. Am. "
    "Chem. Soc. 2013, 135, 7843-7846, doi:10.1021/ja4033583 (D2O)",
    "pandey2013": "Pandey, A. K.; Naduthambi, D.; Thomas, K. M.; Zondlo, N. J. J. Am. "
    "Chem. Soc. 2013, 135, 4333-4363, doi:10.1021/ja3109664 (Ac-TYXN-NH2)",
    "renner2001": "Renner, C.; Alefelder, S.; Bae, J. H.; Budisa, N.; Huber, R.; "
    "Moroder, L. Angew. Chem. Int. Ed. 2001, 40, 923-925",
    "shoulders2009": "Shoulders, M. D.; Raines, R. T. Annu. Rev. Biochem. 2009, 78, "
    "929-958, doi:10.1146/annurev.biochem.77.032207.120833",
    "kubyshkin2015": "Kubyshkin, V.; Afonin, S.; Kara, S.; Budisa, N.; Mykhailiuk, P. K.; "
    "Ulrich, A. S. Org. Biomol. Chem. 2015, 13, 3171-3181 and Kubyshkin, V.; Budisa, N. "
    "Beilstein J. Org. Chem. 2016, 12, 589-593 (ref. 29 of Kubyshkin 2016)",
}
BARTLETT = (
    "Bartlett, G. J.; Newberry, R. W.; VanVeller, B.; Raines, R. T.; Woolfson, D. N. "
    "J. Am. Chem. Soc. 2013, 135, 18682-18688, doi:10.1021/ja4106122 (SI Gaussian inputs)"
)
C_TERMINUS = {"OMe": "methyl ester", "OH": "acid", "O(-)": "carboxylate"}


def k_source(
    name: str, series: str, residue: str, c_terminus: str, k_table: pd.DataFrame
) -> str:
    """Source of the K_trans/cis the analysis uses for this compound (the row that
    trans_minus_cis_*.py selects; dioxane values are not used)."""
    if series.startswith("newberry"):
        return REFERENCES["newberry2013"]
    if series.startswith("pandey"):
        return REFERENCES["pandey2013"]
    row = k_table[
        (k_table.residue == residue)
        & (k_table.c_terminus == C_TERMINUS[c_terminus])
        & (k_table.solvent != "dioxane")
    ]
    if len(row) != 1:
        raise ValueError(f"{name}: {len(row)} K rows")
    row = row.iloc[0]
    if row.source.startswith("kubyshkin2016"):
        primary = row.primary_source
        return REFERENCES["kubyshkin2016"] + (
            f" (Table 2), value from {REFERENCES[primary]}" if primary else " (Table 2)"
        )
    if row.source.startswith("Kotch 2008"):
        return REFERENCES["kotch2008"]
    raise ValueError(f"{name}: unknown K source {row.source!r}")


def n_minima(path: Path) -> int:
    return len(pd.read_csv(path)) if path.exists() else 0


# ---- 02 NBO calibration: Bartlett fragments ----
geometry = pd.read_csv(DATA / "nbo/bartlett2013_geometry.csv")
e2 = pd.read_csv(DATA / "nbo/nbo_e2_m062x.csv").set_index("file")
used = set(pd.read_csv(RESULTS / "02_nbo_calibration/nbo_vs_miqa_conditioned.csv").file)
rows = []
for f in sorted((DATA / "nbo/bartlett2013_fragments").glob("*.xyz")):
    parts = f.stem.split("_")
    pdb_chain, asn, partner = parts[0], int(parts[1]), parts[2]
    match = geometry[
        (geometry.pdb_id.str.upper() == pdb_chain[:4].upper())
        & (geometry.asn_id == asn)
    ]
    if len(match) != 1:
        raise ValueError(f"{f.name}: {len(match)} rows in bartlett2013_geometry.csv")
    rows.append(
        {
            "file": f.name,
            "pdb_id": pdb_chain[:4].upper(),
            "chain": match.chain.iloc[0],
            "asn_residue": asn,
            "partner_residue": partner,
            "set": match.set.iloc[0],
            "nbo_e2_m062x_kcal_mol": e2.e_npi.get(f.stem, ""),
            "used_in_fig8b": f.stem in used,
            "source": BARTLETT,
        }
    )
pd.DataFrame(rows).to_csv(DATA / "nbo/structures.csv", index=False)

# ---- 03 model compounds ----
mol = pd.read_csv(DATA / "model_compounds/molecules.csv")
pandey = pd.read_csv(DATA / "model_compounds/pandey_models.csv")
k_esters = pd.read_csv(
    RESULTS / "03_model_compounds/trans_minus_cis_with_exp.csv", index_col=0
)
k_pandey = pd.read_csv(
    RESULTS / "03_model_compounds/pandey_trans_minus_cis.csv", index_col=0
)
k_rows = pd.read_csv(DATA / "model_compounds/k_trans_cis.csv", keep_default_na=False)


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name)


rows = []
for frame, minima_dir in ((mol, "phase2"), (pandey, "phase2b")):
    for r in frame.itertuples():
        key = sanitize(r.name)
        k_table = k_pandey if minima_dir == "phase2b" else k_esters
        k = k_table.K.get(key, float("nan")) if "K" in k_table else float("nan")
        series = str(r.series)
        rows.append(
            {
                "name": r.name,
                "series": series,
                "residue": r.residue,
                "c_terminus": getattr(r, "c_terminus", "OMe"),
                "smiles_template": r.smiles_template,
                "cip": r.cip,
                "total_charge": r.total_charge,
                "k_trans_cis": k,
                "k_source": k_source(
                    r.name, series, r.residue, getattr(r, "c_terminus", "OMe"), k_rows
                )
                if pd.notna(k)
                else "",
                "uma_minima": n_minima(W / minima_dir / "minima" / f"{key}.csv"),
                "structures": BUILT,
            }
        )
pd.DataFrame(rows).to_csv(DATA / "model_compounds/structures.csv", index=False)

# ---- 04 explicit water ----
rows = []
for f in sorted((W / "phase2_solv/md").glob("*.extxyz")):
    name, state = f.stem.rsplit("__", 1)
    isomer, pucker = state.split("_")
    rows.append(
        {
            "name": name,
            "isomer": isomer,
            "pucker": pucker,
            "snapshots": 6,
            "structures": "lowest UMA minimum of the state (03) in a TIP3P droplet "
            "(water box from OpenMM 8.6.1), 0.5 ps UMA MD",
        }
    )
pd.DataFrame(rows).to_csv(DATA / "water/structures.csv", index=False)

# ---- 05 proteins ----
sel = pd.read_csv(DATA / "proteins/protein_set.csv")
titles = {}
with open(W / "pdb_subA/metadata.jsonl") as handle:
    for line in handle:
        entry = json.loads(line)
        titles[entry["rcsb_id"]] = entry["struct"]["title"]
failed = set((W / "phase3/prepare_failed.txt").read_text().split())
contacts = {Path(f).stem for f in glob.glob(str(W / "phase3/contacts/*.csv"))}
residues = pd.read_csv(
    RESULTS / "05_proteins/residue_contacts.csv.gz", usecols=["entry"]
).entry.value_counts()
shifts = pd.read_csv(W / "phase3/cprime_shifts_contacts.csv", usecols=["entry", "bmrb"])
bmrb = shifts.groupby("entry").bmrb.first()
sel["title"] = sel.entry.map(titles)
sel["status"] = [
    "preparation failed"
    if e in failed
    else "analysed"
    if e in residues.index
    else "MIQA only"
    if e in contacts
    else "not analysed"
    for e in sel.entry
]
sel["residues_analysed"] = sel.entry.map(residues).fillna(0).astype(int)
sel["bmrb_entry"] = sel.entry.map(bmrb)
sel["source"] = "RCSB PDB (mmCIF, first model, altloc A)"
sel.rename(columns={"entry": "pdb_id"}).to_csv(
    DATA / "proteins/structures.csv", index=False
)

# ---- 06 collagen: crystals, designed variants, Clp monomer ----
GROUPS = {
    "1K6F": ("(Pro-Pro-Gly)10", ""),
    "2CUO": ("(Pro-Pro-Gly)9", ""),
    "3AH9": ("(Pro-Pro-Gly)9", ""),
    "3B0S": ("(Gly-Pro-Hyp)9", "template of the variants"),
    "1WZB": ("(Hyp-Hyp-Gly)10", ""),
    "1X1K": ("PPG host", "Pro-alloHyp(4S)-Gly"),
    "3A0A": ("PPG host", "Hyp-Pro-Gly (Hyp at Xaa)"),
    "3A19": ("PPG host", "Hyp-Hyp-Gly"),
    "3B2C": ("POG host", "hyp(4S)-Pro-Gly"),
    "2G66": ("POG host", "3(S)-Hyp at Xaa"),
    "4Z1R": ("POG", "Gly -> Ala"),
    "4HU7": ("thioredoxin", "Pro76 (cis)"),
    "4HUA": ("thioredoxin", "(4R)-FPro76"),
    "4HU9": ("thioredoxin", "(4S)-FPro76"),
}
rows = []
for pdb_id, (group, guest) in GROUPS.items():
    cif = sorted(glob.glob(str(W / f"pdb_*/cif/{pdb_id}.cif.gz")))[0]
    block = gemmi.cif.read(cif).sole_block()
    structure = gemmi.read_structure(cif)
    cite = {r[0]: r for r in block.find("_citation.", ["id", "pdbx_database_id_DOI"])}
    rows.append(
        {
            "name": pdb_id,
            "kind": "crystal",
            "pdb_id": pdb_id,
            "peptide_or_protein": group,
            "guest_or_note": guest,
            "resolution_a": round(structure.resolution, 2),
            "tm_c": "",
            "source": f"RCSB PDB; title: {block.find_value('_struct.title').strip(chr(39))}; "
            f"primary citation doi:{cite.get('primary', ['', '?'])[1]}",
        }
    )
tm = pd.read_csv(DATA / "collagen/tm_shoulders_raines_2009.csv")
for r in tm.itertuples():
    rows.append(
        {
            "name": r.variant,
            "kind": "designed variant",
            "pdb_id": "3B0S (template)",
            "peptide_or_protein": r.peptide,
            "guest_or_note": f"Xaa = {r.xaa}, Yaa = {r.yaa}",
            "resolution_a": "",
            "tm_c": r.reported,
            "source": "built on 3B0S chains A-C, 4 pucker combinations, relaxed with UMA-s-1p1; "
            f"T_m: {REFERENCES['shoulders2009']} (Table 2)",
        }
    )
rows.append(
    {
        "name": "Ac-(4R)-Clp-OMe",
        "kind": "monomer",
        "pdb_id": "",
        "peptide_or_protein": "",
        "guest_or_note": "free-residue pucker preference of Clp",
        "resolution_a": "",
        "tm_c": "",
        "source": BUILT,
    }
)
pd.DataFrame(rows).to_csv(DATA / "collagen/structures.csv", index=False)
print("wrote structures.csv for nbo, model_compounds, water, proteins, collagen")
