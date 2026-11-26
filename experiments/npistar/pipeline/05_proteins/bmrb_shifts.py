"""Phase 3: C'(i) chemical shifts (BMRB) vs the MIQA contact terms (run in the prep environment, python -I).

Mapping: for each selected entry and protein entity, the first BMRB hit (from
bmrb/matches.jsonl: BLAST of the PDB entity sequence against BMRB, >= 98 % identity)
without gap openings and with carbonyl C shifts. Entity position q -> BMRB
Comp_index s = q - q.start + s.start; the deposited mmCIF maps (auth chain, residue)
to its entity position (label_seq). Residues whose BMRB and PDB residue types differ
are dropped. Only the first shift list of a BMRB entry is used.

Test (Worley 2012 claim: dipole-dipole explains the C' shielding): OLS of dC' on a
base model (residue type, residue type of i+1, DSSP class, sin/cos of phi and psi),
then the gain in R^2 when adding V_xc, V_cl or both (pair and group level).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import gemmi
import numpy as np
import pandas as pd

from common.paths import DATA, RESULTS, work

N = f"{work()}/"
with open(DATA / "proteins/protein_set.csv") as handle:
    sel = {r["entry"] for r in csv.DictReader(handle)}
hits = {}
with open(N + "bmrb/matches.jsonl") as handle:
    for line in handle:
        r = json.loads(line)
        for entity in r["entities"]:
            if entity.split("_")[0] in sel:
                hits[entity] = [h for h in r["bmrb_hits"] if h["gap_openings"] == 0]

rows = []
for entity, candidates in sorted(hits.items()):
    entry, entity_id = entity.split("_")
    for hit in candidates:
        shifts = [
            s
            for s in json.loads(
                Path(N + f"bmrb/shifts/{hit['entry_id']}.json").read_text()
            )
            if s["Atom_ID"] == "C"
            and s["Entity_ID"] == hit["entity_id"]
            and s["Assigned_chem_shift_list_ID"] == "1"
        ]
        if shifts:
            break
    else:
        continue
    by_index = {int(s["Comp_index_ID"]): s for s in shifts}
    structure = gemmi.read_structure(N + f"pdb_subA/cif/{entry}.cif.gz")
    structure.setup_entities()
    for chain in structure[0]:
        for residue in chain:
            if residue.entity_id != entity_id or residue.label_seq is None:
                continue
            s_index = residue.label_seq - hit["q.start"] + hit["s.start"]
            shift = by_index.get(s_index)
            if shift is None or shift["Comp_ID"] != residue.name:
                continue
            rows.append(
                {
                    "entry": entry,
                    "auth_chain": chain.name,
                    "resseq": residue.seqid.num,
                    "icode": residue.seqid.icode.strip(),
                    "bmrb": hit["entry_id"],
                    "shift_c": float(shift["Val"]),
                }
            )
shifts = pd.DataFrame(rows).drop_duplicates(["entry", "auth_chain", "resseq", "icode"])
print(
    f"{len(shifts)} C' shifts mapped, {shifts.entry.nunique()} proteins,"
    f" {shifts.bmrb.nunique()} BMRB entries"
)

d = pd.read_csv(N + "phase3/contacts_annotated.csv", keep_default_na=False)
d["icode"] = d.icode.astype(str)
d["auth_chain"] = d.auth_chain.astype(str)
d = d.sort_values(["entry", "chain", "resseq"])
d["resname_next"] = d.groupby(["entry", "chain"]).resname.shift(-1)
m = d.merge(shifts, on=["entry", "auth_chain", "resseq", "icode"])
m = m[(m.segment_end == 0) & ~m.cis & m.resname_next.notna()]
# shifts referenced inconsistently between entries: centre per BMRB entry
m["shift_c"] -= m.groupby("bmrb").shift_c.transform("mean")
print(f"{len(m)} residues with shift and contact ({m.entry.nunique()} proteins)")


def design(df, extra):
    blocks = [np.ones((len(df), 1))]
    blocks += [
        pd.get_dummies(df[cat], drop_first=True).to_numpy(float)
        for cat in ("resname", "resname_next", "ss")
    ]
    for ang in ("phi", "psi"):
        r = np.radians(df[ang])
        blocks += [
            np.column_stack([np.sin(r), np.cos(r), np.sin(2 * r), np.cos(2 * r)])
        ]
    blocks += [df[[c]].to_numpy(float) for c in extra]
    return np.column_stack(blocks)


def r2(df, extra):
    X, y = design(df, extra), df.shift_c.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2), beta[
        -len(extra) :
    ] if extra else []


shift_rows = []
for label, sub in (
    ("all", m),
    ("in window", m[m.window]),
    ("alpha", m[m.ss == "alpha"]),
):
    base, _ = r2(sub, [])
    print(f"\n{label}: n={len(sub)}, base R^2 {base:.3f}")
    for extra in (
        ["v_xc"],
        ["v_cl"],
        ["v_xc", "v_cl"],
        ["group_v_xc"],
        ["group_v_cl"],
        ["group_v_xc", "group_v_cl"],
        ["d", "theta"],
    ):
        value, beta = r2(sub, extra)
        shift_rows.append(
            {
                "subset": label,
                "n": len(sub),
                "proteins": sub.entry.nunique(),
                "added": "+".join(extra),
                "base_r2": base,
                "delta_r2": value - base,
            }
        )
        print(
            f"  + {' + '.join(extra):24s} dR^2 {value - base:+.4f}  coef "
            + " ".join(f"{b:+.3f}" for b in beta)
        )
pd.DataFrame(shift_rows).to_csv(
    RESULTS / "05_proteins/cprime_shift_r2.csv", index=False
)
m.to_csv(N + "phase3/cprime_shifts_contacts.csv", index=False)
