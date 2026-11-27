# MIQA inference

`miqa_predict.py` predicts QTAIM atomic charges, atomic dipoles and IQA energy terms
for PDB and XYZ files with the MIQA paper models. The code lives in
`src/fairchem/core/calculate/miqa_inference.py`.

## Setup

Use the environment `experiments/npistar/environment/miqa.yml` with this repository
installed (`pip install -e packages/fairchem-core`). Set `MIQA_CHECKPOINT_DIR` to the
folder that holds the run directories of the paper models (listed in
`src/fairchem/core/calculate/paper_models.py`).

## Usage

```bash
# one structure -> one file
python inference/miqa_predict.py inference/example.xyz --out example.csv

# a protein, selected residues and two aggregated groups, JSON output
python inference/miqa_predict.py protein.pdb --out protein.json --format json \
    --select "A:44-46" --group "CO45=A:45@C+O" --group "CO46=A:46@C+O"

# a directory -> one output file per structure
python inference/miqa_predict.py structures/ --out predictions/
```

| Input | Total charge | Charge model |
|---|---|---|
| `.xyz` (one structure) | from the comment line, `charge=<int>` (see `example.xyz`) | conditioned on the total charge |
| `.pdb` without hydrogens | protonated by Open Babel at `--ph` (default 7.4); sum of the formal charges it assigns | unconditioned |
| `.pdb` with hydrogens | `--no-protonate --charge <int>` | unconditioned |

PDB files must have element columns, one model and no alternate locations. Bond orders
of standard residues come from Open Babel's residue templates; other residues
(ligands) keep Open Babel's perceived bond orders. Added hydrogens sit at ideal
positions without optimization. Check the total charge in the output.

## Selections and groups

The prediction always covers the whole structure. `--select` restricts the atom and
pair output; `--group NAME=SELECTION` (repeatable) sums over atoms.

| Item | Meaning |
|---|---|
| `12`, `0-5` | atom indices, 0-based, ranges inclusive |
| `A:75`, `A:75-77`, `A:75B` | whole residues, `chain:resseq[icode]`; blank chain `:75` |
| `A:75@C+O` | named atoms of residues |

Items are comma-separated and each must match at least one atom. Residue numbers,
chains and atom names are those of the input PDB. Added hydrogens are named H plus
the name of their heavy atom (`HN`, `HCA`, `HCB1`, `HCB2`).

## Output

All rows have a `record` column. In JSON, the records are grouped by this kind and
stored next to the fields read by the IQA Viewer (see below).

| Record | Content |
|---|---|
| `structure` | name, number of atoms, total charge, charge model |
| `atom` | label, residue fields, coordinates, charge, atomic dipole (x, y, z, norm), `e_intra`, `kinetic`, `vne_aa`, `vee_c_aa`, `vee_x_aa` |
| `pair` | the two atoms, distance, `e_inter`, `v_cl`, `v_xc` (V^X_ee); pairs within the model's 6 Å cutoff only |
| `group` | size, net charge, summed atomic terms, and `e_inter`, `v_cl`, `v_xc` between the group's own atoms |
| `group_pair` | net charges and `e_inter`, `v_cl`, `v_xc` between two disjoint groups (overlapping groups get no row) |

Energies are in kcal/mol, charges in e, dipoles in Debye and distances in Å. Group sums
include, for atom pairs beyond the cutoff, the point-charge interaction
q_A q_B / R_AB as `v_cl` and `e_inter`, with `v_xc` = 0.

## IQA Viewer

[IQA Viewer](https://iqa-viewer-lemon.vercel.app/): 
Inference and visualization of MIQA predictions. Structures can be loaded directly from PubChem or the PDB, also .xyz and .pdb files can be uploaded for running prediction and visualizaiton.

A JSON output file can be used as input there to see the
prediction in 3D. Besides the record lists, the file carries the viewer's fields, for
the whole structure regardless of `--select`, in the viewer's units:

| Field | Content |
|---|---|
| `name`, `formula`, `atomCount` | structure name, Hill formula, number of atoms |
| `pos`, `atomic_numbers` | coordinates (Å) and atomic numbers |
| `E_IQA_A` | atomic total energy E_intra(A) + Σ_B E_inter(A,B)/2 over the pairs in `edges` (Hartree) |
| `q_A` | atomic charges (e) |
| `Mu_A`, `Mu_A_mag` | atomic dipoles and their norms (e·Bohr) |
| `edges` | pairs within the 6 Å cutoff, once each with `src` < `dst`: `E_inter` is half the pair energy, E_inter(A,B)/2 (Hartree), and `distance` (Å) |
