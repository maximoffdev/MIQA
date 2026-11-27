# MIQA

MIQA predicts the Interacting Quantum Atoms (IQA) energy decomposition of molecules
and proteins with graph neural networks. For each structure it returns

- QTAIM atomic charges q(A) and atomic dipoles,
- the intra-atomic energy of every atom and its parts (kinetic energy, nuclear
  attraction, classical and exchange-correlation electron repulsion),
- for every atom pair within 6 Å: the interaction energy E_inter and its classical
  (V_cl) and exchange-correlation (V_ee^X) parts.

The models are trained on DFT-IQA labels at M06-2X/jun-cc-pVDZ (Gaussian 16, AIMAll).

The code is a fork of [fairchem](https://github.com/facebookresearch/fairchem) v2: the
models use the eSCN-MD backbone of UMA with IQA-specific output heads and are trained
from scratch.

## IQA Viewer
The [IQA Viewer](https://iqa-viewer-lemon.vercel.app/) runs the same models in the
browser and displays the decomposition in 3D. It also reads the JSON files written by
`inference/miqa_predict.py`.

## Installation

```bash
git clone <this repository>
cd fairchem
pip install -e packages/fairchem-core
pip install openbabel-wheel   # protonation of PDB input
```

`experiments/npistar/environment/miqa.yml` pins the environment used for the paper
(Python 3.12); install the repository into it with the `pip install -e` line above.

## Models

| Model | Predicts | Training config |
|---|---|---|
| subterms | intra-atomic and pairwise IQA terms | `iqa_subterm_fractions_so2gate_triangle_attnnodes_closure_6A` |
| charge, conditioned on the total charge | q(A); for small molecules | `iqa_charge_fulltrain_so2head_triangle` |
| charge, unconditioned | q(A); for peptides and proteins | `iqa_charge_nochg_fulltrain_so2head_triangle` |
| dipole | atomic dipoles | `iqa_dipole_atomchg_sigma0p05_6A_so2head_triangle` |

The subterm and dipole models take the predicted charges as input, so a prediction
runs a charge model first. Trained elements: H, C, N, O, F, P, S, Cl.

Weights: download link added on publication. Set `MIQA_CHECKPOINT_DIR` to the folder
that contains the four run directories (`<run>/checkpoints/best_val_checkpoint/inference_ckpt.pt`,
run names in `src/fairchem/core/calculate/paper_models.py`).

## Prediction

Command line, for `.xyz` (total charge as `charge=<int>` in the comment line) and
`.pdb` (protonated with Open Babel), single files or directories:

```bash
python inference/miqa_predict.py inference/example.xyz --out example.csv
python inference/miqa_predict.py protein.pdb --out protein.json --format json \
    --select "A:44-46" --group "CO45=A:45@C+O" --group "CO46=A:46@C+O"
```

Output, selections and groups are described in `inference/README.md`. A JSON output
file can be opened in the [IQA Viewer](https://iqa-viewer-lemon.vercel.app/) (upload
the `.json` file).

Python:

```python
from ase.build import molecule

from fairchem.core.calculate.iqa_pipeline import KCAL_PER_EV, MIQAPipeline
from fairchem.core.calculate.paper_models import paper_checkpoints

pipeline = MIQAPipeline(paper_checkpoints("conditioned"), device="cpu")
prediction = pipeline.predict(molecule("CH3CONH2"), total_charge=0)
prediction.charges                            # q(A) in e
e_inter, v_cl, v_xc = prediction.pair_terms(1, 2)
print(v_xc * KCAL_PER_EV)                     # V_ee^X of the C-N pair, kcal/mol
```

`MIQAPrediction` (in `src/fairchem/core/calculate/iqa_pipeline.py`) holds all per-atom
and per-pair terms in eV; `fragment_interaction` sums them between two groups of atoms.

## Training

Training data are one `.pkl` file per molecule with positions, atomic numbers and the
AIMAll terms (format in `src/fairchem/core/datasets/iqa_pkl_dataset.py`), split into
`train/` and `val/` folders. With `MIQA_DATA_DIR` pointing to that folder and
`MIQA_RUN_DIR` to an output folder:

```bash
fairchem -c configs/uma/training_release/iqa_charge_fulltrain_so2head_triangle.yaml
```

The base configs default to `cluster/leipzig_cluster.yaml` (SLURM, 4 GPUs);
`cluster=local` runs a small local test. Copy one of them for another cluster.
Element references are in `configs/uma/training_release/element_refs/`
(computed with `src/fairchem/core/scripts/iqa_isolated_atom_refs.py`); target
normalizers come from `src/fairchem/core/scripts/iqa_compute_normalizers.py`.

## Repository

| Path | Content |
|---|---|
| `src/fairchem/core/models/uma/escn_md.py` | IQA output heads (charge, dipole, intra-atomic and pair terms) |
| `src/fairchem/core/models/uma/nn/` | triangle attention, SO(2) heads, fraction closure |
| `src/fairchem/core/datasets/iqa_pkl_dataset.py` | IQA data set |
| `src/fairchem/core/calculate/` | inference pipeline (`iqa_pipeline.py`, `miqa_inference.py`, `paper_models.py`) |
| `configs/uma/training_release/iqa_*.yaml` | training configs |
| `inference/` | command-line prediction and example |
| `experiments/npistar/` | backbone n→π\* study of the paper (pipeline, data, results, figures; own README) |
| `tests/core/` | tests of the IQA heads, data set, references, metrics and inference |

Tests (need the `dev` and `extras` dependencies):

```bash
pip install -e "packages/fairchem-core[dev,extras]"
pytest tests/core/models/uma/test_iqa_heads.py tests/core/datasets/test_iqa_pkl_dataset.py \
    tests/core/calculate/test_miqa_inference.py
```

## License

The code is MIT-licensed (`LICENSE.md`, inherited from fairchem). The experiments use
the UMA model for geometry optimization; its weights are under the FAIR Chemistry
License and are downloaded from Hugging Face after accepting it. OMol25 data are under
CC BY 4.0.

## Citation

Hoffmann, M. et al. A Quantum Lens on Molecular Design: A Machine-Learned Energy
Function from Interacting Quantum Atoms. Preprint at
https://doi.org/10.64898/2026.03.03.709242 (2026).
