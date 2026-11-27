"""Go/no-go check: MIQA vs DFT-IQA on carbonyl O...C=O contacts of labelled molecules.

Runs the full inference pipeline (predicted q(A), as on new structures) on IQA pkls
and compares, per atom pair, E_inter, V_cl and V_xc with the AIMAll labels. Rows are
written for every pair of a carbonyl oxygen O(X) and the carbon C(Y) of another
carbonyl group within ``--max-contact`` A (``kind=contact`` below ``--max-bd``,
``kind=far`` above it), plus a per-molecule summary over all pairs.

Carbonyls, theta and the bond separation are defined in
``fairchem.core.calculate.carbonyl_contacts``.

Example
-------
    python -m fairchem.core.scripts.npistar_contact_validation \\
        --pkl-dirs .../test/5smallPeptides --charge-model conditioned \\
        --out contacts.csv --summary summary.csv --device cuda
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from fairchem.core.calculate.carbonyl_contacts import carbonyl_contacts, carbonyls
from fairchem.core.calculate.iqa_pipeline import MIQAPipeline
from fairchem.core.calculate.paper_models import CHARGE_RUNS, paper_checkpoints
from fairchem.core.datasets.iqa_pkl_dataset import Ht_to_eV, bohr_to_angstrom

PAIR_LABELS = {
    "e_inter": "E_IQA_Inter(A,B)/2",
    "v_cl": "VC_IQA_Inter(A,B)/2",
    "v_xc": "VX_IQA_Inter(A,B)/2",
}


def label_pair_sums(d: dict, natoms: int) -> dict[str, np.ndarray]:
    """Pair labels summed over both directions, as dense (N, N) arrays in eV."""
    edge_index = np.asarray(d["edge_index"])
    sums = {}
    for name, key in PAIR_LABELS.items():
        dense = np.zeros((natoms, natoms))
        np.add.at(
            dense,
            (edge_index[0], edge_index[1]),
            np.asarray(d[key], dtype=np.float64).reshape(-1),
        )
        sums[name] = Ht_to_eV(torch.as_tensor(dense + dense.T)).numpy()
    return sums


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pkl-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--charge-model", choices=list(CHARGE_RUNS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-bd", type=float, default=3.6)
    parser.add_argument("--max-contact", type=float, default=6.0)
    parser.add_argument("--only-carbonyl-pairs", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    pipeline = MIQAPipeline(paper_checkpoints(args.charge_model), args.device)
    files = sorted(p for directory in args.pkl_dirs for p in directory.glob("*.pkl"))
    files = files[args.shard :: args.num_shards][: args.limit]
    print(f"{len(files)} pkls")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.out.open("w", newline="") as out,
        args.summary.open("w", newline="") as summ,
    ):
        rows = csv.writer(out)
        rows.writerow(
            ["file", "kind", "o", "c", "d", "theta", "bonds_apart"]
            + [f"{n}_{s}" for n in PAIR_LABELS for s in ("dft", "miqa")]
            + ["q_o_dft", "q_o_miqa", "q_c_dft", "q_c_miqa"]
        )
        summary = csv.writer(summ)
        summary.writerow(
            ["file", "natoms", "n_carbonyl", "q_mae"]
            + [f"{n}_mae_6A" for n in PAIR_LABELS]
        )
        for path in files:
            with path.open("rb") as handle:
                d = pickle.load(handle)
            numbers = np.asarray(d["atomic_numbers"]).astype(int).reshape(-1)
            positions = bohr_to_angstrom(
                torch.as_tensor(np.asarray(d["pos"]), dtype=torch.float64)
            ).numpy()
            groups = carbonyls(numbers, positions)
            if args.only_carbonyl_pairs and len(groups) < 2:
                continue
            total_charge = round(float(np.asarray(d["q_total"])))
            pred = pipeline.predict(
                Atoms(numbers=numbers, positions=positions), total_charge
            )
            labels = label_pair_sums(d, len(numbers))
            q_dft = np.asarray(d["q(A)"], dtype=np.float64).reshape(-1)

            i, j = pred.pairs[:, 0], pred.pairs[:, 1]
            predicted = {"e_inter": pred.e_inter, "v_cl": pred.v_cl, "v_xc": pred.v_xc}
            summary.writerow(
                [
                    path.name,
                    len(numbers),
                    len(groups),
                    np.abs(pred.charges - q_dft).mean(),
                ]
                + [np.abs(predicted[n] - labels[n][i, j]).mean() for n in PAIR_LABELS]
            )

            lookup = pred.pair_lookup()
            for contact in carbonyl_contacts(numbers, positions, args.max_contact):
                o, c = contact.donor_x, contact.acceptor_c
                k = lookup[(min(o, c), max(o, c))]
                rows.writerow(
                    [
                        path.name,
                        "contact" if contact.distance < args.max_bd else "far",
                        o,
                        c,
                        contact.distance,
                        contact.theta,
                        contact.bonds_apart,
                    ]
                    + [
                        v
                        for n in PAIR_LABELS
                        for v in (labels[n][o, c], predicted[n][k])
                    ]
                    + [q_dft[o], pred.charges[o], q_dft[c], pred.charges[c]]
                )
            out.flush()
            summ.flush()


if __name__ == "__main__":
    main()
