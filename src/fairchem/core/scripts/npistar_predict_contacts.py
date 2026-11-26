"""MIQA E_inter, V_cl, V_xc of (thio)carbonyl X...C=X contacts in xyz structures.

Every ``*.xyz`` in ``--xyz-dir`` is predicted with the paper models (closed-shell,
total charge ``--total-charge``); one row per X(i)...C(j) contact closer than
``--max-distance`` A, with the atom pair and the group interaction of the two C=X
groups (sum over their 2 x 2 atom pairs). Energies in kcal/mol.

Example
-------
    python -m fairchem.core.scripts.npistar_predict_contacts \\
        --xyz-dir .../curated/bartlett2013_fragments --charge-model unconditioned \\
        --out bartlett_contacts.csv --device cpu
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ase.io import read

from fairchem.core.calculate.carbonyl_contacts import carbonyl_contacts
from fairchem.core.calculate.iqa_pipeline import (
    KCAL_PER_EV,
    MIQACheckpoints,
    MIQAPipeline,
)
from fairchem.core.calculate.paper_models import CHARGE_RUNS, paper_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xyz-dir", type=Path, required=True)
    parser.add_argument("--charge-model", choices=list(CHARGE_RUNS), required=True)
    parser.add_argument("--total-charge", type=int, default=0)
    parser.add_argument("--max-distance", type=float, default=3.6)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    checkpoints: MIQACheckpoints = paper_checkpoints(args.charge_model)
    pipeline = MIQAPipeline(checkpoints, args.device)
    files = sorted(
        p for p in args.xyz_dir.glob("*.xyz") if p.stem not in set(args.exclude)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["structure", "donor_x", "acceptor_c", "d", "theta", "bonds_apart"]
            + ["e_inter", "v_cl", "v_xc", "q_donor_x", "q_acceptor_c"]
            + ["group_e_inter", "group_v_cl", "group_v_xc"]
        )
        for path in files:
            atoms = read(path)
            numbers, positions = atoms.get_atomic_numbers(), atoms.get_positions()
            contacts = carbonyl_contacts(numbers, positions, args.max_distance)
            if not contacts:
                continue
            pred = pipeline.predict(atoms, args.total_charge)
            lookup = pred.pair_lookup()
            for contact in contacts:
                x, c = contact.donor_x, contact.acceptor_c
                k = lookup[(min(x, c), max(x, c))]
                group = [
                    lookup[(min(a, b), max(a, b))]
                    for a in (contact.donor_c, contact.donor_x)
                    for b in (contact.acceptor_c, contact.acceptor_x)
                ]
                writer.writerow(
                    [path.stem, x, c, contact.distance, contact.theta]
                    + [contact.bonds_apart]
                    + [
                        pred.e_inter[k] * KCAL_PER_EV,
                        pred.v_cl[k] * KCAL_PER_EV,
                        pred.v_xc[k] * KCAL_PER_EV,
                        pred.charges[x],
                        pred.charges[c],
                        pred.e_inter[group].sum() * KCAL_PER_EV,
                        pred.v_cl[group].sum() * KCAL_PER_EV,
                        pred.v_xc[group].sum() * KCAL_PER_EV,
                    ]
                )
            handle.flush()


if __name__ == "__main__":
    main()
