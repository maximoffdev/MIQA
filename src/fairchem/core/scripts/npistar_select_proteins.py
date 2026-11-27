"""Non-redundant subset of the sub-Å protein entries for the Phase 3 MIQA runs.

Reads ``metadata.jsonl`` written by ``npistar_fetch_pdb.py`` and the RCSB entity
clusters at 30 % identity (``clusters-by-entity-30.txt``, one cluster of
``<ID>_<entity>`` per line). Entries pass if they have no non-standard monomers, at
least ``--min-residues`` modelled residues, at most ``--max-atoms`` deposited atoms
and R_free <= ``--max-rfree``. Passing entries are taken best resolution first
(then R_free); an entry is skipped if any of its protein entities is in a cluster
already taken. Writes a CSV with resolution, R_free, refinement software and size.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-residues", type=int, default=30)
    parser.add_argument("--max-atoms", type=int, default=6000)
    parser.add_argument("--max-rfree", type=float, default=0.20)
    args = parser.parse_args()

    cluster_of: dict[str, int] = {}
    with args.clusters.open() as handle:
        for k, line in enumerate(handle):
            for member in line.split():
                cluster_of[member] = k

    candidates = []
    counts = {"total": 0, "non_standard": 0, "size": 0, "rfree": 0, "no_cluster": 0}
    with args.metadata.open() as handle:
        for line in handle:
            record = json.loads(line)
            counts["total"] += 1
            entities = [
                e
                for e in record["polymer_entities"]
                if e["entity_poly"]["rcsb_entity_polymer_type"] == "Protein"
            ]
            info = record["rcsb_entry_info"]
            if any(e["entity_poly"]["rcsb_non_std_monomers"] for e in entities):
                counts["non_standard"] += 1
                continue
            n_res = info["deposited_modeled_polymer_monomer_count"]
            if (
                n_res < args.min_residues
                or info["deposited_atom_count"] > args.max_atoms
            ):
                counts["size"] += 1
                continue
            rfree = [r["ls_R_factor_R_free"] for r in record["refine"] or []]
            if not rfree or rfree[0] is None or rfree[0] > args.max_rfree:
                counts["rfree"] += 1
                continue
            entity_ids = [
                f"{record['rcsb_id']}_{e['rcsb_polymer_entity_container_identifiers']['entity_id']}"
                for e in entities
            ]
            if any(i not in cluster_of for i in entity_ids):
                counts["no_cluster"] += 1
                continue
            candidates.append(
                {
                    "entry": record["rcsb_id"],
                    "resolution": min(info["resolution_combined"]),
                    "rfree": rfree[0],
                    "refinement": ";".join(
                        sorted(
                            {
                                s["name"]
                                for s in record["software"] or []
                                if s["classification"] == "refinement"
                            }
                        )
                    ),
                    "n_residues": n_res,
                    "deposited_atoms": info["deposited_atom_count"],
                    "deposited_h": info["deposited_hydrogen_atom_count"],
                    "clusters": ";".join(str(cluster_of[i]) for i in entity_ids),
                }
            )

    candidates.sort(key=lambda c: (c["resolution"], c["rfree"]))
    taken: set[str] = set()
    selected = []
    for candidate in candidates:
        clusters = set(str(candidate["clusters"]).split(";"))
        if clusters & taken:
            continue
        taken |= clusters
        selected.append(candidate)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(counts, f"{len(candidates)} pass filters, {len(selected)} non-redundant")


if __name__ == "__main__":
    main()
