"""Download PDB entries and their RCSB metadata for the n->pi* showcase.

Entries are either all protein X-ray structures up to ``--max-resolution`` or an
explicit ``--ids`` list. Writes ``<out>/metadata.jsonl`` (one RCSB GraphQL record per
entry) and ``<out>/cif/<ID>.cif.gz``; files already present are skipped.

Example
-------
    python -m fairchem.core.scripts.npistar_fetch_pdb --max-resolution 1.0 \\
        --out /data/horse/ws/maho053h-iqa-training/data/npistar/pdb_subA
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
CIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
TIMEOUT_S = 120
GRAPHQL_CHUNK = 200

ENTRY_FIELDS = """
rcsb_id
struct { title }
exptl { method }
rcsb_entry_info {
  resolution_combined deposited_atom_count deposited_hydrogen_atom_count
  polymer_entity_count_protein deposited_modeled_polymer_monomer_count
  nonpolymer_bound_components
}
refine { ls_R_factor_R_free ls_R_factor_R_work pdbx_refine_id }
software { name classification }
rcsb_accession_info { deposit_date }
pdbx_database_related { db_name db_id content_type }
polymer_entities {
  rcsb_polymer_entity_container_identifiers { entity_id auth_asym_ids }
  entity_poly { rcsb_entity_polymer_type pdbx_seq_one_letter_code_can rcsb_non_std_monomers }
  rcsb_cluster_membership { cluster_id identity }
  rcsb_entity_source_organism { scientific_name }
}
"""


def search_entries_by_resolution(max_resolution: float) -> list[str]:
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_resolution,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "exptl.method",
                        "operator": "exact_match",
                        "value": "X-RAY DIFFRACTION",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_entity_polymer_type",
                        "operator": "exact_match",
                        "value": "Protein",
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {"return_all_hits": True},
    }
    response = requests.post(SEARCH_URL, json=query, timeout=TIMEOUT_S)
    response.raise_for_status()
    result = response.json()
    ids = [hit["identifier"] for hit in result["result_set"]]
    if len(ids) != result["total_count"]:
        raise RuntimeError(f"Got {len(ids)} ids, expected {result['total_count']}")
    return sorted(ids)


def fetch_metadata(pdb_ids: list[str]) -> list[dict]:
    records: list[dict] = []
    for start in range(0, len(pdb_ids), GRAPHQL_CHUNK):
        chunk = pdb_ids[start : start + GRAPHQL_CHUNK]
        id_list = ",".join(json.dumps(pdb_id) for pdb_id in chunk)
        query = f"{{ entries(entry_ids: [{id_list}]) {{ {ENTRY_FIELDS} }} }}"
        response = requests.post(GRAPHQL_URL, json={"query": query}, timeout=TIMEOUT_S)
        response.raise_for_status()
        payload = response.json()
        if "errors" in payload:
            raise RuntimeError(f"GraphQL errors: {payload['errors']}")
        entries = payload["data"]["entries"]
        returned = {entry["rcsb_id"] for entry in entries}
        missing = set(chunk) - returned
        if missing:
            raise RuntimeError(f"No metadata for {sorted(missing)}")
        records.extend(entries)
    return records


def download_cif(pdb_id: str, cif_dir: Path) -> None:
    target = cif_dir / f"{pdb_id}.cif.gz"
    if target.exists():
        return
    response = requests.get(CIF_URL.format(pdb_id=pdb_id), timeout=TIMEOUT_S)
    response.raise_for_status()
    partial = target.with_suffix(".gz.part")
    partial.write_bytes(response.content)
    partial.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--max-resolution", type=float)
    source.add_argument("--ids", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.ids is not None:
        pdb_ids = sorted({pdb_id.upper() for pdb_id in args.ids})
    else:
        pdb_ids = search_entries_by_resolution(args.max_resolution)
    print(f"{len(pdb_ids)} entries")

    args.out.mkdir(parents=True, exist_ok=True)
    records = fetch_metadata(pdb_ids)
    with (args.out / "metadata.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    cif_dir = args.out / "cif"
    cif_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda pdb_id: download_cif(pdb_id, cif_dir), pdb_ids))
    print(f"downloaded to {cif_dir}")


if __name__ == "__main__":
    main()
