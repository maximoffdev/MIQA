"""Match PDB protein entities to BMRB entries by sequence and download their shifts.

Reads ``metadata.jsonl`` written by ``npistar_fetch_pdb``. Every distinct protein
sequence of at least ``--min-length`` residues is searched against BMRB (BLAST via the
BMRB API). A hit is kept if it has at least ``--min-identity`` percent identity over
at least ``--min-coverage`` of the query, its title does not suggest a non-native
state, and its entry has backbone shifts. Writes ``<out>/matches.jsonl`` (one line per
distinct sequence with its PDB entities and accepted BMRB hits) and
``<out>/shifts/<bmrb_id>.json`` (the backbone C, CA, N, H shifts).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

BMRB_API = "https://api.bmrb.io/v2"
TIMEOUT_S = 120
BACKBONE_ATOMS = {"C", "CA", "N", "H"}
NON_NATIVE_WORDS = ("unfold", "denatur", "urea", "guanidin", "molten", "fibril")


def protein_sequences(metadata_path: Path, min_length: int) -> dict[str, list[str]]:
    """Map each distinct canonical sequence to the ``<PDB>_<entity>`` ids carrying it."""
    by_sequence: dict[str, list[str]] = {}
    with metadata_path.open() as handle:
        for line in handle:
            entry = json.loads(line)
            for entity in entry["polymer_entities"]:
                poly = entity["entity_poly"]
                if poly["rcsb_entity_polymer_type"] != "Protein":
                    continue
                sequence = poly["pdbx_seq_one_letter_code_can"].replace("\n", "")
                if len(sequence) < min_length:
                    continue
                entity_id = entity["rcsb_polymer_entity_container_identifiers"][
                    "entity_id"
                ]
                by_sequence.setdefault(sequence, []).append(
                    f"{entry['rcsb_id']}_{entity_id}"
                )
    return by_sequence


def search_bmrb(sequence: str) -> list[dict]:
    response = requests.get(
        f"{BMRB_API}/search/fasta/{sequence}",
        params={"type": "polymer", "e_val": "1e-10"},
        timeout=TIMEOUT_S,
    )
    response.raise_for_status()
    return response.json()


def accepted_hits(
    hits: list[dict], query_length: int, min_identity: float, min_coverage: float
) -> list[dict]:
    accepted = []
    for hit in hits:
        coverage = hit["alignment_length"] / query_length
        title = hit["entry_title"].lower()
        if hit["percent_id"] < min_identity or coverage < min_coverage:
            continue
        if any(word in title for word in NON_NATIVE_WORDS):
            continue
        accepted.append(hit)
    return accepted


def download_backbone_shifts(bmrb_id: str, shifts_dir: Path) -> bool:
    """Save the backbone shifts; False if the entry has none (e.g. relaxation only)."""
    target = shifts_dir / f"{bmrb_id}.json"
    if target.exists():
        return True
    response = requests.get(
        f"{BMRB_API}/entry/{bmrb_id}",
        params={"loop": "Atom_chem_shift"},
        timeout=TIMEOUT_S,
    )
    response.raise_for_status()
    loops = response.json()[bmrb_id]["Atom_chem_shift"]
    rows: list[dict[str, str]] = []
    for loop in loops:
        tags: list[str] = loop["tags"]
        for values in loop["data"]:
            row = dict(zip(tags, values, strict=True))
            if row["Atom_ID"] in BACKBONE_ATOMS:
                rows.append(row)
    if not rows:
        return False
    target.write_text(json.dumps(rows))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-length", type=int, default=30)
    parser.add_argument("--min-identity", type=float, default=98.0)
    parser.add_argument("--min-coverage", type=float, default=0.9)
    parser.add_argument("--pause-s", type=float, default=0.3)
    args = parser.parse_args()

    shifts_dir = args.out / "shifts"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    by_sequence = protein_sequences(args.metadata, args.min_length)
    print(f"{len(by_sequence)} distinct protein sequences")

    n_matched = 0
    with (args.out / "matches.jsonl").open("w") as handle:
        for sequence, entity_ids in by_sequence.items():
            hits = accepted_hits(
                search_bmrb(sequence),
                len(sequence),
                args.min_identity,
                args.min_coverage,
            )
            hits = [
                hit
                for hit in hits
                if download_backbone_shifts(hit["entry_id"], shifts_dir)
            ]
            handle.write(
                json.dumps(
                    {"entities": entity_ids, "sequence": sequence, "bmrb_hits": hits}
                )
                + "\n"
            )
            n_matched += bool(hits)
            time.sleep(args.pause_s)
    print(f"{n_matched} sequences with BMRB shifts")


if __name__ == "__main__":
    main()
