"""Per-residue DSSP secondary structure and B-factors of the deposited structures.

Runs in the structure-prep env (gemmi, mkdssp)::

    /data/horse/ws/maho053h-iqa-training/conda_npistar/bin/python \\
        src/fairchem/core/scripts/npistar_protein_annotations.py \\
        --selected .../phase3/selected.csv --cif-dir .../pdb_subA/cif \\
        --out .../phase3/annotations.csv

For each entry: first model, altloc A, protein chains. DSSP (``mkdssp`` 4; P =
polyproline II) runs on that model, with its mmCIF output mapped back to author
numbering. Rows are keyed by entry, auth chain, residue number and insertion code,
the keys of
``npistar_protein_contacts.py``; B-factors are those of C(i), O(i) and N(i).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import gemmi


def dssp_codes(
    structure: gemmi.Structure, mkdssp: Path
) -> dict[tuple[str, int, str], str]:
    """DSSP code per (auth chain, residue number, insertion code); '-' for none."""
    with tempfile.TemporaryDirectory() as tmp:
        cif, out = Path(tmp) / "in.cif", Path(tmp) / "out.cif"
        structure.make_mmcif_document().write_file(str(cif))
        result = subprocess.run(
            [str(mkdssp), "--output-format", "mmcif", str(cif), str(out)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(f"mkdssp failed: {result.stderr}")
        table = (
            gemmi.cif.read(str(out))
            .sole_block()
            .find(
                "_dssp_struct_summary.",
                ["label_asym_id", "label_seq_id", "secondary_structure"],
            )
        )
    auth = {
        (residue.subchain, residue.label_seq): (
            chain.name,
            residue.seqid.num,
            residue.seqid.icode.strip(),
        )
        for chain in structure[0]
        for residue in chain
    }
    return {
        auth[(row[0], int(row[1]))]: "-" if row[2] == "." else row[2] for row in table
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--cif-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mkdssp",
        type=Path,
        default=Path("/data/horse/ws/maho053h-iqa-training/conda_npistar/bin/mkdssp"),
    )
    args = parser.parse_args()

    with args.selected.open() as handle:
        entries = [row["entry"] for row in csv.DictReader(handle)]
    rows = []
    for entry in entries:
        structure = gemmi.read_structure(str(args.cif_dir / f"{entry}.cif.gz"))
        structure.setup_entities()
        structure.remove_alternative_conformations()
        structure.remove_hydrogens()
        while len(structure) > 1:
            del structure[1]
        structure.remove_ligands_and_waters()
        structure.assign_label_seq_id()
        codes = dssp_codes(structure, args.mkdssp)
        for chain in structure[0]:
            for residue in chain:
                key = (chain.name, residue.seqid.num, residue.seqid.icode.strip())
                if key not in codes:
                    continue
                b = {
                    name: residue[name][0].b_iso if residue.find_atom(name, "*") else ""
                    for name in ("C", "O", "N")
                }
                rows.append(
                    {
                        "entry": entry,
                        "auth_chain": key[0],
                        "resseq": key[1],
                        "icode": key[2],
                        "dssp": codes[key],
                        "b_c": b["C"],
                        "b_o": b["O"],
                        "b_n": b["N"],
                    }
                )
        print(entry, len(codes), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
