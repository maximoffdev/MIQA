"""MIQA predictions (QTAIM charges, atomic dipoles, IQA terms) for PDB and XYZ files.

    python inference/miqa_predict.py example.xyz --out example.csv
    python inference/miqa_predict.py protein.pdb --out protein.json --format json \\
        --select A:5-7 --group "O4=A:4@O" --group "C5=A:5@C"
    python inference/miqa_predict.py structures/ --out predictions/

JSON output also loads in the IQA Viewer (https://iqa-viewer-lemon.vercel.app/).
Needs MIQA_CHECKPOINT_DIR (the directory of the paper model runs). See README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fairchem.core.calculate.iqa_pipeline import MIQAPipeline
from fairchem.core.calculate.miqa_inference import (
    CHARGE_MODEL_BY_SUFFIX,
    prediction_records,
    read_structure,
    select,
    viewer_molecule,
    write_records,
)
from fairchem.core.calculate.paper_models import paper_checkpoints

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "input", type=Path, help=".pdb or .xyz file, or a directory of them"
)
parser.add_argument("--out", type=Path, required=True, help="file, or directory")
parser.add_argument("--format", choices=["csv", "json"], default="csv")
parser.add_argument("--select", help="atoms to report, e.g. '0-5,12' or 'A:75-77'")
parser.add_argument(
    "--group", action="append", default=[], help="NAME=SELECTION, aggregated"
)
parser.add_argument("--ph", type=float, default=7.4, help="PDB protonation pH")
parser.add_argument(
    "--no-protonate",
    action="store_true",
    help="PDB already has hydrogens; needs --charge",
)
parser.add_argument("--charge", type=int, help="total charge with --no-protonate")
parser.add_argument("--device", default="cpu")
args = parser.parse_args()

paths = (
    sorted(
        p for p in args.input.iterdir() if p.suffix.lower() in CHARGE_MODEL_BY_SUFFIX
    )
    if args.input.is_dir()
    else [args.input]
)
if not paths:
    parser.error(f"no .pdb or .xyz files in {args.input}")
if any("=" not in g for g in args.group):
    parser.error("--group takes NAME=SELECTION")
groups = dict(g.split("=", 1) for g in args.group)
pipelines: dict[str, MIQAPipeline] = {}
for path in paths:
    structure = read_structure(
        path, None if args.no_protonate else args.ph, args.charge
    )
    model = structure.charge_model
    if model not in pipelines:
        pipelines[model] = MIQAPipeline(paper_checkpoints(model), args.device)
    prediction = pipelines[model].predict(structure.atoms, structure.total_charge)
    records = prediction_records(
        structure,
        prediction,
        select(args.select, structure.labels) if args.select else None,
        {name: select(spec, structure.labels) for name, spec in groups.items()},
    )
    out = args.out / f"{path.stem}.{args.format}" if args.input.is_dir() else args.out
    molecule = viewer_molecule(structure, prediction) if args.format == "json" else None
    write_records(records, out, args.format, molecule)
    print(
        f"{path.name}: {len(structure.labels)} atoms, charge {structure.total_charge}, "
        f"{model} charge model -> {out}"
    )
