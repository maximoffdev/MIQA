"""Checkpoints of the MIQA paper models (run directories under ``$MIQA_CHECKPOINT_DIR``).

Charge model by system size: the total-charge-conditioned one for small molecules,
the unconditioned one for peptides with several residues and proteins. Geometries
(minima, MD, relaxed models) come from UMA-s-1p1 (``uma_unit``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from fairchem.core import pretrained_mlip
from fairchem.core.calculate.iqa_pipeline import MIQACheckpoints
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

if TYPE_CHECKING:
    from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit

CHARGE_RUNS = {
    "conditioned": "202611-0415-2605-7719",
    "unconditioned": "202611-0415-2614-dd9d",
}
SUBTERM_RUN = "202611-0517-0648-cf0d"
DIPOLE_RUN = "202611-0414-5812-1217"
UMA_MODEL = "uma-s-1p1"
# experts merged for one fixed composition (reload per composition): CPU settings,
# since ``turbo`` needs torch.compile, which fails on CPU
UMA_MERGED_CPU = InferenceSettings(
    tf32=False,
    activation_checkpointing=False,
    merge_mole=True,
    compile=False,
    wigner_cuda=False,
    external_graph_gen=False,
    internal_graph_gen_version=2,
)


def checkpoint_dir() -> Path:
    """Directory of the paper runs, from the environment variable MIQA_CHECKPOINT_DIR."""
    value = os.environ.get("MIQA_CHECKPOINT_DIR")
    if not value:
        raise RuntimeError(
            "Set MIQA_CHECKPOINT_DIR to the directory of the MIQA paper runs"
        )
    return Path(value)


def checkpoint(run: str) -> Path:
    path = (
        checkpoint_dir()
        / run
        / "checkpoints"
        / "best_val_checkpoint"
        / "inference_ckpt.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def paper_checkpoints(charge_model: str) -> MIQACheckpoints:
    if charge_model not in CHARGE_RUNS:
        raise ValueError(
            f"charge_model must be one of {list(CHARGE_RUNS)}, got {charge_model!r}"
        )
    return MIQACheckpoints(
        charge=checkpoint(CHARGE_RUNS[charge_model]),
        subterms=checkpoint(SUBTERM_RUN),
        dipole=checkpoint(DIPOLE_RUN),
    )


def uma_unit(merge_mole: bool, device: Literal["cuda", "cpu"]) -> MLIPPredictUnit:
    return pretrained_mlip.get_predict_unit(
        UMA_MODEL,
        inference_settings=UMA_MERGED_CPU if merge_mole else "default",
        device=device,
    )
