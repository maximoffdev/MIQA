"""MIQA on arbitrary structures: charge model -> q(A) -> subterm and dipole models.

The subterm and dipole models are conditioned on the QTAIM atomic charges q(A), so a
new structure first goes through a charge model. Its charges are shifted uniformly to
sum to the integer total charge, as the training charges do.

Graphs mirror the training data: isolated systems without cell or PBC, all ordered
atom pairs within each model's cutoff. Pair outputs are labels X(A,B)/2 per directed
edge; the pair values below sum both directions. Energies are in eV, charges in e,
atomic dipoles in Debye. The dipole model predicts AIMAll ``Mu(A)`` =
Mu_Intra(A) + Mu_Bond(A), whose sum over atoms is the molecular dipole.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import torch

from fairchem.core.calculate.iqa import slice_by_property
from fairchem.core.datasets import data_list_collater
from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.datasets.iqa_pkl_dataset import Ht_to_eV, angstrom_to_bohr
from fairchem.core.modules.iqa_coulomb import point_charge_pair_energy
from fairchem.core.units.mlip_unit import load_predict_unit
from fairchem.core.units.mlip_unit.api.inference import inference_settings_default

if TYPE_CHECKING:
    from pathlib import Path

    from ase import Atoms

    from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit

DEBYE_PER_AU = 2.5417464519485975
KCAL_PER_EV = 23.060548
# elements of the MIQA training data
MIQA_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl"})
SUBTERM_ATOM_FRACTIONS = {
    "kinetic": "iqa_kinetic_frac",
    "vne_aa": "iqa_vne_frac",
    "vee_c_aa": "iqa_vee_c_frac",
    "vee_x_aa": "iqa_vee_x_frac",
}
SUBTERM_EDGE_FRACTIONS = {
    "vne": "iqa_vne_ab_frac",
    "ven": "iqa_ven_ab_frac",
    "vee_c": "iqa_vee_c_ab_frac",
    "vee_x": "iqa_vee_x_ab_frac",
}


@dataclass(frozen=True)
class MIQACheckpoints:
    charge: Path
    subterms: Path
    dipole: Path


@dataclass(frozen=True)
class MIQAPrediction:
    """Per-atom arrays have shape (N,), dipoles (N, 3); pair arrays (P,) over the
    unordered pairs ``pairs`` (P, 2), i < j, within the subterm model's cutoff."""

    atomic_numbers: np.ndarray
    positions: np.ndarray
    total_charge: int
    charges: np.ndarray
    charge_shift: float
    atomic_dipoles: np.ndarray
    e_intra: np.ndarray
    kinetic: np.ndarray
    vne_aa: np.ndarray
    vee_c_aa: np.ndarray
    vee_x_aa: np.ndarray
    pairs: np.ndarray
    distances: np.ndarray
    e_inter: np.ndarray
    v_ne_en: np.ndarray
    v_nn: np.ndarray
    v_ee_c: np.ndarray
    v_ee_x: np.ndarray

    @property
    def v_cl(self) -> np.ndarray:
        """Classical (electrostatic) pair interaction V_ne + V_en + V_nn + V_ee^C."""
        return self.v_ne_en + self.v_nn + self.v_ee_c

    @property
    def v_xc(self) -> np.ndarray:
        """Exchange-correlation pair interaction V_ee^X."""
        return self.v_ee_x

    @cached_property
    def pair_index(self) -> dict[tuple[int, int], int]:
        """(i, j) with i < j -> row in the pair arrays."""
        return {(int(i), int(j)): k for k, (i, j) in enumerate(self.pairs)}

    def pair_lookup(self) -> dict[tuple[int, int], int]:
        return self.pair_index

    def pair_terms(self, a: int, b: int) -> tuple[float, float, float]:
        """(E_inter, V_cl, V_xc) of atoms a, b in eV.

        Pairs beyond the subterm model's cutoff get the point-charge tail
        q_a q_b / R from the predicted charges as V_cl and E_inter, and V_xc = 0.
        """
        key = (min(a, b), max(a, b))
        if key in self.pair_index:
            k = self.pair_index[key]
            return float(self.e_inter[k]), float(self.v_cl[k]), float(self.v_xc[k])
        distance = torch.as_tensor(
            [np.linalg.norm(self.positions[a] - self.positions[b])],
            dtype=torch.float64,
        )
        tail = float(
            point_charge_pair_energy(
                torch.as_tensor([self.charges[a]]),
                torch.as_tensor([self.charges[b]]),
                distance,
                pair_scale=1.0,
            )[0]
        )
        return tail, tail, 0.0


@dataclass(frozen=True)
class FragmentInteraction:
    """IQA terms summed over the atom pairs between two disjoint fragments (eV), the
    fragments' net charges (e) and the monopole energy q_a q_b / R of those net
    charges at the fragment centroids (eV)."""

    e_inter: float
    v_cl: float
    v_xc: float
    charge_a: float
    charge_b: float
    monopole: float


def fragment_interaction(
    pred: MIQAPrediction, a: list[int], b: list[int]
) -> FragmentInteraction:
    if set(a) & set(b):
        raise ValueError(f"Fragments share atoms {sorted(set(a) & set(b))}")
    terms = np.sum([pred.pair_terms(i, j) for i in a for j in b], axis=0)
    charge_a, charge_b = float(pred.charges[a].sum()), float(pred.charges[b].sum())
    distance = np.linalg.norm(
        pred.positions[a].mean(axis=0) - pred.positions[b].mean(axis=0)
    )
    monopole = float(
        point_charge_pair_energy(
            torch.as_tensor([charge_a]),
            torch.as_tensor([charge_b]),
            torch.as_tensor([distance], dtype=torch.float64),
            pair_scale=1.0,
        )[0]
    )
    return FragmentInteraction(
        float(terms[0]), float(terms[1]), float(terms[2]), charge_a, charge_b, monopole
    )


MIN_PAIR_DISTANCE = 0.5


def radius_graph(
    positions: torch.Tensor, cutoff: float, max_neighbors: int
) -> torch.Tensor:
    """All ordered pairs (source, target) with distance < cutoff, as (2, E)."""
    # exact pairwise differences: the matrix-product mode of cdist is not symmetric
    # to float precision, which splits pairs at the cutoff into one directed edge
    distances = torch.cdist(
        positions, positions, compute_mode="donot_use_mm_for_euclid_dist"
    )
    within = (distances < cutoff) & ~torch.eye(
        positions.shape[0], dtype=torch.bool, device=positions.device
    )
    if bool((within & (distances < MIN_PAIR_DISTANCE)).any()):
        raise ValueError(f"Atoms closer than {MIN_PAIR_DISTANCE} A (overlapping atoms)")
    max_found = int(within.sum(dim=1).max()) if positions.shape[0] > 1 else 0
    if max_found > max_neighbors:
        raise ValueError(
            f"An atom has {max_found} neighbors within {cutoff} A, more than the "
            f"model's max_neighbors={max_neighbors}; the training graph would truncate"
        )
    source, target = torch.nonzero(within, as_tuple=True)
    return torch.stack([source, target])


def build_atomic_data(
    atoms: Atoms,
    total_charge: int,
    cutoff: float,
    max_neighbors: int,
    task_name: str,
    atomic_charges: torch.Tensor | None,
) -> AtomicData:
    pos = torch.as_tensor(atoms.get_positions(), dtype=torch.float32)
    edge_index = radius_graph(pos, cutoff, max_neighbors)
    natoms = pos.shape[0]
    data = AtomicData(
        pos=pos,
        atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long),
        cell=torch.zeros(1, 3, 3, dtype=pos.dtype),
        pbc=torch.zeros(1, 3, dtype=torch.bool),
        natoms=torch.tensor([natoms], dtype=torch.long),
        edge_index=edge_index,
        cell_offsets=torch.zeros(edge_index.shape[1], 3, dtype=pos.dtype),
        nedges=torch.tensor([edge_index.shape[1]], dtype=torch.long),
        charge=torch.tensor([total_charge], dtype=torch.long),
        spin=torch.zeros(1, dtype=torch.long),
        fixed=torch.zeros(natoms, dtype=torch.long),
        tags=torch.zeros(natoms, dtype=torch.long),
        sid="miqa",
        dataset=task_name,
    )
    data.dataset_name = task_name
    if atomic_charges is not None:
        data.atomic_charges = atomic_charges.to(pos.dtype)
    return data


class MIQAModel:
    """One predict unit plus the graph settings of its backbone."""

    def __init__(self, checkpoint: Path, device: str) -> None:
        settings = inference_settings_default()
        settings.external_graph_gen = True
        self.unit: MLIPPredictUnit = load_predict_unit(
            str(checkpoint), inference_settings=settings, device=device
        )
        datasets = list(self.unit.dataset_to_tasks)
        if len(datasets) != 1:
            raise ValueError(f"{checkpoint} has datasets {datasets}, expected one")
        self.task_name = datasets[0]
        backbone = self.unit.model.module.backbone
        self.cutoff = float(backbone.cutoff)
        self.max_neighbors = int(backbone.max_neighbors)

    def predict(
        self, atoms: Atoms, total_charge: int, atomic_charges: torch.Tensor | None
    ) -> tuple[AtomicData, dict[str, np.ndarray]]:
        data = build_atomic_data(
            atoms,
            total_charge,
            self.cutoff,
            self.max_neighbors,
            self.task_name,
            atomic_charges,
        )
        output = self.unit.predict(data_list_collater([data]))
        by_task = slice_by_property(
            output,
            self.unit.dataset_to_tasks[self.task_name],
            int(data.natoms.item()),
            int(data.nedges.item()),
        )
        return data, {
            name: value.detach().cpu().double().numpy()
            for name, value in by_task.items()
        }


def _pair_sums(
    edge_index: np.ndarray, values: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sum per-directed-edge values over both directions of each unordered pair."""
    low = np.minimum(edge_index[0], edge_index[1])
    high = np.maximum(edge_index[0], edge_index[1])
    pairs, pair_of_edge, counts = np.unique(
        np.stack([low, high], axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts != 2):
        raise ValueError("Every pair must appear as two directed edges")
    sums = {}
    for name, value in values.items():
        total = np.zeros(len(pairs))
        np.add.at(total, pair_of_edge.reshape(-1), value.reshape(-1))
        sums[name] = total
    return pairs, sums


class MIQAPipeline:
    def __init__(self, checkpoints: MIQACheckpoints, device: str) -> None:
        self.checkpoints = checkpoints
        self.charge_model = MIQAModel(checkpoints.charge, device)
        self.subterm_model = MIQAModel(checkpoints.subterms, device)
        self.dipole_model = MIQAModel(checkpoints.dipole, device)

    def predict_charges(
        self, atoms: Atoms, total_charge: int
    ) -> tuple[torch.Tensor, float]:
        """q(A) shifted uniformly to sum to ``total_charge``, and the shift applied."""
        _, output = self.charge_model.predict(atoms, total_charge, None)
        charges = output["iqa_charge"].reshape(-1)
        shift = (total_charge - charges.sum()) / len(charges)
        return torch.as_tensor(charges + shift, dtype=torch.float32), float(shift)

    def predict(self, atoms: Atoms, total_charge: int) -> MIQAPrediction:
        unknown = set(atoms.get_chemical_symbols()) - MIQA_ELEMENTS
        if unknown:
            raise ValueError(
                f"Elements outside the MIQA training data: {sorted(unknown)}"
            )
        charges, shift = self.predict_charges(atoms, total_charge)
        data, out = self.subterm_model.predict(atoms, total_charge, charges)
        _, dipole_out = self.dipole_model.predict(atoms, total_charge, charges)

        e_intra = out["iqa_intra_a"].reshape(-1)
        atom_terms = {
            key: out[task].reshape(-1) * e_intra
            for key, task in SUBTERM_ATOM_FRACTIONS.items()
        }
        vnn_half = out["iqa_vnn_ab"].reshape(-1)
        edge_terms = {
            key: out[task].reshape(-1) * vnn_half
            for key, task in SUBTERM_EDGE_FRACTIONS.items()
        }
        edge_terms["e_inter"] = out["iqa_inter_ab"].reshape(-1)
        edge_terms["v_nn"] = vnn_half
        edge_index = data.edge_index.numpy()
        pairs, sums = _pair_sums(edge_index, edge_terms)

        positions = atoms.get_positions()
        return MIQAPrediction(
            atomic_numbers=atoms.get_atomic_numbers(),
            positions=positions,
            total_charge=total_charge,
            charges=charges.double().numpy(),
            charge_shift=shift,
            atomic_dipoles=dipole_out["dipole_vector"].reshape(-1, 3),
            e_intra=e_intra,
            kinetic=atom_terms["kinetic"],
            vne_aa=atom_terms["vne_aa"],
            vee_c_aa=atom_terms["vee_c_aa"],
            vee_x_aa=atom_terms["vee_x_aa"],
            pairs=pairs,
            distances=np.linalg.norm(
                positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1
            ),
            e_inter=sums["e_inter"],
            v_ne_en=sums["vne"] + sums["ven"],
            v_nn=sums["v_nn"],
            v_ee_c=sums["vee_c"],
            v_ee_x=sums["vee_x"],
        )


def multipole_pair_energy(
    positions: np.ndarray,
    charges: np.ndarray,
    intra_dipoles_debye: np.ndarray,
    pairs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Point charge + point dipole interaction of atom pairs, in eV.

    ``intra_dipoles_debye`` must be the intra-atomic polarization dipoles
    Mu_Intra(A), not the AIMAll Mu(A) the dipole model predicts: Mu(A) =
    Mu_Intra(A) + Mu_Bond(A) already carries the charge transfer, so that
    sum_A Mu(A) = sum_A q_A R_A + Mu_Intra(A) is the molecular dipole, and
    combining Mu(A) with q(A) would count the charge transfer twice. Returns the
    charge-charge, charge-dipole and dipole-dipole terms; their sum is the pure
    multipole model of V_cl(A,B), and V_cl - multipole the penetration part.
    """
    a, b = pairs[:, 0], pairs[:, 1]
    pos = torch.as_tensor(positions, dtype=torch.float64)
    q = torch.as_tensor(charges, dtype=torch.float64)
    mu = torch.as_tensor(intra_dipoles_debye, dtype=torch.float64) / DEBYE_PER_AU
    r_vec = angstrom_to_bohr(pos[b] - pos[a])  # A -> B, bohr
    r = torch.linalg.norm(r_vec, dim=1)
    n = r_vec / r[:, None]
    qa, qb, mua, mub = q[a], q[b], mu[a], mu[b]
    mua_n, mub_n = (mua * n).sum(dim=1), (mub * n).sum(dim=1)
    charge_charge = qa * qb / r
    # potential of mu_B at R_A is mu_B . (R_A - R_B) / r^3 = -mu_B . n / r^2
    charge_dipole = (qb * mua_n - qa * mub_n) / r**2
    dipole_dipole = ((mua * mub).sum(dim=1) - 3 * mua_n * mub_n) / r**3
    return {
        "charge_charge": Ht_to_eV(charge_charge).numpy(),
        "charge_dipole": Ht_to_eV(charge_dipole).numpy(),
        "dipole_dipole": Ht_to_eV(dipole_dipole).numpy(),
    }
