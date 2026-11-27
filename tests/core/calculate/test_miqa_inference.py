from __future__ import annotations

import csv
import json
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("openbabel")

from fairchem.core.calculate.iqa_pipeline import DEBYE_PER_AU, MIQAPrediction
from fairchem.core.calculate.miqa_inference import (
    AtomLabel,
    read_structure,
    select,
    viewer_molecule,
    write_records,
)
from fairchem.core.datasets.iqa_pkl_dataset import Ht_to_eV

# crambin (PDB 1EJG) Tyr44-Ala45-Asn46, the C-terminal tripeptide, without hydrogens
TRIPEPTIDE = """\
ATOM    302  N   TYR A  44      13.711  11.175  16.260                       N
ATOM    303  CA  TYR A  44      13.267  10.722  14.926                       C
ATOM    304  C   TYR A  44      14.251   9.661  14.439                       C
ATOM    305  O   TYR A  44      14.931   9.812  13.426                       O
ATOM    306  CB  TYR A  44      13.132  11.883  13.924                       C
ATOM    307  CG  TYR A  44      11.978  12.797  14.251                       C
ATOM    308  CD1 TYR A  44      12.083  13.835  15.179                       C
ATOM    309  CD2 TYR A  44      10.765  12.585  13.608                       C
ATOM    310  CE1 TYR A  44      10.989  14.643  15.462                       C
ATOM    311  CE2 TYR A  44       9.649  13.380  13.883                       C
ATOM    312  CZ  TYR A  44       9.770  14.410  14.819                       C
ATOM    313  OH  TYR A  44       8.716  15.223  15.106                       O
ATOM    314  N   ALA A  45      14.353   8.612  15.274                       N
ATOM    315  CA  ALA A  45      15.411   7.633  15.171                       C
ATOM    316  C   ALA A  45      15.176   6.504  14.196                       C
ATOM    317  O   ALA A  45      16.091   5.695  13.991                       O
ATOM    318  CB  ALA A  45      15.631   7.055  16.574                       C
ATOM    319  N   ASN A  46      13.968   6.428  13.644                       N
ATOM    320  CA  ASN A  46      13.545   5.347  12.780                       C
ATOM    321  C   ASN A  46      13.314   5.798  11.331                       C
ATOM    322  O   ASN A  46      13.722   6.914  10.977                       O
ATOM    323  CB  ASN A  46      12.289   4.685  13.379                       C
ATOM    324  CG  ASN A  46      12.552   4.058  14.708                       C
ATOM    325  OD1 ASN A  46      11.884   4.464  15.644                       O
ATOM    326  ND2 ASN A  46      13.527   3.162  14.799                       N
ATOM    327  OXT ASN A  46      12.720   4.982  10.590                       O
"""
WATER = "3\ncharge={charge}\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def edit_line(text: str, number: int, column: int, value: str) -> str:
    lines = text.splitlines()
    line = lines[number]
    lines[number] = line[:column] + value + line[column + len(value) :]
    return "\n".join(lines) + "\n"


def test_pdb_protonation_zwitterion(tmp_path: Path) -> None:
    s = read_structure(write(tmp_path, "t.pdb", TRIPEPTIDE), 7.4, None)
    hydrogens = Counter(a.resname for a in s.labels if a.element == "H")
    # NH3+ Tyr: 3 + HA + 2 HB + 4 ring + HH; Ala: H HA 3 HB; Asn: H HA 2 HB 2 HD2
    assert hydrogens == {"TYR": 11, "ALA": 5, "ASN": 6}
    assert s.total_charge == 0
    assert s.charge_model == "unconditioned"
    assert len(s.atoms) == 26 + 22
    # labels of the input atoms come from the file (Open Babel renames O / OXT)
    oxt = select("A:46@OXT", s.labels)[0]
    assert np.allclose(s.atoms.positions[oxt], [12.720, 4.982, 10.590])
    names = [a.name for a in s.labels if a.resname == "TYR" and a.element == "H"]
    assert names[:3] == ["HN1", "HN2", "HN3"]


def test_pdb_insertion_code_and_blank_chain(tmp_path: Path) -> None:
    text = TRIPEPTIDE
    for k in range(12, 17):  # Ala45 -> Ala44A
        text = edit_line(text, k, 22, "  44A")
    s = read_structure(write(tmp_path, "t.pdb", text), 7.4, None)
    assert {s.labels[i].resname for i in select("A:44", s.labels)} == {"TYR"}
    assert {s.labels[i].resname for i in select("A:44A", s.labels)} == {"ALA"}
    assert {s.labels[i].resname for i in select("A:43-44", s.labels)} == {"TYR", "ALA"}
    blank = "".join(
        line[:21] + " " + line[22:] + "\n" for line in TRIPEPTIDE.splitlines()
    )
    s = read_structure(write(tmp_path, "b.pdb", blank), 7.4, None)
    assert len(select(":45", s.labels)) == 10


def test_pdb_errors(tmp_path: Path) -> None:
    plain = write(tmp_path, "t.pdb", TRIPEPTIDE)
    with pytest.raises(ValueError, match="without protonation"):
        read_structure(plain, None, 0)
    with pytest.raises(ValueError, match="follows from the protonation"):
        read_structure(plain, 7.4, 0)
    altloc = write(tmp_path, "a.pdb", edit_line(TRIPEPTIDE, 0, 16, "A"))
    with pytest.raises(ValueError, match="alternate locations"):
        read_structure(altloc, 7.4, None)
    hydrogen = TRIPEPTIDE + (
        "ATOM    328  H   ALA A  45      14.000   8.000  16.000"
        "                       H\n"
    )
    with pytest.raises(ValueError, match="already contains hydrogens"):
        read_structure(write(tmp_path, "h.pdb", hydrogen), 7.4, None)
    no_element = "".join(line[:76] + "\n" for line in TRIPEPTIDE.splitlines())
    with pytest.raises(ValueError, match="no element"):
        read_structure(write(tmp_path, "e.pdb", no_element), 7.4, None)


def test_pdb_with_hydrogens_as_is(tmp_path: Path) -> None:
    protonated = read_structure(write(tmp_path, "t.pdb", TRIPEPTIDE), 7.4, None)
    lines = []
    for k, (a, p) in enumerate(
        zip(protonated.labels, protonated.atoms.positions, strict=True)
    ):
        name = f"H{k}" if a.element == "H" else a.name  # PDB names have 4 columns
        lines.append(
            f"ATOM  {k + 1:5d} {name:<4s} {a.resname:>3s} {a.chain}{a.resseq:4d}    "
            f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{'':22s}{a.element:>2s}"
        )
    path = write(tmp_path, "p.pdb", "\n".join(lines) + "\n")
    s = read_structure(path, None, 0)
    assert [a.residue for a in s.labels] == [a.residue for a in protonated.labels]
    assert s.labels[:26] == protonated.labels[:26]
    assert s.total_charge == 0
    assert np.allclose(s.atoms.positions, protonated.atoms.positions, atol=1e-3)


def test_xyz_charge_from_comment_line(tmp_path: Path) -> None:
    s = read_structure(write(tmp_path, "w.xyz", WATER.format(charge=-1)), 7.4, None)
    assert s.total_charge == -1
    assert s.charge_model == "conditioned"
    assert [a.label(i) for i, a in enumerate(s.labels)] == ["O0", "H1", "H2"]
    for bad in ("0.5", "x"):
        path = write(tmp_path, "b.xyz", WATER.format(charge=bad))
        with pytest.raises(ValueError, match="charge=<int>"):
            read_structure(path, 7.4, None)
    missing = write(tmp_path, "m.xyz", WATER.replace("charge={charge}", "water"))
    with pytest.raises(ValueError, match="charge=<int>"):
        read_structure(missing, 7.4, None)
    two = write(tmp_path, "t.xyz", WATER.format(charge=0) * 2)
    with pytest.raises(ValueError, match="one structure"):
        read_structure(two, 7.4, None)
    with pytest.raises(ValueError, match="read from the file"):
        read_structure(write(tmp_path, "c.xyz", WATER.format(charge=0)), None, 0)
    with pytest.raises(ValueError, match="Unsupported"):
        read_structure(write(tmp_path, "w.mol", ""), 7.4, None)


def test_select() -> None:
    labels = [
        AtomLabel("C", "A", "ALA", 1, "", "C"),
        AtomLabel("O", "A", "ALA", 1, "", "O"),
        AtomLabel("N", "A", "GLY", 2, "", "N"),
        AtomLabel("C", "B", "GLY", 2, "", "C"),
    ]
    assert select("0-1,3", labels) == [0, 1, 3]
    assert select("A:1-2", labels) == [0, 1, 2]
    assert select("A:1@C+O, B:2", labels) == [0, 1, 3]
    for bad, message in (
        ("4", "outside"),
        ("2-1", "outside"),
        ("A:3", "matches no atom"),
        ("A:1@CB", "no atoms named"),
        ("A1", "Cannot parse"),
    ):
        with pytest.raises(ValueError, match=message):
            select(bad, labels)


def test_write_records(tmp_path: Path) -> None:
    records = [
        {"record": "structure", "a": "w", "charge": 0},
        {"record": "atom", "a": "O0", "charge": -1.1, "e_intra": -46000.0},
        {"record": "pair", "a": "O0", "b": "H1", "v_xc": -100.0},
    ]
    write_records(records, tmp_path / "out.json", "json")
    data = json.loads((tmp_path / "out.json").read_text())
    assert data["pair"] == [{"a": "O0", "b": "H1", "v_xc": -100.0}]
    write_records(records, tmp_path / "sub" / "out.csv", "csv")
    with (tmp_path / "sub" / "out.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["record"] for r in rows] == ["structure", "atom", "pair"]
    assert rows[2]["v_xc"] == "-100.0"
    assert rows[0]["v_xc"] == ""


def test_viewer_molecule(tmp_path: Path) -> None:
    """JSON output carries the IQA Viewer's molecule fields (Hartree, e*Bohr, half pair
    energies), from which the viewer recovers e_intra."""
    path = write(tmp_path, "w.xyz", WATER.format(charge=0))
    structure = read_structure(path, None, None)
    n_pairs = 2  # O-H1, O-H2; H1-H2 left out as if beyond the cutoff
    pairs = np.array([[0, 1], [0, 2]])
    pred = MIQAPrediction(
        atomic_numbers=structure.atoms.numbers,
        positions=structure.atoms.positions,
        total_charge=0,
        charges=np.array([-1.1, 0.55, 0.55]),
        charge_shift=0.0,
        atomic_dipoles=np.array([[0.0, 0.0, 0.3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]),
        e_intra=np.array([-2000.0, -5.0, -5.0]),
        kinetic=np.zeros(3),
        vne_aa=np.zeros(3),
        vee_c_aa=np.zeros(3),
        vee_x_aa=np.zeros(3),
        pairs=pairs,
        distances=np.array([0.96, 0.96]),
        e_inter=np.array([-20.0, -18.0]),
        v_ne_en=np.zeros(n_pairs),
        v_nn=np.zeros(n_pairs),
        v_ee_c=np.zeros(n_pairs),
        v_ee_x=np.zeros(n_pairs),
    )
    mol = viewer_molecule(structure, pred)
    assert mol["name"] == "w"
    assert mol["formula"] == "H2O"
    assert mol["atomCount"] == 3
    for key in ("pos", "atomic_numbers", "E_IQA_A", "q_A", "Mu_A", "Mu_A_mag"):
        assert len(mol[key]) == 3
    assert mol["atomic_numbers"] == [8, 1, 1]
    ev = Ht_to_eV(1.0)
    assert mol["edges"] == [
        {"src": 0, "dst": 1, "E_inter": -10.0 / ev, "distance": 0.96},
        {"src": 0, "dst": 2, "E_inter": -9.0 / ev, "distance": 0.96},
    ]
    np.testing.assert_allclose(mol["E_IQA_A"], np.array([-2019.0, -15.0, -14.0]) / ev)
    # the viewer's E_intra(A) = E_IQA(A) - sum of the atom's edge E_inter
    e_intra = np.array(mol["E_IQA_A"])
    for edge in mol["edges"]:
        e_intra[edge["src"]] -= edge["E_inter"]
        e_intra[edge["dst"]] -= edge["E_inter"]
    np.testing.assert_allclose(e_intra * ev, pred.e_intra)
    np.testing.assert_allclose(mol["Mu_A"][0], [0.0, 0.0, 0.3 / DEBYE_PER_AU])
    np.testing.assert_allclose(mol["Mu_A_mag"][1], 0.1 / DEBYE_PER_AU)

    write_records([{"record": "atom", "a": "O0"}], tmp_path / "w.json", "json", mol)
    data = json.loads((tmp_path / "w.json").read_text())
    assert data["atom"] == [{"a": "O0"}]
    assert {k: data[k] for k in mol} == mol
