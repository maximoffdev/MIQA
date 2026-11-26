"""Supplementary data: the input data of each experiment in one zip, one folder per
experiment, with a README naming the experiment and the sources (run in any Python >= 3.9).

Usage: python package_si_inputs.py <out.zip>
The zip is reproducible (fixed timestamps, sorted entries).
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
ROOT = "npistar_input_data"

# (folder in the zip, experiment, files relative to data/, sources)
FOLDERS = [
    (
        "01_validation",
        "MIQA vs DFT-IQA on held-out carbonyl O···C′ pairs (Table 1, Suppl. Fig. S3)",
        ["validation/structures.csv"],
        [
            "structures.csv lists 524 molecules of the MIQA sum-formula test split and 57 "
            "peptide conformers (5smallPeptides, in no split) by file name in the MIQA data "
            "set (this work), with source data set, sum formula and size. Coordinates and "
            "DFT-IQA labels (M06-2X/jun-cc-pVDZ, AIMAll) are part of the MIQA data set.",
            "Source data sets: OM25: Levine, D. S. et al. arXiv:2505.08762 (2025). "
            "S66, S66x8: Řezáč, J.; Riley, K. E.; Hobza, P. J. Chem. Theory Comput. 2011, "
            "7, 2427-2438. JSCH-2005: Jurečka, P.; Šponer, J.; Černý, J.; Hobza, P. Phys. "
            "Chem. Chem. Phys. 2006, 8, 1985-1993. 5smallPeptides: Valdes, H.; Pluháčková, "
            "K.; Pitonák, M.; Řezáč, J.; Hobza, P. Phys. Chem. Chem. Phys. 2008, 10, "
            "2747-2757. S26-extra, elektronn_fragments: see the description of the MIQA "
            "data set.",
        ],
    ),
    (
        "02_nbo_calibration",
        "NBO n→π* energies vs MIQA on protein-derived fragments (Fig. 8b, Suppl. Fig. S2)",
        [
            "nbo/bartlett2013_fragments",
            "nbo/bartlett2013_geometry.csv",
            "nbo/m062x_inputs",
            "nbo/nbo_e2_m062x.csv",
            "nbo/structures.csv",
        ],
        [
            "bartlett2013_fragments/*.xyz: 73 Asn n→π* fragments, Cartesian coordinates "
            "converted from the Z-matrices of the published Gaussian inputs; "
            "bartlett2013_geometry.csv: fragment list and O···C distances. Source: Bartlett, "
            "G. J.; Newberry, R. W.; VanVeller, B.; Raines, R. T.; Woolfson, D. N. J. Am. "
            "Chem. Soc. 2013, 135, 18682-18688, doi:10.1021/ja4106122 (SI 2-4).",
            "m062x_inputs/*.gjf: Gaussian 16 inputs of 70 fragments (M06-2X/jun-cc-pVDZ, "
            "NBO 3.1 with the published keylists); nbo_e2_m062x.csv: the resulting n→π* "
            "E(2) (this work). Three published inputs are broken and were not run "
            "(1w6s_356_386, 3fzeA_708_617, 3kma_75_102).",
        ],
    ),
    (
        "03_model_compounds",
        "Trans/cis preference of model compounds (Fig. 8c, Table 2, Suppl. Fig. S1)",
        [
            "model_compounds/molecules.csv",
            "model_compounds/pandey_models.csv",
            "model_compounds/k_trans_cis.csv",
            "model_compounds/structures.csv",
        ],
        [
            "molecules.csv, pandey_models.csv: compounds as SMILES templates with "
            "stereochemistry and charge (this work); conformers built with RDKit (ETKDGv3: "
            "Wang, S. et al. J. Chem. Inf. Model. 2020, 60, 2044-2058; MMFF94: Halgren, "
            "T. A. J. Comput. Chem. 1996, 17, 490-519) and optimized with UMA-s-1p1 (Wood, "
            "B. M. et al. arXiv:2506.23971). structures.csv: every compound with the "
            "K_trans/cis used and its source.",
            "K_trans/cis: Kubyshkin, V.; Durkin, P.; Budisa, N. New J. Chem. 2016, 40, "
            "5209-5220 (Table 2: acids, carboxylates, methyl esters). Its methyl-ester "
            "values come from Renner, C.; Alefelder, S.; Bae, J. H.; Budisa, N.; Huber, R.; "
            "Moroder, L. Angew. Chem. Int. Ed. 2001, 40, 923-925; Shoulders, M. D.; Raines, "
            "R. T. Annu. Rev. Biochem. 2009, 78, 929-958; Kubyshkin, V.; Afonin, S.; Kara, "
            "S.; Budisa, N.; Mykhailiuk, P. K.; Ulrich, A. S. Org. Biomol. Chem. 2015, 13, "
            "3171-3181 and Kubyshkin, V.; Budisa, N. Beilstein J. Org. Chem. 2016, 12, "
            "589-593 (column primary_source of k_trans_cis.csv). Ac-(4R)-Mop-OMe: Kotch, "
            "F. W.; Guzei, I. A.; Raines, R. T. J. Am. Chem. Soc. 2008, 130, 2952-2953 "
            "(94:6 D2O/CD3OD). (Thio)amides: Newberry, R. W.; VanVeller, B.; Guzei, I. A.; "
            "Raines, R. T. J. Am. Chem. Soc. 2013, 135, 7843-7846 (D2O). 4-Substituted "
            "prolines: Pandey, A. K.; Naduthambi, D.; Thomas, K. M.; Zondlo, N. J. J. Am. "
            "Chem. Soc. 2013, 135, 4333-4363 (measured in Ac-TYXN-NH2). Rows measured in "
            "dioxane are listed but not used.",
        ],
    ),
    (
        "05_proteins",
        "Backbone contacts in 353 sub-Å protein structures (Fig. 8d-f, Suppl. Fig. S4)",
        ["proteins/protein_set.csv", "proteins/structures.csv"],
        [
            "protein_set.csv, structures.csv: the selected PDB entries (resolution, "
            "R_free, refinement program, sequence cluster, title, BMRB entry, status). "
            "Structures: RCSB PDB (Berman, H. M. et al. Acta Crystallogr. D 2002, 58, "
            "899-907), downloadable by PDB ID; non-redundancy by the RCSB 30 % "
            "sequence-identity clusters. Crambin 1EJG (Fig. 8d): Jelsch, C. et al. Proc. "
            "Natl. Acad. Sci. USA 2000, 97, 3171-3176. Chemical shifts: BMRB (Hoch, J. C. "
            "et al. Nucleic Acids Res. 2023, 51, D368-D376). Secondary structure: DSSP 4 "
            "(mkdssp 4.6.1; Kabsch, W.; Sander, C. Biopolymers 1983, 22, 2577-2637). "
            "n→π* geometry (d ≤ 3.22 Å, 99° ≤ θ ≤ 119°): Bartlett, G. J.; Choudhary, A.; "
            "Raines, R. T.; Woolfson, D. N. Nat. Chem. Biol. 2010, 6, 615-620.",
        ],
    ),
    (
        "06_collagen",
        "Collagen crystal structures and designed variants (Suppl. Fig. S5)",
        [
            "collagen/structures.csv",
            "collagen/tm_shoulders_raines_2009.csv",
            "collagen/variants.txt",
            "collagen/clp_monomer.csv",
        ],
        [
            "structures.csv: 14 crystal structures (RCSB PDB, primary citations listed by "
            "DOI), 15 (Xaa-Yaa-Gly) variants built on PDB 3B0S, and the Clp monomer. "
            "tm_shoulders_raines_2009.csv: T_m of the (Xaa-Yaa-Gly)10 peptides from "
            "Shoulders, M. D.; Raines, R. T. Annu. Rev. Biochem. 2009, 78, 929-958 "
            "(Table 2). variants.txt, "
            "clp_monomer.csv: variant codes and the Clp monomer SMILES (this work).",
        ],
    ),
]

README_HEAD = """# Input data of the n→π* study

One folder per experiment. Each folder holds the inputs of that experiment and a
structures.csv listing every input structure with its name and source. Analysis code,
processed results and figures: experiments/npistar/ of the MIQA repository.
"""


def readme() -> str:
    parts = [README_HEAD]
    for folder, experiment, _, sources in FOLDERS:
        parts.append(f"\n## {folder}\n\n{experiment}.\n")
        parts += [f"\n{s}\n" for s in sources]
    return "".join(parts)


def entries() -> list[tuple[str, Path]]:
    out = []
    for folder, _, files, _ in FOLDERS:
        for rel in files:
            path = DATA / rel
            if not path.exists():
                raise FileNotFoundError(path)
            paths = sorted(path.iterdir()) if path.is_dir() else [path]
            prefix = f"{folder}/{path.name}/" if path.is_dir() else f"{folder}/"
            out += [(prefix + p.name, p) for p in paths]
    return out


def write_zip(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:

        def add(name: str, data: bytes) -> None:
            info = zipfile.ZipInfo(f"{ROOT}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)

        add("README.md", readme().encode())
        for name, path in entries():
            add(name, path.read_bytes())


if __name__ == "__main__":
    write_zip(Path(sys.argv[1]))
    print(f"wrote {sys.argv[1]}")
